#!/usr/bin/env python3
"""
Resumable, batched sequential multi-teacher ASR runner for Danglish distillation on NVIDIA GB10.

Design guarantees:
  - Loads strictly ONE teacher onto CUDA at a time in bfloat16 (<= 8 GB VRAM at batch_size=16),
    followed by `model.to("cpu"); del model; gc.collect(); torch.cuda.empty_cache()` before the next teacher.
  - Incremental append-mode JSONL output per teacher (`<out-dir>/teacher_<name>.jsonl`),
    keyed by `clip_id`, skipping already-processed clips on resume.
  - Logs exact per-teacher timing, RTFx, and peak CUDA VRAM into `<out-dir>/teachers_summary.json`.
  - Merges all available teacher outputs + input manifest metadata into `<out-dir>/teachers_merged.jsonl`.

Supported teachers (`--teachers`):
  - edda          : danish-foundation-models/edda-v0.2-large (BF16, language="da", num_beams=3)
  - whisper_v3    : openai/whisper-large-v3 (BF16, language=None auto-detect via detect_language(), num_beams=3)
  - hviske_v6     : syvai/hviske-v6 (BF16, transformers 5.x fixes: dict _tied_weights_keys + rebuilt
                    non-persistent FrameRotary cos/sin buffers + trust_remote_code=True; HviskeASR
                    length-sorted batched transcribe with cased=True, punctuated=True)
  - hviske_v5_3   : syvai/hviske-v5.3 (2.0B Cohere Conformer, BF16, AutoModelForSpeechSeq2Seq +
                    AutoProcessor with trust_remote_code=True, language="da", punctuation=True)
  - whisper_v3_en : openai/whisper-large-v3 (BF16, language="en", num_beams=3), selectively triggered
                    on clips suspected of English/code-switching or severe clause drops (or --whisper-en-all).
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, AutoTokenizer, WhisperForConditionalGeneration, WhisperProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module

WHISPER_IGNORE_PATTERNS = ["*.msgpack", "*.bin", "*.h5", "*fp32*", "*.ot"]
SAMPLE_RATE = 16_000
MAX_CLIP_SAMPLES = 30 * SAMPLE_RATE

TEACHER_REPOS = {
    "edda": "danish-foundation-models/edda-v0.2-large",
    "whisper_v3": "openai/whisper-large-v3",
    "whisper_v3_en": "openai/whisper-large-v3",
    "hviske_v6": "syvai/hviske-v6",
    "hviske_v5_3": "syvai/hviske-v5.3",
}

# English/Danglish cue terms used to trigger selective whisper_v3_en pass
_EN_TRIGGER_CUES = {
    "agent", "agentic", "ai", "anthropic", "api", "app", "aws", "azure", "backend", "benchmark",
    "branch", "bug", "build", "cache", "chatgpt", "claude", "cloud", "cluster", "code", "codex",
    "commit", "compliance", "container", "copilot", "dashboard", "database", "debug", "deploy",
    "deploye", "deployer", "deployment", "devops", "docker", "endpoint", "enterprise", "feature",
    "feedback", "framework", "frontend", "gemini", "github", "gitlab", "governance", "gpt", "gpu",
    "hotfix", "inference", "issue", "kubernetes", "latency", "llm", "logging", "machine", "meeting",
    "merge", "metrics", "microservice", "model", "monitoring", "onboarding", "openai", "pipeline",
    "pitch", "platform", "podcast", "production", "prompt", "prompts", "promptsene", "pull", "push",
    "pushe", "python", "query", "queue", "react", "refactor", "release", "repo", "request",
    "revenue", "review", "roadmap", "rollback", "runtime", "saas", "scale", "scaling", "schema",
    "script", "sdk", "server", "service", "setup", "slack", "software", "sprint", "staging",
    "standup", "startup", "streaming", "sync", "team", "testing", "ticket", "timeout", "token",
    "tokens", "training", "trigger", "typescript", "update", "upgrade", "upload", "user", "vibe",
    "webhook", "website", "whisper", "workflow", "workspace",
    "actually", "basically", "because", "between", "business", "company", "customer", "different",
    "everything", "example", "important", "instead", "interesting", "people", "problem", "really",
    "should", "something", "that's", "there", "these", "think", "though", "through", "together",
    "understand", "whatever", "without", "working", "would",
}

_PUNCT_SPACE_RE = re.compile(r"[-–—/]+")
_NON_WORD_RE = re.compile(r"[^\w\s']", re.UNICODE)


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "").lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = _PUNCT_SPACE_RE.sub(" ", s)
    s = _NON_WORD_RE.sub(" ", s)
    toks = [t.strip("'") for t in s.split()]
    return " ".join(t for t in toks if t)


def word_error_rate(a: str, b: str) -> float:
    wa = normalize_text(a).split()
    wb = normalize_text(b).split()
    if not wa and not wb:
        return 0.0
    if not wa or not wb:
        return 1.0
    if len(wa) < len(wb):
        wa, wb = wb, wa
    prev = list(range(len(wb) + 1))
    for i, x in enumerate(wa, 1):
        curr = [i] + [0] * len(wb)
        for j, y in enumerate(wb, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if x == y else 1))
        prev = curr
    return prev[-1] / max(len(wa), len(wb))


def resolve_repo_dir(repo_id: str, ignore_patterns: Optional[List[str]] = None) -> Path:
    p = Path(repo_id).expanduser()
    if p.exists() and p.is_dir():
        return p.resolve()
    try:
        return Path(snapshot_download(repo_id=repo_id, local_files_only=True, ignore_patterns=ignore_patterns))
    except Exception:
        return Path(snapshot_download(repo_id=repo_id, local_files_only=False, ignore_patterns=ignore_patterns))


def load_manifest(manifest_path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            clip_id = obj.get("clip_id") or obj.get("id") or f"clip_{idx:07d}"
            audio_path = obj.get("audio_path") or obj.get("path") or obj.get("wav_path")
            if not audio_path:
                raise ValueError(f"Manifest line {idx + 1} missing audio_path: {obj}")
            obj["clip_id"] = str(clip_id)
            obj["audio_path"] = str(audio_path)
            rows.append(obj)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_existing_teacher_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    existing: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return existing
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cid = rec.get("clip_id")
                if cid is not None:
                    existing[str(cid)] = rec
            except json.JSONDecodeError:
                continue
    return existing


def load_audio_16k(audio_path: str, max_samples: Optional[int] = MAX_CLIP_SAMPLES) -> Tuple[np.ndarray, float]:
    """Load mono float32 audio at 16 kHz (fast soundfile path with librosa fallback)."""
    try:
        wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
    except Exception:
        import librosa
        wav, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        wav = wav.astype(np.float32)

    dur_s = float(len(wav)) / SAMPLE_RATE
    if max_samples is not None and len(wav) > max_samples:
        wav = wav[:max_samples]
    return np.ascontiguousarray(wav, dtype=np.float32), dur_s


def extract_detected_lang(seq_ids: Sequence[int], sot_id: int, id_to_lang: Dict[int, str]) -> Optional[str]:
    """Fallback language extraction from sequence prefix if detect_language wasn't used."""
    for idx, tid in enumerate(seq_ids):
        if tid == sot_id and idx + 1 < len(seq_ids):
            nxt = int(seq_ids[idx + 1])
            if nxt in id_to_lang:
                return id_to_lang[nxt]
    for tid in seq_ids[:6]:
        if int(tid) in id_to_lang:
            return id_to_lang[int(tid)]
    return None


def release_cuda(*objs: Any) -> None:
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_whisper_teacher(
    teacher_name: str,
    repo_id: str,
    rows: List[Dict[str, Any]],
    out_jsonl: Path,
    *,
    language: Optional[str],
    batch_size: int,
    num_beams: int,
    device: str,
    dtype: torch.dtype,
    trigger_reasons: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Run batched inference for a Hugging Face Whisper teacher and append results incrementally."""
    done = load_existing_teacher_jsonl(out_jsonl)
    todo = sorted([r for r in rows if r["clip_id"] not in done], key=lambda r: float(r.get("duration_s") or 15.0))
    print(
        f"[{teacher_name}] total={len(rows)}, cached={len(rows) - len(todo)}, todo={len(todo)} "
        f"(repo={repo_id}, lang={language or 'auto'}, beams={num_beams}, bs={batch_size})",
        flush=True,
    )
    if not todo:
        return done, {"model": repo_id, "clips_run": 0, "elapsed_s": 0.0, "audio_s": 0.0, "rtfx": None, "peak_vram_gb": None}

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model_dir = resolve_repo_dir(repo_id, ignore_patterns=WHISPER_IGNORE_PATTERNS)
    processor = WhisperProcessor.from_pretrained(str(model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(str(model_dir), dtype=dtype, attn_implementation="sdpa")
    model.eval()
    model.generation_config.forced_decoder_ids = None
    model.generation_config.max_length = None
    model.to(device)

    lang_to_id = getattr(model.generation_config, "lang_to_id", None) or {}
    id_to_lang = {int(v): k.strip("<|>") for k, v in lang_to_id.items()}

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_processed = 0
    total_audio_s = 0.0

    with out_jsonl.open("a", encoding="utf-8") as fout:
        pbar = tqdm(range(0, len(todo), batch_size), desc=f"teacher:{teacher_name}", unit="batch")
        for start in pbar:
            batch_rows = todo[start : start + batch_size]
            valid_rows: List[Dict[str, Any]] = []
            waves: List[np.ndarray] = []
            durs: List[float] = []

            for r in batch_rows:
                try:
                    w, dur_s = load_audio_16k(r["audio_path"], max_samples=MAX_CLIP_SAMPLES)
                    if len(w) == 0:
                        raise ValueError("empty audio")
                    valid_rows.append(r)
                    waves.append(w)
                    durs.append(dur_s)
                    total_audio_s += dur_s
                except Exception as exc:
                    rec = {
                        "clip_id": r["clip_id"],
                        "teacher": teacher_name,
                        "text": "",
                        "detected_lang": None,
                        "duration_s": r.get("duration_s"),
                        "error": str(exc),
                    }
                    if trigger_reasons and r["clip_id"] in trigger_reasons:
                        rec["trigger_reasons"] = trigger_reasons[r["clip_id"]]
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[r["clip_id"]] = rec
                    n_processed += 1

            if not valid_rows:
                fout.flush()
                continue

            fe_out = processor.feature_extractor(
                waves,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
            )
            feats = fe_out.input_features.to(device=device, dtype=dtype)
            attn_mask = fe_out.attention_mask.to(device=device)

            gen_kwargs: Dict[str, Any] = {
                "task": "transcribe",
                "num_beams": num_beams,
                "return_timestamps": False,
                "max_new_tokens": 256,
                "attention_mask": attn_mask,
            }

            with torch.inference_mode():
                if language is None:
                    model.generation_config.language = None
                    # In transformers 5.x, generate() strips SOT+lang tokens from output; detect explicitly
                    det_ids = model.detect_language(feats).detach().cpu().tolist()
                    det_langs = [id_to_lang.get(int(lid)) for lid in det_ids]
                else:
                    gen_kwargs["language"] = language
                    det_langs = [language] * len(valid_rows)

                gen_ids = model.generate(feats, **gen_kwargs)

            texts = processor.tokenizer.batch_decode(
                gen_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            for r, dur_s, det_lang, txt in zip(valid_rows, durs, det_langs, texts):
                rec: Dict[str, Any] = {
                    "clip_id": r["clip_id"],
                    "teacher": teacher_name,
                    "text": txt.strip(),
                    "detected_lang": det_lang,
                    "duration_s": round(dur_s, 3),
                    "error": None,
                }
                if trigger_reasons and r["clip_id"] in trigger_reasons:
                    rec["trigger_reasons"] = trigger_reasons[r["clip_id"]]
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[r["clip_id"]] = rec
                n_processed += 1

            fout.flush()
            del feats, attn_mask, gen_ids

    elapsed = time.time() - t0
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else None
    )
    rtfx = round(total_audio_s / max(elapsed, 1e-6), 2)
    print(
        f"[{teacher_name}] finished {n_processed} clips ({total_audio_s:.1f}s audio) in {elapsed:.1f}s "
        f"({n_processed / max(elapsed, 1e-6):.2f} clips/s, {rtfx:.1f}x RTFx, peak_vram={peak_vram_gb} GB)",
        flush=True,
    )
    release_cuda(model, processor)
    return done, {
        "model": repo_id,
        "clips_run": n_processed,
        "elapsed_s": round(elapsed, 2),
        "audio_s": round(total_audio_s, 1),
        "rtfx": rtfx,
        "peak_vram_gb": peak_vram_gb,
    }


def run_hviske_v6_teacher(
    rows: List[Dict[str, Any]],
    out_jsonl: Path,
    *,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    flush_chunks: int = 4,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Run batched length-sorted inference for syvai/hviske-v6 with verified transformers 5.x fixes."""
    teacher_name = "hviske_v6"
    done = load_existing_teacher_jsonl(out_jsonl)
    todo = sorted([r for r in rows if r["clip_id"] not in done], key=lambda r: float(r.get("duration_s") or 15.0))
    print(
        f"[{teacher_name}] total={len(rows)}, cached={len(rows) - len(todo)}, todo={len(todo)} "
        f"(repo=syvai/hviske-v6, cased=True, punctuated=True, bs={batch_size})",
        flush=True,
    )
    if not todo:
        return done, {"clips_run": 0, "elapsed_s": 0.0, "audio_s": 0.0, "rtfx": None, "peak_vram_gb": None}

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    snap_dir = resolve_repo_dir(TEACHER_REPOS[teacher_name], ignore_patterns=None)
    cls_cfg = get_class_from_dynamic_module("configuration_whisper_qwen.WhisperQwenConfig", str(snap_dir))
    cls_model = get_class_from_dynamic_module("modeling_whisper_qwen.WhisperQwenForASR", str(snap_dir))
    cls_asr = get_class_from_dynamic_module("processing_whisper_qwen.HviskeASR", str(snap_dir))

    # Verified transformers 5.27.1 fix #1: dict format for _tied_weights_keys
    cls_model._tied_weights_keys = {"llm.lm_head.weight": "llm.model.embed_tokens.weight"}

    cfg = cls_cfg.from_pretrained(str(snap_dir))
    model = cls_model.from_pretrained(str(snap_dir), config=cfg, dtype=dtype)

    # Verified transformers 5.27.1 fix #2: rebuild non-persistent FrameRotary cos/sin buffers
    # (transformers 5.x meta-device init materializes persistent=False buffers as all zeros!)
    cos, sin = model.rotary._build(model.rotary.cos_cached.shape[2])
    model.rotary.cos_cached = cos
    model.rotary.sin_cached = sin
    assert model.rotary.cos_cached.abs().max().item() > 0.5, "FrameRotary cos_cached rebuild failed!"

    tok = AutoTokenizer.from_pretrained(str(snap_dir), trust_remote_code=True)
    asr = cls_asr(model, tok, device=device, dtype=dtype)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    macro_size = max(batch_size, batch_size * flush_chunks)
    t0 = time.time()
    n_processed = 0
    total_audio_s = 0.0

    with out_jsonl.open("a", encoding="utf-8") as fout:
        pbar = tqdm(range(0, len(todo), macro_size), desc=f"teacher:{teacher_name}", unit="chunk")
        for start in pbar:
            chunk_rows = todo[start : start + macro_size]
            valid_rows: List[Dict[str, Any]] = []
            waves: List[np.ndarray] = []
            durs: List[float] = []

            for r in chunk_rows:
                try:
                    w, dur_s = load_audio_16k(r["audio_path"], max_samples=None)
                    if len(w) == 0:
                        raise ValueError("empty audio")
                    valid_rows.append(r)
                    waves.append(w)
                    durs.append(dur_s)
                    total_audio_s += dur_s
                except Exception as exc:
                    rec = {
                        "clip_id": r["clip_id"],
                        "teacher": teacher_name,
                        "text": "",
                        "detected_lang": "da",
                        "duration_s": r.get("duration_s"),
                        "error": str(exc),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[r["clip_id"]] = rec
                    n_processed += 1

            if not valid_rows:
                fout.flush()
                continue

            with torch.inference_mode():
                texts = asr.transcribe(waves, batch_size=batch_size, cased=True, punctuated=True)
            if isinstance(texts, str):
                texts = [texts]

            for r, dur_s, txt in zip(valid_rows, durs, texts):
                rec = {
                    "clip_id": r["clip_id"],
                    "teacher": teacher_name,
                    "text": (txt or "").strip(),
                    "detected_lang": "da",
                    "duration_s": round(dur_s, 3),
                    "error": None,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[r["clip_id"]] = rec
                n_processed += 1

            fout.flush()

    elapsed = time.time() - t0
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else None
    )
    rtfx = round(total_audio_s / max(elapsed, 1e-6), 2)
    print(
        f"[{teacher_name}] finished {n_processed} clips ({total_audio_s:.1f}s audio) in {elapsed:.1f}s "
        f"({n_processed / max(elapsed, 1e-6):.2f} clips/s, {rtfx:.1f}x RTFx, peak_vram={peak_vram_gb} GB)",
        flush=True,
    )
    release_cuda(asr, model, tok)
    return done, {
        "clips_run": n_processed,
        "elapsed_s": round(elapsed, 2),
        "audio_s": round(total_audio_s, 1),
        "rtfx": rtfx,
        "peak_vram_gb": peak_vram_gb,
    }


def run_hviske_v5_3_teacher(
    rows: List[Dict[str, Any]],
    out_jsonl: Path,
    *,
    batch_size: int,
    num_beams: int = 1,
    device: str,
    dtype: torch.dtype,
    flush_chunks: int = 4,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Run batched inference for syvai/hviske-v5.3 (2.0B Cohere Conformer) via AutoModelForSpeechSeq2Seq."""
    teacher_name = "hviske_v5_3"
    repo_id = TEACHER_REPOS[teacher_name]
    done = load_existing_teacher_jsonl(out_jsonl)
    todo = sorted([r for r in rows if r["clip_id"] not in done], key=lambda r: float(r.get("duration_s") or 15.0))
    print(
        f"[{teacher_name}] total={len(rows)}, cached={len(rows) - len(todo)}, todo={len(todo)} "
        f"(repo={repo_id}, lang=da, punctuation=True, beams={num_beams}, bs={batch_size})",
        flush=True,
    )
    if not todo:
        return done, {
            "model": repo_id,
            "clips_run": 0,
            "elapsed_s": 0.0,
            "audio_s": 0.0,
            "rtfx": None,
            "peak_vram_gb": None,
        }

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    snap_dir = resolve_repo_dir(repo_id, ignore_patterns=None)
    processor = AutoProcessor.from_pretrained(str(snap_dir), trust_remote_code=True)
    cls_model = get_class_from_dynamic_module(
        "modeling_cohere_asr.CohereAsrForConditionalGeneration", str(snap_dir)
    )
    # Verified transformers 5.27.1 fix: _keys_to_ignore_on_load_* must be sets (not lists) for `|` union
    for attr in ("_keys_to_ignore_on_load_unexpected", "_keys_to_ignore_on_load_missing"):
        val = getattr(cls_model, attr, None)
        if isinstance(val, list):
            setattr(cls_model, attr, set(val))
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(snap_dir), trust_remote_code=True, dtype=dtype
    )
    # Verified transformers 5.27.1 fix #2: GenerationMixin passes `cache=EncoderDecoderCache` in kwargs
    # instead of `past_key_values=`; bridge it into prepare_inputs_for_generation so KV-cache & positions work!
    _orig_prep = model.prepare_inputs_for_generation

    def _compat_prepare_inputs_for_generation(input_ids, past_key_values=None, **kwargs):
        if past_key_values is None and "cache" in kwargs:
            past_key_values = kwargs.pop("cache")
        return _orig_prep(input_ids, past_key_values=past_key_values, **kwargs)

    model.prepare_inputs_for_generation = _compat_prepare_inputs_for_generation
    model.eval()
    model.to(device)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    macro_size = max(batch_size, batch_size * flush_chunks)
    t0 = time.time()
    n_processed = 0
    total_audio_s = 0.0

    prompt_text = model.build_prompt(language="da", punctuation=True)
    tokenizer = processor.tokenizer
    pad_token_id = tokenizer.pad_token_id
    eos_token_id = tokenizer.eos_token_id

    with out_jsonl.open("a", encoding="utf-8") as fout:
        pbar = tqdm(range(0, len(todo), macro_size), desc=f"teacher:{teacher_name}", unit="chunk")
        for start in pbar:
            chunk_rows = todo[start : start + macro_size]
            valid_rows: List[Dict[str, Any]] = []
            waves: List[np.ndarray] = []
            durs: List[float] = []

            for r in chunk_rows:
                try:
                    w, dur_s = load_audio_16k(r["audio_path"], max_samples=None)
                    if len(w) == 0:
                        raise ValueError("empty audio")
                    valid_rows.append(r)
                    waves.append(w)
                    durs.append(dur_s)
                    total_audio_s += dur_s
                except Exception as exc:
                    rec = {
                        "clip_id": r["clip_id"],
                        "teacher": teacher_name,
                        "text": "",
                        "detected_lang": "da",
                        "duration_s": r.get("duration_s"),
                        "error": str(exc),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[r["clip_id"]] = rec
                    n_processed += 1

            if not valid_rows:
                fout.flush()
                continue

            if num_beams <= 1:
                with torch.inference_mode():
                    texts = model.transcribe(
                        processor=processor,
                        language="da",
                        audio_arrays=waves,
                        sample_rates=[SAMPLE_RATE] * len(waves),
                        punctuation=True,
                        batch_size=batch_size,
                    )
            else:
                texts = []
                for b_start in range(0, len(waves), batch_size):
                    b_waves = waves[b_start : b_start + batch_size]
                    b_prompts = [prompt_text] * len(b_waves)
                    inputs = processor(
                        audio=b_waves,
                        text=b_prompts,
                        sampling_rate=SAMPLE_RATE,
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    if "input_ids" in inputs and "decoder_input_ids" not in inputs:
                        inputs["decoder_input_ids"] = inputs.pop("input_ids")
                    if "decoder_input_ids" in inputs and "decoder_attention_mask" not in inputs:
                        if pad_token_id is None:
                            inputs["decoder_attention_mask"] = torch.ones_like(
                                inputs["decoder_input_ids"], dtype=torch.long
                            )
                        else:
                            inputs["decoder_attention_mask"] = inputs["decoder_input_ids"].ne(pad_token_id).long()
                    with torch.inference_mode():
                        gen_ids = model.generate(
                            **inputs,
                            max_new_tokens=256,
                            num_beams=num_beams,
                            length_penalty=1.0,
                            do_sample=False,
                            decoder_start_token_id=int(inputs["decoder_input_ids"][0, 0].item()),
                            use_cache=True,
                        )
                    prompt_lens = inputs["decoder_attention_mask"].sum(dim=1).cpu().tolist()
                    dec_in_ids = inputs["decoder_input_ids"].cpu().tolist()
                    gen_list = gen_ids.cpu().tolist()
                    trimmed: List[List[int]] = []
                    for row_i, plen in enumerate(prompt_lens):
                        tids = gen_list[row_i]
                        pids = dec_in_ids[row_i][:plen]
                        if plen > 0 and len(tids) >= plen and tids[:plen] == pids:
                            tids = tids[plen:]
                        if eos_token_id is not None:
                            try:
                                tids = tids[: tids.index(eos_token_id)]
                            except ValueError:
                                pass
                        trimmed.append(tids)
                    texts.extend(t.strip() for t in tokenizer.batch_decode(trimmed, skip_special_tokens=True))
                    del inputs, gen_ids

            for r, dur_s, txt in zip(valid_rows, durs, texts):
                rec = {
                    "clip_id": r["clip_id"],
                    "teacher": teacher_name,
                    "text": (txt or "").strip(),
                    "detected_lang": "da",
                    "duration_s": round(dur_s, 3),
                    "error": None,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[r["clip_id"]] = rec
                n_processed += 1

            fout.flush()

    elapsed = time.time() - t0
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else None
    )
    rtfx = round(total_audio_s / max(elapsed, 1e-6), 2)
    print(
        f"[{teacher_name}] finished {n_processed} clips ({total_audio_s:.1f}s audio) in {elapsed:.1f}s "
        f"({n_processed / max(elapsed, 1e-6):.2f} clips/s, {rtfx:.1f}x RTFx, peak_vram={peak_vram_gb} GB)",
        flush=True,
    )
    release_cuda(model, processor)
    return done, {
        "model": repo_id,
        "clips_run": n_processed,
        "elapsed_s": round(elapsed, 2),
        "audio_s": round(total_audio_s, 1),
        "rtfx": rtfx,
        "peak_vram_gb": peak_vram_gb,
    }


def select_clips_for_whisper_en(
    rows: List[Dict[str, Any]],
    edda_map: Dict[str, Dict[str, Any]],
    wv3_map: Dict[str, Dict[str, Any]],
    hviske_map: Dict[str, Dict[str, Any]],
    *,
    hviske_v5_map: Optional[Dict[str, Dict[str, Any]]] = None,
    wer_thresh: float = 0.45,
    len_ratio_low: float = 0.60,
    run_all: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """Select clips genuinely suspected of English/Danglish speech or severe clause drops."""
    if run_all:
        return rows, {r["clip_id"]: ["all"] for r in rows}

    selected: List[Dict[str, Any]] = []
    reasons_map: Dict[str, List[str]] = {}

    for r in rows:
        cid = r["clip_id"]
        e_rec = edda_map.get(cid)
        w_rec = wv3_map.get(cid)
        h_rec = hviske_map.get(cid)
        reasons: List[str] = []

        h5_rec = (hviske_v5_map or {}).get(cid)
        e_txt = (e_rec or {}).get("text", "")
        w_txt = (w_rec or {}).get("text", "")
        h_txt = (h_rec or {}).get("text", "")
        h5_txt = (h5_rec or {}).get("text", "")

        if w_rec and w_rec.get("detected_lang") and w_rec["detected_lang"] != "da":
            reasons.append(f"wv3_lang={w_rec['detected_lang']}")

        if e_rec and w_rec and not e_rec.get("error") and not w_rec.get("error"):
            wer_ew = word_error_rate(e_txt, w_txt)
            wer_hw = word_error_rate(h_txt, w_txt) if (h_rec and not h_rec.get("error") and h_txt) else wer_ew
            if wer_ew >= wer_thresh and wer_hw >= (wer_thresh - 0.05):
                reasons.append(f"high_wer(ew={wer_ew:.2f},hw={wer_hw:.2f})")
            n_e = len(normalize_text(e_txt).split())
            n_w = len(normalize_text(w_txt).split())
            if max(n_e, n_w) >= 6:
                ratio = min(n_e, n_w) / max(n_e, n_w)
                if ratio < len_ratio_low:
                    reasons.append(f"len_drop={ratio:.2f}({n_e}/{n_w})")

        combined_toks = set(normalize_text(f"{e_txt} {w_txt} {h_txt} {h5_txt}").split())
        cue_hits = sorted(combined_toks & _EN_TRIGGER_CUES)
        if len(cue_hits) >= 2:
            reasons.append(f"en_cues={','.join(cue_hits[:4])}")

        if reasons:
            selected.append(r)
            reasons_map[cid] = reasons

    return selected, reasons_map


def merge_teacher_outputs(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    teacher_names: Sequence[str],
    run_stats: Optional[Dict[str, Any]] = None,
) -> Path:
    """Merge original manifest rows with all available teacher_*.jsonl outputs."""
    maps: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name in teacher_names:
        p = out_dir / f"teacher_{name}.jsonl"
        if p.exists():
            maps[name] = load_existing_teacher_jsonl(p)

    for p in sorted(out_dir.glob("teacher_*.jsonl")):
        tname = p.stem.replace("teacher_", "", 1)
        if tname not in maps:
            maps[tname] = load_existing_teacher_jsonl(p)

    merged_path = out_dir / "teachers_merged.jsonl"
    coverage: Dict[str, int] = {t: 0 for t in maps}

    with merged_path.open("w", encoding="utf-8") as fout:
        for r in rows:
            cid = r["clip_id"]
            out_rec = dict(r)
            teachers_block: Dict[str, Any] = {}
            for tname, tmap in maps.items():
                if cid in tmap:
                    rec = tmap[cid]
                    teachers_block[tname] = {
                        "text": rec.get("text", ""),
                        "detected_lang": rec.get("detected_lang"),
                        "error": rec.get("error"),
                        **({"trigger_reasons": rec["trigger_reasons"]} if "trigger_reasons" in rec else {}),
                    }
                    if not rec.get("error"):
                        coverage[tname] += 1
            out_rec["teachers"] = teachers_block
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    summary = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "total_clips": len(rows),
        "merged_path": str(merged_path),
        "teacher_coverage": coverage,
        "run_stats": run_stats or {},
    }
    (out_dir / "teachers_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[merge] Wrote {len(rows)} records -> {merged_path} | coverage={coverage}", flush=True)
    return merged_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sequential single-teacher GPU ASR runner (edda, whisper_v3, hviske_v6, hviske_v5_3, selective whisper_v3_en)."
    )
    p.add_argument("--manifest", required=True, help="Input JSONL manifest with clip_id & audio_path")
    p.add_argument("--out-dir", required=True, help="Output directory for teacher_*.jsonl and teachers_merged.jsonl")
    p.add_argument(
        "--teachers",
        default="edda,whisper_v3,hviske_v6",
        help="Comma-separated teachers to run (choices: edda,whisper_v3,hviske_v6,hviske_v5_3,whisper_v3_en)",
    )
    p.add_argument(
        "--edda-model",
        default=TEACHER_REPOS["edda"],
        help=(
            f"HF model repo for edda teacher (default: {TEACHER_REPOS['edda']}; "
            "fast conversational alt: danish-foundation-models/edda-v0.2)"
        ),
    )
    p.add_argument("--batch-size", type=int, default=24, help="Batch size for Whisper teachers (default: 24)")
    p.add_argument("--hviske-batch-size", type=int, default=None, help="Batch size for hviske_v6 (defaults to --batch-size)")
    p.add_argument("--hviske-v5-batch-size", type=int, default=None, help="Batch size for hviske_v5_3 (defaults to --batch-size)")
    p.add_argument("--hviske-v5-beams", type=int, default=1, help="Beam size for hviske_v5_3 (default: 1; use 5 for max accuracy)")
    p.add_argument("--num-beams", type=int, default=3, help="Beam size for Whisper teachers (default: 3)")
    p.add_argument("--limit", type=int, default=None, help="Process at most N manifest rows (for smoke testing)")
    p.add_argument("--device", default="cuda", help="Device: cuda or cpu (default: cuda)")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Model precision (default: bf16)")
    p.add_argument(
        "--whisper-en-wer-thresh",
        type=float,
        default=0.45,
        help="Disagreement WER threshold to trigger selective whisper_v3_en pass (default: 0.45)",
    )
    p.add_argument("--whisper-en-all", action="store_true", help="Run whisper_v3_en on ALL clips instead of selective subset")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    requested = [t.strip() for t in args.teachers.split(",") if t.strip()]
    invalid = [t for t in requested if t not in TEACHER_REPOS]
    if invalid:
        raise ValueError(f"Unknown teacher(s): {invalid}. Supported: {list(TEACHER_REPOS.keys())}")

    ordered_teachers = [t for t in requested if t != "whisper_v3_en"]
    if "whisper_v3_en" in requested:
        ordered_teachers.append("whisper_v3_en")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False. Pass --device cpu for CPU tests.")

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    if device == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    rows = load_manifest(manifest_path, limit=args.limit)
    print(f"[run_teachers] Loaded {len(rows)} clips from {manifest_path}", flush=True)
    edda_note = f" | edda_model={args.edda_model}" if "edda" in ordered_teachers else ""
    print(f"[run_teachers] Teachers order: {ordered_teachers} | device={device} | dtype={dtype}{edda_note}", flush=True)

    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    run_stats: Dict[str, Any] = {}
    for tname in ordered_teachers:
        out_jsonl = out_dir / f"teacher_{tname}.jsonl"
        if tname == "edda":
            results[tname], run_stats[tname] = run_whisper_teacher(
                "edda",
                args.edda_model,
                rows,
                out_jsonl,
                language="da",
                batch_size=args.batch_size,
                num_beams=args.num_beams,
                device=device,
                dtype=dtype,
            )
        elif tname == "whisper_v3":
            results[tname], run_stats[tname] = run_whisper_teacher(
                "whisper_v3",
                TEACHER_REPOS["whisper_v3"],
                rows,
                out_jsonl,
                language=None,
                batch_size=args.batch_size,
                num_beams=args.num_beams,
                device=device,
                dtype=dtype,
            )
        elif tname == "hviske_v6":
            results[tname], run_stats[tname] = run_hviske_v6_teacher(
                rows,
                out_jsonl,
                batch_size=args.hviske_batch_size or args.batch_size,
                device=device,
                dtype=dtype,
            )
        elif tname == "hviske_v5_3":
            results[tname], run_stats[tname] = run_hviske_v5_3_teacher(
                rows,
                out_jsonl,
                batch_size=args.hviske_v5_batch_size or args.batch_size,
                num_beams=args.hviske_v5_beams,
                device=device,
                dtype=dtype,
            )
        elif tname == "whisper_v3_en":
            edda_map = results.get("edda") or load_existing_teacher_jsonl(out_dir / "teacher_edda.jsonl")
            wv3_map = results.get("whisper_v3") or load_existing_teacher_jsonl(out_dir / "teacher_whisper_v3.jsonl")
            hviske_map = results.get("hviske_v6") or load_existing_teacher_jsonl(out_dir / "teacher_hviske_v6.jsonl")
            hviske_v5_map = results.get("hviske_v5_3") or load_existing_teacher_jsonl(out_dir / "teacher_hviske_v5_3.jsonl")
            sel_rows, reasons_map = select_clips_for_whisper_en(
                rows,
                edda_map,
                wv3_map,
                hviske_map,
                hviske_v5_map=hviske_v5_map or None,
                wer_thresh=args.whisper_en_wer_thresh,
                run_all=args.whisper_en_all,
            )
            print(
                f"[whisper_v3_en] Selective trigger flagged {len(sel_rows)}/{len(rows)} clips "
                f"({100.0 * len(sel_rows) / max(len(rows), 1):.1f}%)",
                flush=True,
            )
            results[tname], run_stats[tname] = run_whisper_teacher(
                "whisper_v3_en",
                TEACHER_REPOS["whisper_v3_en"],
                sel_rows,
                out_jsonl,
                language="en",
                batch_size=args.batch_size,
                num_beams=args.num_beams,
                device=device,
                dtype=dtype,
                trigger_reasons=reasons_map,
            )

    merge_teacher_outputs(rows, out_dir, ordered_teachers, run_stats=run_stats)


if __name__ == "__main__":
    main()
