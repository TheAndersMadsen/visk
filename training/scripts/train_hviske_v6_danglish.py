#!/usr/bin/env python3
"""
BF16 LoRA + Full-Rank Audio Projector Fine-Tuning Pipeline for `syvai/hviske-v6`
(RoPE Whisper-large-v3-turbo Encoder + Qwen3-0.6B Decoder) on Danglish.

Key design guarantees:
  1. Uses the exact same manifests produced by `assemble_dataset.py`:
       - `~/danglish-asr/data/merged/train_final.jsonl`
       - `~/danglish-asr/data/merged/val_final.jsonl`
       - `~/danglish-asr/data/merged/val_eval_subset.jsonl`
     Automatically deduplicates Whisper dual-conditioned twin rows by `clip_id` so
     `Hviske-v6` (language-agnostic Audio-LLM with no `<|da|>`/`<|en|>` lock) trains on
     strictly 1 clean pass per unique clip.
  2. Conditioning & token alignment match `HviskeASR.transcribe(..., cased=True, punctuated=True)`
     100% identically:
       - Whole-second `bucket_frames` padding + Whisper `LogMel(128)` front-end.
       - Input sequence: `[audio_0..audio_{n-1}] [<|cased|>=151670] [<|punc|>=151672] [<|im_start|>=151644] t_1..t_k [<|im_end|>=151645]`
       - NO leading space on `t_1` (empirically verified: loss 0.0076 vs 0.5445 on stock hviske-v6).
       - Loss masked (`-100`) on audio, style control tokens, BOS (`151644`), and right padding;
         loss computed strictly on `t_1..t_k` + EOS (`151645`).
       - Silence clips (`is_silence=True, text=""`) supervise immediate EOS (`151645`) after BOS.
  3. Verified `transformers 5.27.1` compatibility:
       - Patches `_tied_weights_keys` to dict `{"llm.lm_head.weight": "llm.model.embed_tokens.weight"}`.
       - Unconditionally rebuilds non-persistent `FrameRotary` `cos_cached`/`sin_cached` buffers
         after every `from_pretrained()` (meta-init leaves them zero/garbage in transformers 5.x).
       - Enables non-reentrant gradient checkpointing across BOTH Qwen3 LLM and RoPE Whisper
         encoder layers (`<= 14 GB` peak VRAM at `batch_size=8`).
       - Keeps trainable LoRA + projector parameters in FP32 master weights under BF16 autocast,
         and runs periodic mid-training greedy `HviskeASR` evaluation without downcasting live
         FP32 trainable parameters.
  4. Saves `best_lora/` (by composite Danglish/DA/EN WER + ETPR + DTPR score) and cleanly merges
     (`merge_and_unload()`) into a self-contained standalone HF directory (default:
     `~/danglish-asr/models/exports/hviske_v6_danglish_v1/`) with patched `modeling_whisper_qwen.py`
     so `AutoModel.from_pretrained(..., trust_remote_code=True)` and `HviskeASR.from_pretrained(...)`
     work out of the box with zero manual workarounds.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
import types
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from transformers.dynamic_module_utils import get_class_from_dynamic_module

# Reuse exact normalization, WER/CER, ETPR, DTPR, and hallucination checks from eval_hf_gpu.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_hf_gpu import (  # noqa: E402
    _DANISH_WORDS,
    auto_extract_english_terms,
    bucket_is_danglish,
    bucket_is_pure_da,
    bucket_is_pure_en,
    compute_dtpr,
    compute_etpr,
    compute_wer_cer,
    detect_hallucination_flags,
    is_english_leading_item,
    normalize_text,
)

SAMPLE_RATE = 16_000
HOP = 160
MEL_BUCKET = 100
MAX_MEL = 3000
MAX_CLIP_SAMPLES = 30 * SAMPLE_RATE

DEFAULT_LORA_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,out_proj,fc1,fc2"
)
DEFAULT_MODULES_TO_SAVE = "norm,proj"


# ---------------------------------------------------------------------------
# Generic helpers & Danish term fallback
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_audio_16k(audio_path: str, max_samples: Optional[int] = MAX_CLIP_SAMPLES) -> np.ndarray:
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
    if max_samples is not None and len(wav) > max_samples:
        wav = wav[:max_samples]
    return np.ascontiguousarray(wav, dtype=np.float32)


def auto_extract_danish_terms(ref_text: str, english_terms: Optional[Sequence[str]] = None) -> List[str]:
    en_toks: Set[str] = set()
    for t in (english_terms or []):
        for w in normalize_text(str(t)).split():
            en_toks.add(w)
    out: List[str] = []
    for tok in normalize_text(ref_text).split():
        if tok in en_toks:
            continue
        if len(tok) >= 4 and (tok in _DANISH_WORDS or any(ch in tok for ch in "æøå")):
            out.append(tok)
    return out


def release_cuda(*objs: Any) -> None:
    for o in objs:
        try:
            if hasattr(o, "to"):
                o.to("cpu")
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Hviske-v6 loading, transformers 5.x fixes, and encoder checkpointing
# ---------------------------------------------------------------------------

def resolve_hviske_dir(model_ref: str) -> Path:
    p = Path(model_ref).expanduser()
    if p.exists() and p.is_dir():
        return p.resolve()
    try:
        return Path(snapshot_download(repo_id=model_ref, local_files_only=True))
    except Exception:
        return Path(snapshot_download(repo_id=model_ref, local_files_only=False))


def verify_frame_rotary(model: nn.Module) -> None:
    """Assert FrameRotary cos_cached/sin_cached are mathematically valid (non-zero, unit norm)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    rot = base.rotary
    cos = rot.cos_cached.detach().float()
    sin = rot.sin_cached.detach().float()
    if cos.ndim != 4 or sin.ndim != 4 or cos.shape != sin.shape:
        raise RuntimeError(f"Unexpected FrameRotary shapes: cos={cos.shape}, sin={sin.shape}")
    if not torch.isfinite(cos).all() or not torch.isfinite(sin).all():
        raise RuntimeError("FrameRotary buffers contain NaN/Inf!")
    # At frame position 0, angle=0 -> cos(0)=1.0, sin(0)=0.0 identically.
    if not torch.allclose(cos[:, :, 0, :], torch.ones_like(cos[:, :, 0, :]), atol=1e-4):
        raise RuntimeError(
            f"FrameRotary cos_cached corrupted at pos 0 (max={cos[:, :, 0, :].abs().max().item():.6f})"
        )
    if not torch.allclose(sin[:, :, 0, :], torch.zeros_like(sin[:, :, 0, :]), atol=1e-4):
        raise RuntimeError(
            f"FrameRotary sin_cached corrupted at pos 0 (max={sin[:, :, 0, :].abs().max().item():.6f})"
        )
    norm_err = (cos * cos + sin * sin - 1.0).abs().max().item()
    if norm_err > 1e-4:
        raise RuntimeError(f"FrameRotary unit circle check failed: max |cos^2+sin^2-1| = {norm_err:.6f}")


def rebuild_frame_rotary(model: nn.Module) -> None:
    """Unconditionally rebuild FrameRotary non-persistent buffers after from_pretrained()."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    rot = base.rotary
    dev = rot.cos_cached.device
    max_pos = int(rot.cos_cached.shape[2])
    cos, sin = rot._build(max_pos)
    rot.cos_cached = cos.to(device=dev)
    rot.sin_cached = sin.to(device=dev)
    verify_frame_rotary(base)


def patch_encoder_gradient_checkpointing(model: nn.Module) -> None:
    """
    Patch the dynamic module's `_encode_rotary` so `encoder.gradient_checkpointing=True`
    actually checkpoints each of the 32 RoPE Whisper encoder layers using non-reentrant
    `torch.utils.checkpoint.checkpoint` during training!
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    mod = sys.modules.get(base.__class__.__module__)
    if mod is None or getattr(mod, "_danglish_enc_ckpt_patched", False):
        return
    rotary_attn_fn = getattr(mod, "_rotary_self_attention", None)
    if rotary_attn_fn is None:
        return

    def _rotary_encoder_layer(layer, x: torch.Tensor, rotary) -> torch.Tensor:
        residual = x
        h = layer.self_attn_layer_norm(x)
        h, _ = rotary_attn_fn(layer.self_attn, h, rotary)
        x = residual + h
        residual = x
        h = layer.final_layer_norm(x)
        h = layer.fc2(layer.activation_fn(layer.fc1(h)))
        return residual + h

    def _encode_rotary_ckpt(encoder, rotary, input_features: torch.Tensor) -> torch.Tensor:
        x = nn.functional.gelu(encoder.conv1(input_features))
        x = nn.functional.gelu(encoder.conv2(x))
        x = x.permute(0, 2, 1)
        use_ckpt = bool(getattr(encoder, "gradient_checkpointing", False) and encoder.training)
        for layer in encoder.layers:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    _rotary_encoder_layer, layer, x, rotary, use_reentrant=False
                )
            else:
                x = _rotary_encoder_layer(layer, x, rotary)
        return encoder.layer_norm(x)

    setattr(mod, "_encode_rotary", _encode_rotary_ckpt)
    setattr(mod, "_danglish_enc_ckpt_patched", True)


def load_hviske_v6(
    model_ref: str,
    *,
    dtype: torch.dtype,
    device: Optional[str] = None,
    lora_dir: Optional[str] = None,
    merge_lora: bool = False,
) -> Tuple[nn.Module, Any, Path, Dict[str, Any]]:
    """
    Load `syvai/hviske-v6` or a fine-tuned export directory with verified transformers 5.27.1 fixes.
    Returns `(model, tokenizer, snap_dir, classes_dict)`.
    """
    snap_dir = resolve_hviske_dir(model_ref)
    cls_cfg = get_class_from_dynamic_module("configuration_whisper_qwen.WhisperQwenConfig", str(snap_dir))
    cls_model = get_class_from_dynamic_module("modeling_whisper_qwen.WhisperQwenForASR", str(snap_dir))
    cls_asr = get_class_from_dynamic_module("processing_whisper_qwen.HviskeASR", str(snap_dir))
    cls_mel = get_class_from_dynamic_module("processing_whisper_qwen.LogMel", str(snap_dir))
    fn_bucket = get_class_from_dynamic_module("processing_whisper_qwen.bucket_frames", str(snap_dir))
    fn_chunks = get_class_from_dynamic_module("processing_whisper_qwen.plan_chunks", str(snap_dir))
    fn_collapse = get_class_from_dynamic_module("processing_whisper_qwen.collapse_repeats", str(snap_dir))

    # Verified transformers 5.27.1 fix #1: dict format for _tied_weights_keys
    cls_model._tied_weights_keys = {"llm.lm_head.weight": "llm.model.embed_tokens.weight"}

    cfg = cls_cfg.from_pretrained(str(snap_dir))
    model = cls_model.from_pretrained(str(snap_dir), config=cfg, dtype=dtype)

    # Verified transformers 5.27.1 fix #2: unconditionally rebuild non-persistent FrameRotary buffers
    rebuild_frame_rotary(model)

    # Ensure encoder embed_positions remains zeroed and frozen
    model.encoder.embed_positions.weight.data.zero_()
    model.encoder.embed_positions.weight.requires_grad_(False)

    # Ensure encoder gradient checkpointing support is wired into `_encode_rotary`
    patch_encoder_gradient_checkpointing(model)

    if lora_dir:
        lora_path = Path(lora_dir).expanduser().resolve()
        model = PeftModel.from_pretrained(model, str(lora_path))
        if merge_lora:
            model = model.merge_and_unload()
            rebuild_frame_rotary(model)

    if device is not None:
        model = model.to(device)
        rebuild_frame_rotary(model)

    tok = AutoTokenizer.from_pretrained(str(snap_dir), trust_remote_code=True)

    classes = {
        "WhisperQwenConfig": cls_cfg,
        "WhisperQwenForASR": cls_model,
        "HviskeASR": cls_asr,
        "LogMel": cls_mel,
        "bucket_frames": fn_bucket,
        "plan_chunks": fn_chunks,
        "collapse_repeats": fn_collapse,
    }
    return model, tok, snap_dir, classes


def build_non_mutating_asr(
    model: nn.Module,
    tokenizer: Any,
    *,
    device: str,
    autocast_dtype: torch.dtype,
    use_autocast: bool,
    classes: Dict[str, Any],
):
    """
    Construct a `HviskeASR` wrapper WITHOUT calling `model.to(device, dtype)`, so live FP32
    trainable LoRA/projector weights are never silently downcast during mid-training evaluation.
    Uses `HviskeASR.transcribe()` and `HviskeASR.transcribe_batch()` under autocast.
    """
    cls_asr = classes["HviskeASR"]
    cls_mel = classes["LogMel"]

    asr = object.__new__(cls_asr)
    asr.device = device
    asr.dtype = autocast_dtype if use_autocast else torch.float32
    asr.model = model
    asr.tokenizer = tokenizer
    n_mels = int(model.config.whisper.get("num_mel_bins", 128))
    asr.mel = cls_mel(n_mels).to(device)

    orig_transcribe_batch = types.MethodType(cls_asr.transcribe_batch, asr)

    def _safe_transcribe_batch(waveforms, *, cased=None, punctuated=None, max_new_tokens=440, **gen):
        dev_type = "cuda" if str(device).startswith("cuda") else "cpu"
        with torch.no_grad():
            with torch.amp.autocast(device_type=dev_type, dtype=autocast_dtype, enabled=use_autocast):
                return orig_transcribe_batch(
                    waveforms,
                    cased=cased,
                    punctuated=punctuated,
                    max_new_tokens=max_new_tokens,
                    **gen,
                )

    asr.transcribe_batch = _safe_transcribe_batch
    return asr


# ---------------------------------------------------------------------------
# Dataset deduplication, Dataset, Length-Bucketed Sampler, Collator
# ---------------------------------------------------------------------------

def deduplicate_manifest_by_clip_id(
    rows: Sequence[Dict[str, Any]],
    *,
    keep_upsample_copies: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Deduplicate Whisper-oriented manifests (which contain dual-conditioned `<|da|>`/`<|en|>` twins
    and optionally upsample copies) for `Hviske-v6`.

    Default (`keep_upsample_copies=False`): strictly 1 clean pass per unique `clip_id`, always
    preferring the primary non-dual-conditioned row (`is_dual_conditioned != True`, `upsample_copy == 1`).
    """
    dropped_dual = 0
    dropped_upsample = 0
    dropped_other = 0

    by_key: Dict[Any, Dict[str, Any]] = {}
    order: List[Any] = []

    def _priority(r: Dict[str, Any]) -> Tuple[int, int]:
        is_dual = 1 if r.get("is_dual_conditioned") else 0
        up_copy = int(r.get("upsample_copy") or 1)
        return (is_dual, up_copy)

    for idx, r in enumerate(rows):
        cid = str(r.get("clip_id") or r.get("id") or f"row_{idx:06d}")
        key = (cid, int(r.get("upsample_copy") or 1)) if keep_upsample_copies else cid
        if key not in by_key:
            by_key[key] = r
            order.append(key)
        else:
            prev = by_key[key]
            if _priority(r) < _priority(prev):
                loser = prev
                by_key[key] = r
            else:
                loser = r
            if loser.get("is_dual_conditioned"):
                dropped_dual += 1
            elif int(loser.get("upsample_copy") or 1) > 1:
                dropped_upsample += 1
            else:
                dropped_other += 1

    # If keep_upsample_copies=True, still drop pure dual-conditioned rows whose primary clip_id exists
    if keep_upsample_copies:
        primary_cids = {
            str(r.get("clip_id") or r.get("id"))
            for r in by_key.values()
            if not r.get("is_dual_conditioned")
        }
        deduped: List[Dict[str, Any]] = []
        for k in order:
            r = by_key[k]
            cid = str(r.get("clip_id") or r.get("id"))
            if r.get("is_dual_conditioned") and cid in primary_cids:
                dropped_dual += 1
                continue
            deduped.append(r)
    else:
        deduped = [by_key[k] for k in order]

    bucket_counts = Counter(str(r.get("bucket") or "unknown") for r in deduped)
    silence_count = sum(1 for r in deduped if r.get("is_silence") or not str(r.get("text") or "").strip())
    total_hours = sum(float(r.get("duration_s") or 0.0) for r in deduped) / 3600.0
    stats = {
        "raw_rows": len(rows),
        "kept_rows": len(deduped),
        "unique_clips": len({str(r.get("clip_id") or r.get("id")) for r in deduped}),
        "dropped_dual_conditioned": dropped_dual,
        "dropped_upsample_dups": dropped_upsample,
        "dropped_other_dups": dropped_other,
        "silence_rows": silence_count,
        "total_hours": round(total_hours, 3),
        "bucket_counts": dict(sorted(bucket_counts.items())),
    }
    return deduped, stats


class HviskeDanglishDataset(Dataset):
    """Dataset returning raw 16 kHz mono waveforms + clean transcripts for `Hviske-v6`."""

    def __init__(
        self,
        rows: Sequence[Dict[str, Any]],
        *,
        is_train: bool = True,
        gain_jitter: bool = True,
        gain_jitter_min: float = 0.7,
        gain_jitter_max: float = 1.3,
    ):
        self.rows = list(rows)
        self.is_train = is_train
        self.gain_jitter = gain_jitter and is_train
        self.gain_jitter_min = float(gain_jitter_min)
        self.gain_jitter_max = float(gain_jitter_max)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        wav = load_audio_16k(row["audio_path"], max_samples=MAX_CLIP_SAMPLES)
        if wav.size == 0:
            wav = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)

        is_silence = bool(row.get("is_silence", False))
        text = " ".join((row.get("text") or "").strip().split())
        if is_silence:
            text = ""

        if self.gain_jitter and not is_silence and wav.size > 0:
            gain = random.uniform(self.gain_jitter_min, self.gain_jitter_max)
            wav = np.clip(wav * gain, -1.0, 1.0).astype(np.float32, copy=False)

        return {
            "clip_id": str(row.get("clip_id") or row.get("id") or f"idx_{idx}"),
            "wav": wav,
            "text": text,
            "is_silence": is_silence or (text == ""),
            "bucket": str(row.get("bucket") or "unknown"),
        }


class LengthBucketBatchSampler(Sampler[List[int]]):
    """
    Stochastic length-bucketed batch sampler for RoPE audio encoders.
    Groups clips of similar duration inside megabatches to minimize mel padding waste while
    shuffling batch order every epoch.
    """

    def __init__(
        self,
        durations: Sequence[float],
        batch_size: int,
        *,
        megabatch_mult: int = 32,
        seed: int = 42,
        shuffle: bool = True,
    ):
        self.durations = [float(d) if d and d > 0 else 10.0 for d in durations]
        self.batch_size = int(batch_size)
        self.megabatch_size = max(self.batch_size, self.batch_size * int(megabatch_mult))
        self.seed = int(seed)
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return (len(self.durations) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.durations)
        indices = list(range(n))
        rng = random.Random(self.seed + self.epoch * 1009)
        if self.shuffle:
            rng.shuffle(indices)
            batches: List[List[int]] = []
            for start in range(0, n, self.megabatch_size):
                mega = indices[start : start + self.megabatch_size]
                mega.sort(key=lambda i: self.durations[i] + rng.uniform(-0.35, 0.35))
                for bstart in range(0, len(mega), self.batch_size):
                    batches.append(mega[bstart : bstart + self.batch_size])
            rng.shuffle(batches)
            for b in batches:
                yield b
        else:
            indices.sort(key=lambda i: self.durations[i])
            for bstart in range(0, n, self.batch_size):
                yield indices[bstart : bstart + self.batch_size]


class HviskeDanglishCollator:
    """
    Pads waveforms to whole-second `bucket_frames` (matching `HviskeASR.transcribe_batch` 1:1)
    and builds right-padded `input_ids` in exact `WhisperQwenForASR.forward()` format:
        `[<|cased|>, <|punc|>, <|im_start|>, t_1, ..., t_k, <|im_end|>]`
    """

    def __init__(
        self,
        tokenizer: Any,
        config: Any,
        *,
        bucket_frames_fn,
        cased: Optional[bool] = True,
        punctuated: Optional[bool] = True,
        style_drop_prob: float = 0.0,
        max_target_tokens: int = 440,
        is_train: bool = True,
    ):
        self.tokenizer = tokenizer
        self.config = config
        self.bucket_frames_fn = bucket_frames_fn
        self.cased = cased
        self.punctuated = punctuated
        self.style_drop_prob = float(style_drop_prob) if is_train else 0.0
        self.max_target_tokens = int(max_target_tokens)
        self.is_train = is_train

        self.bos_id = int(config.bos_token_id)   # 151644 (<|im_start|>)
        self.eos_id = int(config.eos_token_id)   # 151645 (<|im_end|>)
        self.pad_id = int(config.pad_token_id)   # 151643 (<|endoftext|>)
        self.style_tokens: Dict[str, int] = dict(config.style_tokens or {})

        self.control_ids: List[int] = []
        if self.cased is not None and self.punctuated is not None and self.style_tokens:
            k_case = "<|cased|>" if self.cased else "<|nocase|>"
            k_punc = "<|punc|>" if self.punctuated else "<|nopunc|>"
            for k in (k_case, k_punc):
                if k in self.style_tokens:
                    self.control_ids.append(int(self.style_tokens[k]))

        # Defensive set of special IDs never allowed inside transcript targets
        self.forbidden_target_ids: Set[int] = {
            self.bos_id,
            self.eos_id,
            self.pad_id,
            *(int(v) for v in self.style_tokens.values()),
        }
        audio_tid = getattr(config, "audio_token_id", None)
        if audio_tid is not None:
            self.forbidden_target_ids.add(int(audio_tid))

    def encode_sample_ids(self, text: str, is_silence: bool) -> List[int]:
        use_ctrl = self.control_ids
        if self.style_drop_prob > 0.0 and random.random() < self.style_drop_prob:
            use_ctrl = []

        if is_silence or not text:
            target_ids: List[int] = []
        else:
            raw_ids = self.tokenizer.encode(text, add_special_tokens=False)
            target_ids = [int(t) for t in raw_ids if int(t) not in self.forbidden_target_ids]
            if len(target_ids) > self.max_target_tokens:
                target_ids = target_ids[: self.max_target_tokens]

        return list(use_ctrl) + [self.bos_id] + target_ids + [self.eos_id]

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        waves = [item["wav"] for item in batch]
        longest_s = max(len(w) for w in waves) / SAMPLE_RATE
        target_frames = int(self.bucket_frames_fn(longest_s))
        target_samples = target_frames * HOP

        wav_tensor = torch.zeros((len(batch), target_samples), dtype=torch.float32)
        mel_lens: List[int] = []
        for i, w in enumerate(waves):
            n = min(len(w), target_samples)
            wav_tensor[i, :n] = torch.as_tensor(w[:n], dtype=torch.float32)
            mel_lens.append(max(1, min(int(math.ceil(n / HOP)), target_frames)))

        seqs = [self.encode_sample_ids(item["text"], item["is_silence"]) for item in batch]
        input_lens = [len(s) for s in seqs]
        max_len = max(input_lens)
        input_ids = torch.full((len(batch), max_len), self.pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)

        return {
            "waveforms": wav_tensor,
            "mel_lens": torch.tensor(mel_lens, dtype=torch.long),
            "input_ids": input_ids,
            "input_lens": torch.tensor(input_lens, dtype=torch.long),
            "is_silence": [bool(item["is_silence"]) for item in batch],
            "clip_ids": [item["clip_id"] for item in batch],
        }


def apply_spec_augment(
    feats: torch.Tensor,
    mel_lens: torch.Tensor,
    is_silence: Sequence[bool],
    *,
    mask_time_prob: float = 0.05,
    mask_time_length: int = 10,
    mask_feature_prob: float = 0.04,
    mask_feature_length: int = 10,
) -> torch.Tensor:
    """In-place safe Whisper-style SpecAugment on (B, n_mels, T) log-mel features."""
    if mask_time_prob <= 0.0 and mask_feature_prob <= 0.0:
        return feats
    out = feats.clone()
    bsz, n_mels, _ = out.shape
    for i in range(bsz):
        if is_silence[i]:
            continue
        valid_t = int(mel_lens[i].item())
        if valid_t < 30:
            continue
        fill_val = out[i, :, :valid_t].mean()
        if mask_time_prob > 0.0:
            n_t_masks = max(1, int(valid_t * mask_time_prob / max(mask_time_length, 1)))
            for _ in range(n_t_masks):
                span = random.randint(1, min(mask_time_length, valid_t // 4))
                start = random.randint(0, max(0, valid_t - span))
                out[i, :, start : start + span] = fill_val
        if mask_feature_prob > 0.0:
            n_f_masks = max(1, int(n_mels * mask_feature_prob / max(mask_feature_length, 1)))
            for _ in range(n_f_masks):
                span = random.randint(1, min(mask_feature_length, n_mels // 4))
                start = random.randint(0, max(0, n_mels - span))
                out[i, start : start + span, :valid_t] = fill_val
    return out


# ---------------------------------------------------------------------------
# LoRA + Full-Rank Audio Projector setup
# ---------------------------------------------------------------------------

def apply_hviske_lora(
    model: nn.Module,
    *,
    r: int,
    alpha: int,
    dropout: float,
    target_modules: Sequence[str],
    modules_to_save: Sequence[str],
    resume_from_lora: Optional[str] = None,
) -> Tuple[PeftModel, Dict[str, Any]]:
    """Attach LoRA across encoder + Qwen3 LLM and full-rank `modules_to_save` for projector."""
    if resume_from_lora:
        peft_model = PeftModel.from_pretrained(
            model, str(Path(resume_from_lora).expanduser().resolve()), is_trainable=True
        )
    else:
        lora_cfg = LoraConfig(
            r=int(r),
            lora_alpha=int(alpha),
            lora_dropout=float(dropout),
            target_modules=list(target_modules),
            modules_to_save=list(modules_to_save) if modules_to_save else None,
            bias="none",
        )
        peft_model = get_peft_model(model, lora_cfg)

    # Keep all trainable weights (LoRA A/B + projector norm/proj) in FP32 master precision!
    for p in peft_model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()

    # Keep encoder embed_positions strictly frozen & zeroed
    base = peft_model.get_base_model()
    base.encoder.embed_positions.weight.data.zero_()
    base.encoder.embed_positions.weight.requires_grad_(False)

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    enc_lora_params = sum(
        p.numel() for n, p in peft_model.named_parameters()
        if p.requires_grad and ".encoder." in n and "lora_" in n
    )
    llm_lora_params = sum(
        p.numel() for n, p in peft_model.named_parameters()
        if p.requires_grad and ".llm." in n and "lora_" in n
    )
    proj_params = sum(
        p.numel() for n, p in peft_model.named_parameters()
        if p.requires_grad and "lora_" not in n
    )
    non_lora_names = [n for n, p in peft_model.named_parameters() if p.requires_grad and "lora_" not in n]

    stats = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 3),
        "encoder_lora_params": enc_lora_params,
        "llm_lora_params": llm_lora_params,
        "full_rank_params": proj_params,
        "full_rank_param_names": non_lora_names,
    }
    return peft_model, stats


def enable_gradient_checkpointing(model: nn.Module) -> None:
    """Enable non-reentrant gradient checkpointing on both Qwen3 LLM and RoPE Whisper encoder."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    patch_encoder_gradient_checkpointing(base)
    base.encoder.gradient_checkpointing = True
    if hasattr(base.llm, "activation_checkpointing_enable"):
        try:
            base.llm.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        base.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.llm.config.use_cache = False


# ---------------------------------------------------------------------------
# Mid-training Validation (val_loss + greedy HviskeASR WER/CER/ETPR/DTPR)
# ---------------------------------------------------------------------------

def compute_composite_score(metrics: Dict[str, Any]) -> float:
    """
    Balanced Danglish Audio-LLM validation composite score (LOWER IS BETTER):
      - 0.25 * danglish_wer              (overall Danglish WER across real + synth)
      - 0.15 * en_to_da_wer              (bidirectional EN->DA code-switching WER)
      - 0.20 * pure_da_wer               (Danish anchor preservation)
      - 0.15 * pure_en_wer               (English anchor preservation)
      - 0.125 * (1 - danglish_etpr_exact)
      - 0.125 * (1 - danglish_dtpr_exact)
      + 0.50 * loop_rate + 0.25 * silence_halluc_rate
    Renormalizes cleanly over available components; falls back to val_loss if no eval subset.
    """
    components: List[Tuple[float, float]] = []
    if metrics.get("danglish_wer") is not None:
        components.append((0.25, float(metrics["danglish_wer"])))
    if metrics.get("en_to_da_wer") is not None:
        components.append((0.15, float(metrics["en_to_da_wer"])))
    if metrics.get("pure_da_wer") is not None:
        components.append((0.20, float(metrics["pure_da_wer"])))
    if metrics.get("pure_en_wer") is not None:
        components.append((0.15, float(metrics["pure_en_wer"])))
    if metrics.get("danglish_etpr_exact") is not None:
        components.append((0.125, 1.0 - float(metrics["danglish_etpr_exact"])))
    if metrics.get("danglish_dtpr_exact") is not None:
        components.append((0.125, 1.0 - float(metrics["danglish_dtpr_exact"])))

    if not components:
        return float(metrics.get("val_loss", float("inf")))

    w_sum = sum(w for w, _ in components)
    score = sum((w / w_sum) * v for w, v in components)
    score += 0.50 * float(metrics.get("loop_rate") or 0.0)
    score += 0.25 * float(metrics.get("silence_halluc_rate") or 0.0)
    return round(score, 6)


def _aggregate_eval_slice(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not recs:
        return {"n": 0}
    n = len(recs)
    w_edits = sum(r["wer_cer"]["word_edits"] for r in recs)
    w_ref = sum(r["wer_cer"]["ref_words"] for r in recs)
    c_edits = sum(r["wer_cer"]["char_edits"] for r in recs)
    c_ref = sum(r["wer_cer"]["ref_chars"] for r in recs)

    en_tot = sum(r["etpr"]["total_terms"] for r in recs)
    en_ex = sum(r["etpr"]["matched_exact"] for r in recs)
    en_rel = sum(r["etpr"]["matched_relaxed"] for r in recs)

    da_tot = sum(r["dtpr"]["total_terms"] for r in recs)
    da_ex = sum(r["dtpr"]["matched_exact"] for r in recs)
    da_rel = sum(r["dtpr"]["matched_relaxed"] for r in recs)

    n_loop = sum(1 for r in recs if r["flags"]["repetition_loop"])
    n_runaway = sum(1 for r in recs if r["flags"]["runaway_length"])

    return {
        "n": n,
        "wer": round(w_edits / w_ref, 5) if w_ref else 0.0,
        "cer": round(c_edits / c_ref, 5) if c_ref else 0.0,
        "etpr_exact": round(en_ex / en_tot, 5) if en_tot else None,
        "etpr_relaxed": round(en_rel / en_tot, 5) if en_tot else None,
        "total_en_terms": en_tot,
        "dtpr_exact": round(da_ex / da_tot, 5) if da_tot else None,
        "dtpr_relaxed": round(da_rel / da_tot, 5) if da_tot else None,
        "total_da_terms": da_tot,
        "loop_rate": round(n_loop / n, 5),
        "runaway_rate": round(n_runaway / n, 5),
    }


@torch.no_grad()
def evaluate_hviske_validation(
    model: nn.Module,
    tokenizer: Any,
    mel_module: nn.Module,
    *,
    val_loader: Optional[DataLoader],
    val_eval_rows: Sequence[Dict[str, Any]],
    val_eval_waves: Dict[str, np.ndarray],
    classes: Dict[str, Any],
    device: str,
    use_bf16: bool,
    eval_batch_size: int,
    eval_max_new_tokens: int,
    eval_num_beams: int,
    cased: Optional[bool],
    punctuated: Optional[bool],
    step: int,
) -> Dict[str, Any]:
    """Compute validation loss + greedy `HviskeASR` WER/CER/ETPR/DTPR metrics on `val_eval_subset`."""
    was_training = model.training
    model.eval()
    dev_type = "cuda" if str(device).startswith("cuda") else "cpu"
    ac_dtype = torch.bfloat16 if use_bf16 else torch.float32
    t0 = time.time()

    results: Dict[str, Any] = {"step": step}
    try:
        # 1. Teacher-forced validation loss
        if val_loader is not None:
            total_loss = 0.0
            total_n = 0
            for batch in val_loader:
                wav = batch["waveforms"].to(device, non_blocking=True)
                mel_lens = batch["mel_lens"].to(device, non_blocking=True)
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                input_lens = batch["input_lens"].to(device, non_blocking=True)
                feats = mel_module(wav)
                with torch.amp.autocast(device_type=dev_type, dtype=ac_dtype, enabled=use_bf16):
                    out = model(feats, mel_lens, input_ids, input_lens)
                bsz = int(wav.shape[0])
                total_loss += float(out.loss.detach().float().item()) * bsz
                total_n += bsz
            results["val_loss"] = round(total_loss / max(total_n, 1), 5)

        # 2. Generative greedy/beam evaluation via non-mutating HviskeASR
        if val_eval_rows:
            asr = build_non_mutating_asr(
                model,
                tokenizer,
                device=device,
                autocast_dtype=ac_dtype,
                use_autocast=use_bf16,
                classes=classes,
            )
            waves = [val_eval_waves[r["audio_path"]] for r in val_eval_rows]
            hyps = asr.transcribe(
                waves,
                batch_size=eval_batch_size,
                cased=cased,
                punctuated=punctuated,
                max_new_tokens=eval_max_new_tokens,
                num_beams=eval_num_beams,
                do_sample=False,
            )
            if isinstance(hyps, str):
                hyps = [hyps]

            all_speech_recs: List[Dict[str, Any]] = []
            by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            danglish_recs: List[Dict[str, Any]] = []
            en_to_da_recs: List[Dict[str, Any]] = []
            da_with_en_recs: List[Dict[str, Any]] = []
            pure_da_recs: List[Dict[str, Any]] = []
            pure_en_recs: List[Dict[str, Any]] = []
            silence_recs: List[Dict[str, Any]] = []
            sample_preds: List[Dict[str, Any]] = []

            for row, hyp in zip(val_eval_rows, hyps):
                ref = (row.get("text") or "").strip()
                hyp_s = (hyp or "").strip()
                bucket = str(row.get("bucket") or "unknown")
                is_sil = bool(row.get("is_silence", False)) or (ref == "")

                if is_sil:
                    silence_recs.append({
                        "clip_id": row.get("clip_id"),
                        "hyp": hyp_s,
                        "non_empty": bool(normalize_text(hyp_s)),
                    })
                    continue

                en_terms = row.get("english_terms")
                if not isinstance(en_terms, list):
                    en_terms = auto_extract_english_terms(ref, bucket)
                da_terms = row.get("danish_terms")
                if not isinstance(da_terms, list) or not da_terms:
                    da_terms = (
                        auto_extract_danish_terms(ref, en_terms)
                        if (row.get("is_danglish") or bucket_is_danglish(bucket))
                        else []
                    )

                rec = {
                    "clip_id": row.get("clip_id"),
                    "bucket": bucket,
                    "ref": ref,
                    "hyp": hyp_s,
                    "wer_cer": compute_wer_cer(ref, hyp_s),
                    "etpr": compute_etpr(hyp_s, en_terms),
                    "dtpr": compute_dtpr(hyp_s, da_terms),
                    "flags": detect_hallucination_flags(ref, hyp_s, prompt_used=None),
                }
                all_speech_recs.append(rec)
                by_bucket[bucket].append(rec)

                is_dg = bool(row.get("is_danglish")) or bucket_is_danglish(bucket)
                if is_dg:
                    danglish_recs.append(rec)
                    if bool(row.get("is_en_to_da")) or is_english_leading_item(row):
                        en_to_da_recs.append(rec)
                    else:
                        da_with_en_recs.append(rec)
                elif bucket_is_pure_en(bucket):
                    pure_en_recs.append(rec)
                elif bucket_is_pure_da(bucket):
                    pure_da_recs.append(rec)

                if len(sample_preds) < 6:
                    sample_preds.append({"clip_id": rec["clip_id"], "bucket": bucket, "ref": ref, "hyp": hyp_s})

            overall = _aggregate_eval_slice(all_speech_recs)
            dg_agg = _aggregate_eval_slice(danglish_recs)
            en2da_agg = _aggregate_eval_slice(en_to_da_recs)
            da_en_agg = _aggregate_eval_slice(da_with_en_recs)
            da_agg = _aggregate_eval_slice(pure_da_recs)
            en_agg = _aggregate_eval_slice(pure_en_recs)

            results["overall"] = overall
            results["by_bucket"] = {b: _aggregate_eval_slice(rs) for b, rs in sorted(by_bucket.items())}
            results["danglish_wer"] = dg_agg.get("wer") if dg_agg.get("n") else None
            results["danglish_cer"] = dg_agg.get("cer") if dg_agg.get("n") else None
            results["danglish_etpr_exact"] = dg_agg.get("etpr_exact") if dg_agg.get("n") else None
            results["danglish_etpr_relaxed"] = dg_agg.get("etpr_relaxed") if dg_agg.get("n") else None
            results["danglish_dtpr_exact"] = dg_agg.get("dtpr_exact") if dg_agg.get("n") else None
            results["danglish_dtpr_relaxed"] = dg_agg.get("dtpr_relaxed") if dg_agg.get("n") else None
            results["en_to_da_wer"] = en2da_agg.get("wer") if en2da_agg.get("n") else None
            results["en_to_da_dtpr_exact"] = en2da_agg.get("dtpr_exact") if en2da_agg.get("n") else None
            results["da_with_en_wer"] = da_en_agg.get("wer") if da_en_agg.get("n") else None
            results["da_with_en_etpr_exact"] = da_en_agg.get("etpr_exact") if da_en_agg.get("n") else None
            results["pure_da_wer"] = da_agg.get("wer") if da_agg.get("n") else None
            results["pure_en_wer"] = en_agg.get("wer") if en_agg.get("n") else None
            results["loop_rate"] = overall.get("loop_rate", 0.0)
            results["runaway_rate"] = overall.get("runaway_rate", 0.0)
            if silence_recs:
                results["silence_n"] = len(silence_recs)
                results["silence_halluc_rate"] = round(
                    sum(1 for x in silence_recs if x["non_empty"]) / len(silence_recs), 5
                )
            results["sample_preds"] = sample_preds

        results["composite_score"] = compute_composite_score(results)
        results["eval_elapsed_s"] = round(time.time() - t0, 2)
    finally:
        if was_training:
            model.train()
    return results


# ---------------------------------------------------------------------------
# Standalone HF Merge & Export (with patched transformers 5.x custom modeling)
# ---------------------------------------------------------------------------

def patch_modeling_file_for_export(src_py: Path, dst_py: Path) -> None:
    """
    Copy `modeling_whisper_qwen.py` to `dst_py` with idempotent transformers 5.x fixes:
      1. Dict `_tied_weights_keys = {"llm.lm_head.weight": "llm.model.embed_tokens.weight"}`.
      2. Automatic `FrameRotary` buffer rebuild inside `WhisperQwenForASR._init_weights` AND
         a defensive check in `FrameRotary.forward` against zeroed/uninitialized meta buffers.
      3. Non-reentrant encoder gradient checkpointing inside `_encode_rotary`.
    """
    code = src_py.read_text(encoding="utf-8")

    # 1. Dict _tied_weights_keys
    code = code.replace(
        '_tied_weights_keys = ["llm.lm_head.weight"]',
        '_tied_weights_keys = {"llm.lm_head.weight": "llm.model.embed_tokens.weight"}',
    )

    # 2. Defensive FrameRotary.forward guard (idempotent)
    old_rot_fwd = (
        "    def forward(self, n: int, device, dtype):\n"
        "        if n > self.cos_cached.shape[2]:                 # longer clip than precomputed\n"
        "            cos, sin = self._build(n)\n"
        "            self.cos_cached, self.sin_cached = cos.to(device), sin.to(device)\n"
    )
    new_rot_fwd = (
        "    def forward(self, n: int, device, dtype):\n"
        "        # Guard against longer clips OR transformers 5.x meta-init uninitialized/zeroed buffers\n"
        "        c0 = self.cos_cached[:, :, :1].float()\n"
        "        needs_rebuild = (n > self.cos_cached.shape[2]) or (not torch.isfinite(c0).all()) or ((c0 - 1.0).abs().max().item() > 1e-4)\n"
        "        if needs_rebuild:\n"
        "            cos, sin = self._build(max(n, self.cos_cached.shape[2]))\n"
        "            self.cos_cached, self.sin_cached = cos.to(device), sin.to(device)\n"
    )
    if old_rot_fwd in code:
        code = code.replace(old_rot_fwd, new_rot_fwd, 1)

    # 3. _init_weights override on WhisperQwenForASR to materialize FrameRotary buffers immediately
    anchor_post_init = "        self.post_init()\n"
    init_weights_method = (
        "        self.post_init()\n\n"
        "    def _init_weights(self, module):\n"
        "        super()._init_weights(module)\n"
        "        if isinstance(module, FrameRotary):\n"
        "            cos, sin = module._build(module.cos_cached.shape[2])\n"
        "            module.cos_cached.copy_(cos.to(device=module.cos_cached.device, dtype=module.cos_cached.dtype))\n"
        "            module.sin_cached.copy_(sin.to(device=module.sin_cached.device, dtype=module.sin_cached.dtype))\n"
    )
    if "def _init_weights(self, module):" not in code and anchor_post_init in code:
        code = code.replace(anchor_post_init, init_weights_method, 1)

    # 4. Encoder gradient checkpointing in _encode_rotary
    old_enc_loop = (
        "    for layer in encoder.layers:\n"
        "        residual = x\n"
        "        h = layer.self_attn_layer_norm(x)\n"
        "        h, _ = _rotary_self_attention(layer.self_attn, h, rotary)\n"
        "        x = residual + h\n"
        "        residual = x\n"
        "        h = layer.final_layer_norm(x)\n"
        "        h = layer.fc2(layer.activation_fn(layer.fc1(h)))\n"
        "        x = residual + h\n"
    )
    new_enc_loop = (
        "    def _enc_layer_fn(layer, hidden):\n"
        "        residual = hidden\n"
        "        h = layer.self_attn_layer_norm(hidden)\n"
        "        h, _ = _rotary_self_attention(layer.self_attn, h, rotary)\n"
        "        hidden = residual + h\n"
        "        residual = hidden\n"
        "        h = layer.final_layer_norm(hidden)\n"
        "        h = layer.fc2(layer.activation_fn(layer.fc1(h)))\n"
        "        return residual + h\n"
        '    use_ckpt = bool(getattr(encoder, "gradient_checkpointing", False) and encoder.training)\n'
        "    for layer in encoder.layers:\n"
        "        if use_ckpt:\n"
        "            x = torch.utils.checkpoint.checkpoint(_enc_layer_fn, layer, x, use_reentrant=False)\n"
        "        else:\n"
        "            x = _enc_layer_fn(layer, x)\n"
    )
    if old_enc_loop in code:
        code = code.replace(old_enc_loop, new_enc_loop, 1)

    dst_py.write_text(code, encoding="utf-8")


def merge_and_export_hviske_v6(
    *,
    base_model_ref: str,
    lora_dir: Path,
    export_dir: Path,
    export_dtype: torch.dtype = torch.bfloat16,
    verify_reload: bool = True,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Cleanly merge LoRA + full-rank projector weights into a standalone HF directory that loads
    directly with `AutoModel.from_pretrained(..., trust_remote_code=True)` and `HviskeASR.from_pretrained(...)`.
    """
    export_dir = Path(export_dir).expanduser().resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = Path(lora_dir).expanduser().resolve()

    print(f"[export] Loading base model ({base_model_ref}) on CPU in float32 for exact LoRA merge...", flush=True)
    # Merge in float32 on CPU for maximum numerical fidelity, then cast to export_dtype!
    model, tok, snap_dir, _ = load_hviske_v6(
        base_model_ref,
        dtype=torch.float32,
        device="cpu",
        lora_dir=str(lora_dir),
        merge_lora=True,
    )
    model.eval()
    model.encoder.embed_positions.weight.data.zero_()
    model.encoder.embed_positions.weight.requires_grad_(False)
    model.tie_weights()
    assert model.llm.lm_head.weight is model.llm.model.embed_tokens.weight, "Weight tying broken after merge!"

    if export_dtype != torch.float32:
        model = model.to(dtype=export_dtype)
        # Keep FrameRotary buffers in float32 for accurate sin/cos before per-call cast
        rebuild_frame_rotary(model)

    model.config.auto_map = {
        "AutoConfig": "configuration_whisper_qwen.WhisperQwenConfig",
        "AutoModel": "modeling_whisper_qwen.WhisperQwenForASR",
    }
    dtype_str = {torch.bfloat16: "bfloat16", torch.float16: "float16", torch.float32: "float32"}[export_dtype]
    model.config.dtype = dtype_str

    print(f"[export] Saving merged weights + config ({dtype_str}) -> {export_dir}", flush=True)
    model.save_pretrained(str(export_dir), safe_serialization=True)

    # Ensure auto_map persisted cleanly into config.json
    cfg_json_path = export_dir / "config.json"
    cfg_dict = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    cfg_dict["auto_map"] = {
        "AutoConfig": "configuration_whisper_qwen.WhisperQwenConfig",
        "AutoModel": "modeling_whisper_qwen.WhisperQwenForASR",
    }
    cfg_dict["architectures"] = ["WhisperQwenForASR"]
    cfg_dict["dtype"] = dtype_str
    cfg_json_path.write_text(json.dumps(cfg_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Copy custom .py files (with patched modeling_whisper_qwen.py) + tokenizer + license files
    copied_files: List[str] = []
    for fname in [
        "configuration_whisper_qwen.py",
        "processing_whisper_qwen.py",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        "NOTICE",
    ]:
        src = snap_dir / fname
        if src.exists():
            shutil.copy2(src, export_dir / fname)
            copied_files.append(fname)

    src_modeling = snap_dir / "modeling_whisper_qwen.py"
    if not src_modeling.exists():
        raise FileNotFoundError(f"Missing {src_modeling}")
    patch_modeling_file_for_export(src_modeling, export_dir / "modeling_whisper_qwen.py")
    copied_files.append("modeling_whisper_qwen.py (patched)")

    for subdir in ("LICENSES", "vllm"):
        sdir = snap_dir / subdir
        if sdir.exists() and sdir.is_dir():
            ddir = export_dir / subdir
            if ddir.exists():
                shutil.rmtree(ddir)
            shutil.copytree(sdir, ddir)
            copied_files.append(f"{subdir}/")

    release_cuda(model)

    verify_summary: Dict[str, Any] = {"verified": False}
    if verify_reload:
        print(f"[export] Verifying standalone AutoModel.from_pretrained({export_dir}, trust_remote_code=True)...", flush=True)
        reloaded = AutoModel.from_pretrained(str(export_dir), trust_remote_code=True, dtype=export_dtype)
        verify_frame_rotary(reloaded)
        tied = reloaded.llm.lm_head.weight is reloaded.llm.model.embed_tokens.weight
        assert tied, "Exported model failed lm_head <-> embed_tokens weight tying check!"
        tok_check = AutoTokenizer.from_pretrained(str(export_dir), trust_remote_code=True)
        verify_summary = {
            "verified": True,
            "class": type(reloaded).__name__,
            "rotary_cos_pos0": float(reloaded.rotary.cos_cached[0, 0, 0, 0].item()),
            "lm_head_tied": tied,
            "tokenizer_vocab_len": len(tok_check),
        }
        print(f"[export] Standalone reload verified: {verify_summary}", flush=True)
        release_cuda(reloaded)

    info = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": base_model_ref,
        "base_snapshot": str(snap_dir),
        "lora_dir": str(lora_dir),
        "export_dir": str(export_dir),
        "export_dtype": dtype_str,
        "copied_files": copied_files,
        "reload_verification": verify_summary,
        **(extra_metadata or {}),
    }
    (export_dir / "export_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return info


# ---------------------------------------------------------------------------
# CLI & Main Training Loop
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    p = argparse.ArgumentParser(
        description="BF16 LoRA + Full-Rank Projector fine-tuning pipeline for syvai/hviske-v6 on Danglish."
    )
    p.add_argument("--base-model", type=str, default="syvai/hviske-v6", help="HF repo ID or local Hviske-v6 dir")
    p.add_argument("--train-manifest", type=str, default=str(root / "data/merged/train_final.jsonl"))
    p.add_argument("--val-manifest", type=str, default=str(root / "data/merged/val_final.jsonl"))
    p.add_argument("--val-eval-manifest", type=str, default=str(root / "data/merged/val_eval_subset.jsonl"))
    p.add_argument("--output-dir", type=str, default=str(root / "models/checkpoints/hviske_v6_danglish_v1"))
    p.add_argument("--export-dir", type=str, default=str(root / "models/exports/hviske_v6_danglish_v1"))

    # Conditioning & deduplication
    p.add_argument("--cased", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--punctuated", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--style-drop-prob", type=float, default=0.0, help="Probability of dropping style control tokens (default: 0.0)")
    p.add_argument("--max-target-tokens", type=int, default=440)
    p.add_argument("--keep-upsample-copies", action="store_true", help="Keep upsample_copy>1 rows while still dropping dual-conditioned twins (default: False = 1 pass/clip_id)")

    # LoRA + Projector
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", type=str, default=DEFAULT_LORA_TARGETS)
    p.add_argument("--modules-to-save", type=str, default=DEFAULT_MODULES_TO_SAVE)
    p.add_argument("--resume-from-lora", type=str, default="")

    # Augmentation
    p.add_argument("--spec-augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mask-time-prob", type=float, default=0.05)
    p.add_argument("--mask-time-length", type=int, default=10)
    p.add_argument("--mask-feature-prob", type=float, default=0.04)
    p.add_argument("--mask-feature-length", type=int, default=10)
    p.add_argument("--gain-jitter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gain-jitter-min", type=float, default=0.7)
    p.add_argument("--gain-jitter-max", type=float, default=1.3)

    # Optimization
    p.add_argument("--batch-size", type=int, default=8, help="Per-step micro-batch size (default: 8)")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4 -> eff bs=32)")
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=0, help="Hard cap on optimizer steps (0 = use --epochs)")
    p.add_argument("--lr", type=float, default=5e-5, help="Peak learning rate (default: 5e-5)")
    p.add_argument("--projector-lr", type=float, default=None, help="Optional separate peak LR for full-rank projector params (default: same as --lr)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None, help="BF16 training (default: True on CUDA, False on CPU)")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, default=None, help="Device override (cuda or cpu; default auto)")

    # Evaluation & Checkpointing
    p.add_argument("--eval-steps", type=int, default=250)
    p.add_argument("--log-steps", type=int, default=20)
    p.add_argument("--val-loss-max-samples", type=int, default=500)
    p.add_argument("--eval-max-new-tokens", type=int, default=256)
    p.add_argument("--eval-num-beams", type=int, default=1, help="Beam size for mid-training eval (default: 1 greedy)")
    p.add_argument("--eval-at-step0", action="store_true", help="Also run baseline validation before step 1")
    p.add_argument("--save-every-eval", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    # Export controls
    p.add_argument("--export-only", action="store_true", help="Skip training; merge & export --lora-dir directly")
    p.add_argument("--lora-dir", type=str, default="", help="Adapter dir for --export-only")
    p.add_argument("--export-last", action="store_true", help="Export last_lora instead of best_lora after training")
    p.add_argument("--export-dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--no-export", action="store_true", help="Skip standalone merged export after training")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    seed_everything(args.seed)

    export_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.export_dtype]

    if args.export_only:
        lora_dir = Path(args.lora_dir or (Path(args.output_dir) / "best_lora")).expanduser().resolve()
        if not lora_dir.exists():
            raise FileNotFoundError(f"LoRA dir not found: {lora_dir}")
        info = merge_and_export_hviske_v6(
            base_model_ref=args.base_model,
            lora_dir=lora_dir,
            export_dir=Path(args.export_dir),
            export_dtype=export_dtype,
            verify_reload=True,
        )
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return info

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    use_bf16 = bool(device.startswith("cuda")) if args.bf16 is None else bool(args.bf16)
    base_dtype = torch.bfloat16 if use_bf16 else torch.float32

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    best_lora_dir = out_dir / "best_lora"
    last_lora_dir = out_dir / "last_lora"
    train_log_path = out_dir / "train_metrics.jsonl"
    eval_log_path = out_dir / "eval_history.jsonl"

    # 1. Load & deduplicate manifests
    train_raw = load_jsonl(Path(args.train_manifest).expanduser().resolve())
    train_rows, train_dedup_stats = deduplicate_manifest_by_clip_id(
        train_raw, keep_upsample_copies=args.keep_upsample_copies
    )
    print(f"[data] Train dedup stats: {json.dumps(train_dedup_stats, ensure_ascii=False)}", flush=True)

    val_rows: List[Dict[str, Any]] = []
    val_dedup_stats: Dict[str, Any] = {}
    if args.val_manifest and Path(args.val_manifest).expanduser().exists():
        val_raw = load_jsonl(Path(args.val_manifest).expanduser().resolve())
        val_rows, val_dedup_stats = deduplicate_manifest_by_clip_id(val_raw, keep_upsample_copies=False)
        if args.val_loss_max_samples > 0 and len(val_rows) > args.val_loss_max_samples:
            rng = random.Random(args.seed)
            idx = list(range(len(val_rows)))
            rng.shuffle(idx)
            val_rows = [val_rows[i] for i in sorted(idx[: args.val_loss_max_samples])]
        print(f"[data] Val-loss split: {len(val_rows)} clips (dedup={val_dedup_stats.get('kept_rows')})", flush=True)

    val_eval_rows: List[Dict[str, Any]] = []
    val_eval_waves: Dict[str, np.ndarray] = {}
    if args.val_eval_manifest and Path(args.val_eval_manifest).expanduser().exists():
        ve_raw = load_jsonl(Path(args.val_eval_manifest).expanduser().resolve())
        val_eval_rows, _ = deduplicate_manifest_by_clip_id(ve_raw, keep_upsample_copies=False)
        for r in val_eval_rows:
            ap = r["audio_path"]
            if ap not in val_eval_waves:
                val_eval_waves[ap] = load_audio_16k(ap, max_samples=MAX_CLIP_SAMPLES)
        print(f"[data] Val-eval subset: {len(val_eval_rows)} unique clips cached in RAM", flush=True)

    # 2. Load Hviske-v6 + apply LoRA + full-rank projector
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    print(f"[model] Loading {args.base_model} (device={device}, base_dtype={base_dtype})...", flush=True)
    base_model, tokenizer, snap_dir, classes = load_hviske_v6(
        args.base_model,
        dtype=base_dtype,
        device=device,
    )

    lora_targets = [t.strip() for t in args.lora_targets.split(",") if t.strip()]
    modules_to_save = [m.strip() for m in args.modules_to_save.split(",") if m.strip()]
    model, param_stats = apply_hviske_lora(
        base_model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=lora_targets,
        modules_to_save=modules_to_save,
        resume_from_lora=args.resume_from_lora or None,
    )
    model = model.to(device)
    rebuild_frame_rotary(model)

    if args.gradient_checkpointing:
        enable_gradient_checkpointing(model)

    n_mels = int(model.config.whisper.get("num_mel_bins", 128))
    mel_module = classes["LogMel"](n_mels).to(device)

    print(f"[model] Trainable summary: {json.dumps(param_stats, ensure_ascii=False)}", flush=True)

    # 3. Datasets, Samplers, DataLoaders
    train_ds = HviskeDanglishDataset(
        train_rows,
        is_train=True,
        gain_jitter=args.gain_jitter,
        gain_jitter_min=args.gain_jitter_min,
        gain_jitter_max=args.gain_jitter_max,
    )
    train_collator = HviskeDanglishCollator(
        tokenizer,
        model.config,
        bucket_frames_fn=classes["bucket_frames"],
        cased=args.cased,
        punctuated=args.punctuated,
        style_drop_prob=args.style_drop_prob,
        max_target_tokens=args.max_target_tokens,
        is_train=True,
    )
    train_sampler = LengthBucketBatchSampler(
        [float(r.get("duration_s") or 10.0) for r in train_rows],
        batch_size=args.batch_size,
        seed=args.seed,
        shuffle=True,
    )
    pin_mem = device.startswith("cuda")
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=train_collator,
        pin_memory=pin_mem,
        persistent_workers=args.num_workers > 0,
    )

    val_loader: Optional[DataLoader] = None
    if val_rows:
        val_ds = HviskeDanglishDataset(val_rows, is_train=False, gain_jitter=False)
        val_collator = HviskeDanglishCollator(
            tokenizer,
            model.config,
            bucket_frames_fn=classes["bucket_frames"],
            cased=args.cased,
            punctuated=args.punctuated,
            style_drop_prob=0.0,
            max_target_tokens=args.max_target_tokens,
            is_train=False,
        )
        val_sampler = LengthBucketBatchSampler(
            [float(r.get("duration_s") or 10.0) for r in val_rows],
            batch_size=args.eval_batch_size,
            seed=args.seed,
            shuffle=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_sampler=val_sampler,
            num_workers=min(args.num_workers, 2),
            collate_fn=val_collator,
            pin_memory=pin_mem,
        )

    # 4. Optimizer & Cosine Schedule
    lora_decay, lora_nodecay, proj_decay, proj_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
        if "lora_" in name:
            (lora_nodecay if is_no_decay else lora_decay).append(p)
        else:
            (proj_nodecay if is_no_decay else proj_decay).append(p)

    proj_lr = float(args.projector_lr) if args.projector_lr is not None else float(args.lr)
    param_groups = []
    if lora_decay:
        param_groups.append({"params": lora_decay, "lr": args.lr, "weight_decay": args.weight_decay})
    if lora_nodecay:
        param_groups.append({"params": lora_nodecay, "lr": args.lr, "weight_decay": 0.0})
    if proj_decay:
        param_groups.append({"params": proj_decay, "lr": proj_lr, "weight_decay": args.weight_decay})
    if proj_nodecay:
        param_groups.append({"params": proj_nodecay, "lr": proj_lr, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(args.grad_accum, 1)))
    total_steps = args.max_steps if args.max_steps > 0 else max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    warmup_steps = args.warmup_steps if args.warmup_steps > 0 else int(round(total_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    run_config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "device": device,
        "use_bf16": use_bf16,
        "base_snapshot": str(snap_dir),
        "train_dedup_stats": train_dedup_stats,
        "val_dedup_stats": val_dedup_stats,
        "param_stats": param_stats,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 5. Training Loop
    best_score = float("inf")
    best_metrics: Dict[str, Any] = {}
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    ac_dtype = torch.bfloat16 if use_bf16 else torch.float32

    def _run_eval_and_checkpoint(step_num: int) -> Dict[str, Any]:
        nonlocal best_score, best_metrics
        ev = evaluate_hviske_validation(
            model,
            tokenizer,
            mel_module,
            val_loader=val_loader,
            val_eval_rows=val_eval_rows,
            val_eval_waves=val_eval_waves,
            classes=classes,
            device=device,
            use_bf16=use_bf16,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=args.eval_max_new_tokens,
            eval_num_beams=args.eval_num_beams,
            cased=args.cased,
            punctuated=args.punctuated,
            step=step_num,
        )
        score = float(ev["composite_score"])
        improved = score < best_score
        ev["improved"] = improved
        with eval_log_path.open("a", encoding="utf-8") as fe:
            fe.write(json.dumps(ev, ensure_ascii=False) + "\n")
        if improved:
            best_score = score
            best_metrics = dict(ev)
            model.save_pretrained(str(best_lora_dir))
            (out_dir / "best_metrics.json").write_text(
                json.dumps(best_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        if args.save_every_eval:
            model.save_pretrained(str(out_dir / f"lora_step_{step_num}"))
        print(
            f"[eval step={step_num}] comp={score:.4f} (best={best_score:.4f}, improved={improved}) "
            f"val_loss={ev.get('val_loss')} dg_wer={ev.get('danglish_wer')} en2da_wer={ev.get('en_to_da_wer')} "
            f"da_wer={ev.get('pure_da_wer')} en_wer={ev.get('pure_en_wer')} "
            f"etpr={ev.get('danglish_etpr_exact')} dtpr={ev.get('danglish_dtpr_exact')} "
            f"loop={ev.get('loop_rate')} ({ev.get('eval_elapsed_s')}s)",
            flush=True,
        )
        return ev

    if args.eval_at_step0 and (val_loader is not None or val_eval_rows):
        _run_eval_and_checkpoint(0)

    print(
        f"[train] Starting Hviske-v6 Danglish LoRA training: total_steps={total_steps}, "
        f"warmup={warmup_steps}, bs={args.batch_size}x{args.grad_accum}={args.batch_size * args.grad_accum}, "
        f"lr={args.lr}, proj_lr={proj_lr}, bf16={use_bf16}, grad_ckpt={args.gradient_checkpointing}",
        flush=True,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    running_count = 0
    t_start = time.time()
    t_log = t_start
    epoch_idx = 0

    pbar = tqdm(total=total_steps, desc="train:hviske-v6", unit="step")
    while global_step < total_steps:
        train_sampler.set_epoch(epoch_idx)
        for batch in train_loader:
            wav = batch["waveforms"].to(device, non_blocking=True)
            mel_lens = batch["mel_lens"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            input_lens = batch["input_lens"].to(device, non_blocking=True)

            feats = mel_module(wav)
            if args.spec_augment:
                feats = apply_spec_augment(
                    feats,
                    mel_lens,
                    batch["is_silence"],
                    mask_time_prob=args.mask_time_prob,
                    mask_time_length=args.mask_time_length,
                    mask_feature_prob=args.mask_feature_prob,
                    mask_feature_length=args.mask_feature_length,
                )

            with torch.amp.autocast(device_type=dev_type, dtype=ac_dtype, enabled=use_bf16):
                out = model(feats, mel_lens, input_ids, input_lens)
                loss = out.loss / args.grad_accum

            if not torch.isfinite(loss):
                print(f"[warn] Non-finite loss at step={global_step}, micro={micro_step}; skipping batch.", flush=True)
                optimizer.zero_grad(set_to_none=True)
                micro_step = 0
                continue

            loss.backward()
            running_loss += float(loss.detach().float().item()) * args.grad_accum
            running_count += 1
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], args.max_grad_norm
                    )
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pbar.update(1)

                if global_step % args.log_steps == 0 or global_step == 1 or global_step == total_steps:
                    avg_loss = running_loss / max(running_count, 1)
                    lr_now = scheduler.get_last_lr()[0]
                    vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.startswith("cuda") else None
                    rec = {
                        "step": global_step,
                        "epoch": round(epoch_idx + (global_step % steps_per_epoch) / max(steps_per_epoch, 1), 3),
                        "train_loss": round(avg_loss, 5),
                        "lr": lr_now,
                        "grad_norm": round(grad_norm, 4),
                        "peak_vram_gb": vram_gb,
                        "elapsed_s": round(time.time() - t_start, 2),
                        "steps_per_s": round(args.log_steps / max(time.time() - t_log, 1e-6), 3) if global_step > 1 else None,
                    }
                    with train_log_path.open("a", encoding="utf-8") as ft:
                        ft.write(json.dumps(rec) + "\n")
                    pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr_now:.2e}", gnorm=f"{grad_norm:.2f}", vram=vram_gb)
                    running_loss = 0.0
                    running_count = 0
                    t_log = time.time()

                if (
                    args.eval_steps > 0
                    and global_step % args.eval_steps == 0
                    and global_step < total_steps
                    and (val_loader is not None or val_eval_rows)
                ):
                    _run_eval_and_checkpoint(global_step)

                if global_step >= total_steps:
                    break
        epoch_idx += 1
    pbar.close()

    # Final eval + save last_lora
    if val_loader is not None or val_eval_rows:
        _run_eval_and_checkpoint(global_step)

    model.save_pretrained(str(last_lora_dir))
    if not best_lora_dir.exists():
        model.save_pretrained(str(best_lora_dir))

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.startswith("cuda") else None
    total_elapsed_s = round(time.time() - t_start, 2)

    # Fully release GPU training memory BEFORE CPU merge & export!
    release_cuda(model, base_model, mel_module, optimizer, scheduler)

    export_info: Optional[Dict[str, Any]] = None
    if not args.no_export and args.export_dir:
        chosen_lora = last_lora_dir if args.export_last else best_lora_dir
        export_info = merge_and_export_hviske_v6(
            base_model_ref=args.base_model,
            lora_dir=chosen_lora,
            export_dir=Path(args.export_dir),
            export_dtype=export_dtype,
            verify_reload=True,
            extra_metadata={"best_metrics": best_metrics, "total_steps": global_step},
        )

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "total_steps": global_step,
        "elapsed_s": total_elapsed_s,
        "peak_vram_gb": peak_vram_gb,
        "best_lora_dir": str(best_lora_dir),
        "last_lora_dir": str(last_lora_dir),
        "best_metrics": best_metrics,
        "export_info": export_info,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] Training complete in {total_elapsed_s}s (peak_vram={peak_vram_gb} GB). Summary -> {out_dir / 'train_summary.json'}", flush=True)
    return summary


if __name__ == "__main__":
    main()
