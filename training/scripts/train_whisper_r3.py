#!/usr/bin/env python3
"""
Round-3 Whisper Danglish trainer.

Reuses the proven pieces of train_whisper_danglish.py (special-token handling, the exact
prompt/timestamp-aware token construction for single clips, LoRA setup, mid-training
evaluation, merge + WiSE-FT soup + GGML export) and adds what a 10x larger run needs:

  * Window packing. Whisper always encodes 30 s, so short clips waste most of each step.
    Every epoch, clips are packed into windows of up to ~29 s (neighbouring clips of one
    podcast episode keep their order and natural pauses; other sources are packed in random
    order), with multi-segment timestamp targets. A share of windows stays single-clip so
    short dictation utterances remain in distribution.
  * Per-source sampling weights (mixture control without copying files).
  * Prompt / language conditioning assigned per window (none / dictation prompt / context
    prompt; Danglish windows sometimes under <|en|>), mirroring the earlier rounds.
  * Resumable checkpoints (adapter + optimizer + scheduler + step) for long runs.
  * A GPU memory cap, so the unified-memory DGX keeps headroom for other work.
  * Acoustic robustness augmentation on a share of windows (room reverberation, coloured
    background noise, narrow-band telephony/Bluetooth audio, microphone spectral tilt): most of
    the training audio is studio-quality podcast sound, dictation is not.
  * Language-token robustness: every row can be decoded under the other language token with
    probability p_flip (verbatim text either way), so a wrong language guess never turns
    Danish speech into an English translation.

Train manifest rows: clip_id, audio_path, duration_s, text, lang (da|en), bucket, source,
group (packing group), order (position inside the group), optional start_s/end_s,
weight (expected copies per epoch), is_silence, english_terms.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import gc
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_whisper_danglish as T  # noqa: E402

SR = 16_000
PROMPT_DA = "Hej, dette er en diktering. Jeg skriver i hele sætninger, med kommaer hvor jeg holder pause."
PROMPT_EN = "Hello, this is a dictation. I write in full sentences, with commas where I pause."
DANGLISH_BUCKETS = {"podcast_danglish", "synth_danglish", "stitched_real_danglish"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class ClipStore:
    """All training clips with tokenised text."""

    def __init__(self, manifest: Path, tokenizer, specials, leading_space: bool = True):
        self.rows: List[Dict[str, Any]] = []
        dropped = Counter()
        for r in T.load_jsonl(manifest):
            path = r.get("audio_path")
            dur = float(r.get("duration_s") or 0.0)
            is_sil = bool(r.get("is_silence")) or str(r.get("bucket")) == "silence_grounding"
            if not path or not os.path.exists(path):
                dropped["missing_audio"] += 1
                continue
            if dur <= 0.2 or dur > 30.0:
                dropped["bad_duration"] += 1
                continue
            text = T._SPECIAL_TAG_RE.sub("", str(r.get("text") or "")).strip()
            if is_sil:
                toks: List[int] = []
                text = ""
            else:
                if not text:
                    dropped["empty_text"] += 1
                    continue
                toks = [t for t in tokenizer.encode((" " + text) if leading_space else text,
                                                    add_special_tokens=False) if t < specials.eot_id]
                if not toks or len(toks) + 5 > 440:
                    dropped["bad_tokens"] += 1
                    continue
            lang = str(r.get("lang") or r.get("whisper_lang") or r.get("language") or "da").lower()
            self.rows.append({
                "clip_id": str(r["clip_id"]), "audio_path": str(path), "duration_s": dur, "text": text,
                "text_toks": toks, "lang": lang if lang in ("da", "en") else "da",
                "bucket": str(r.get("bucket") or "unknown"), "source": str(r.get("source") or "unknown"),
                "group": str(r.get("group") or r.get("clip_id")), "order": float(r.get("order") or 0.0),
                "start_s": r.get("start_s"), "end_s": r.get("end_s"),
                "weight": float(r.get("weight") if r.get("weight") is not None else 1.0),
                "is_silence": is_sil, "keep_order": bool(r.get("keep_order", False)),
                "p_flip": float(r["p_flip"]) if r.get("p_flip") is not None else None,
                "fixed_prompt": str(r.get("prompt_text") or ""),
            })
        self.dropped = dict(dropped)
        hrs = sum(x["duration_s"] for x in self.rows) / 3600.0
        print(f"[Data] {manifest.name}: clips={len(self.rows)} ({hrs:.1f}h) dropped={self.dropped}", flush=True)


def build_epoch_windows(store: ClipStore, epoch: int, seed: int, *, max_window_s: float, p_single: float,
                        max_tokens: int, context_prompts: Dict[str, List[str]], p_en_for_danglish: float,
                        p_dictation_prompt: float, p_context_prompt: float) -> List[Dict[str, Any]]:
    rng = random.Random(f"{seed}:{epoch}")
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(store.rows):
        w = r["weight"]
        n = int(w) + (1 if rng.random() < (w - int(w)) else 0)
        for _ in range(n):
            groups[r["group"]].append(i)
    windows: List[Dict[str, Any]] = []
    for g in sorted(groups):
        idxs = groups[g]
        rows = store.rows
        if rows[idxs[0]]["keep_order"]:
            idxs.sort(key=lambda i: rows[i]["order"])
        else:
            rng.shuffle(idxs)
        k = 0
        while k < len(idxs):
            first = rows[idxs[k]]
            segs, gaps = [idxs[k]], []
            total, ntok = first["duration_s"], len(first["text_toks"])
            k += 1
            single = first["is_silence"] or rng.random() < p_single
            target = rng.uniform(12.0, max_window_s)
            while not single and k < len(idxs):
                nxt, prev = rows[idxs[k]], rows[segs[-1]]
                if nxt["is_silence"] or nxt["lang"] != first["lang"]:
                    break
                if first["keep_order"]:
                    if prev["end_s"] is None or nxt["start_s"] is None:
                        break
                    gap = float(nxt["start_s"]) - float(prev["end_s"])
                    if gap < -0.05 or gap > 2.5:      # not contiguous speech: start a new window
                        break
                    gap = min(max(gap, 0.05), 1.0)
                else:
                    gap = rng.uniform(0.2, 0.8)
                if total + gap + nxt["duration_s"] > target or ntok + len(nxt["text_toks"]) + 2 > max_tokens:
                    break
                segs.append(idxs[k]); gaps.append(gap)
                total += gap + nxt["duration_s"]; ntok += len(nxt["text_toks"]) + 2
                k += 1
            lang = first["lang"]
            p_flip = first["p_flip"]
            if p_flip is None:
                p_flip = p_en_for_danglish if (first["bucket"] in DANGLISH_BUCKETS and lang == "da") else 0.0
            if rng.random() < p_flip:             # same verbatim text under the other language token
                lang = "en" if lang == "da" else "da"
            u = rng.random()
            if first["fixed_prompt"] and len(segs) == 1:
                pmode, ptext = "fixed", first["fixed_prompt"]
            elif u < p_dictation_prompt:
                pmode, ptext = "codictate_prompt", (PROMPT_EN if lang == "en" else PROMPT_DA)
            elif u < p_dictation_prompt + p_context_prompt and context_prompts.get(lang):
                pmode, ptext = "context_prompt", rng.choice(context_prompts[lang])
            else:
                pmode, ptext = "none", ""
            windows.append({"segs": segs, "gaps": gaps, "lang": lang, "prompt_mode": pmode,
                            "prompt_text": ptext, "duration_s": total, "epoch": epoch,
                            "wid": f"e{epoch}:{g}:{segs[0]}:{len(windows)}"})
    return windows


def _rms(x: np.ndarray) -> float:
    act = x[np.abs(x) > 1e-4]
    return float(np.sqrt(np.mean(np.square(act if act.size > 1600 else x)) + 1e-12))


def aug_noise(x: np.ndarray, g: np.random.Generator, snr_db: float, alpha: float) -> np.ndarray:
    """Additive coloured noise (power ~ 1/f^alpha: 0 white, 1 pink, 2 brown) at the given SNR."""
    n = len(x)
    spec = np.fft.rfft(g.standard_normal(n).astype(np.float32))
    if alpha > 0:
        f = np.fft.rfftfreq(n, 1.0 / SR)
        f[0] = f[1]
        spec = spec * np.power(np.maximum(f, 20.0), -alpha / 2.0)
    noise = np.fft.irfft(spec, n).astype(np.float32)
    noise *= _rms(x) / (10.0 ** (snr_db / 20.0)) / (float(np.sqrt(np.mean(np.square(noise)))) + 1e-12)
    return x + noise


def aug_reverb(x: np.ndarray, g: np.random.Generator, rt60: float, wet: float) -> np.ndarray:
    """Synthetic room: exponentially decaying noise tail behind the untouched direct sound."""
    from scipy.signal import fftconvolve
    L = max(int(rt60 * SR), 160)
    h = g.standard_normal(L).astype(np.float32) * np.exp(-6.908 * np.arange(L, dtype=np.float32) / (rt60 * SR))
    h[: int(0.002 * SR)] = 0.0
    tail = fftconvolve(x, h, mode="full")[: len(x)].astype(np.float32)
    tail *= wet * _rms(x) / (float(np.sqrt(np.mean(np.square(tail)))) + 1e-12)
    y = x + tail
    return y * (_rms(x) / _rms(y))


def aug_narrowband(x: np.ndarray) -> np.ndarray:
    """8 kHz round trip: what narrow-band telephony / Bluetooth hands-free audio sounds like."""
    from scipy.signal import resample_poly
    y = resample_poly(resample_poly(x, 1, 2), 2, 1).astype(np.float32)
    return y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def aug_tilt(x: np.ndarray, db_per_octave: float) -> np.ndarray:
    """Microphone colouration: spectral tilt around 1 kHz, limited to +-12 dB."""
    n = len(x)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    gain_db = np.clip(db_per_octave * np.log2(np.maximum(f, 50.0) / 1000.0), -12.0, 12.0)
    y = np.fft.irfft(np.fft.rfft(x) * np.power(10.0, gain_db / 20.0), n).astype(np.float32)
    return y * (_rms(x) / _rms(y))


def augment_window(x: np.ndarray, rng: random.Random) -> tuple[np.ndarray, List[str]]:
    g = np.random.default_rng(rng.getrandbits(48))
    applied: List[str] = []
    if rng.random() < 0.35:
        x = aug_reverb(x, g, rt60=rng.uniform(0.15, 0.7), wet=rng.uniform(0.15, 0.6)); applied.append("reverb")
    if rng.random() < 0.30:
        x = aug_tilt(x, rng.uniform(-3.0, 3.0)); applied.append("tilt")
    if rng.random() < 0.20:
        x = aug_narrowband(x); applied.append("narrowband")
    if rng.random() < 0.70 or not applied:
        x = aug_noise(x, g, snr_db=rng.uniform(8.0, 30.0), alpha=rng.choice([0.0, 1.0, 1.0, 2.0])); applied.append("noise")
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.99:
        x = x * (0.99 / peak)
    return x.astype(np.float32, copy=False), applied


class WindowDataset(Dataset):
    def __init__(self, store: ClipStore, windows: List[Dict[str, Any]]):
        self.store, self.windows = store, windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        w = self.windows[i]
        return {**w, "clips": [self.store.rows[j] for j in w["segs"]]}


class EpochBatchSampler(Sampler):
    """Batches epoch by epoch (shuffled inside each epoch); can skip already-trained batches."""

    def __init__(self, epoch_slices: List[range], batch_size: int, seed: int, skip_batches: int = 0):
        self.batches: List[List[int]] = []
        for e, sl in enumerate(epoch_slices):
            idx = list(sl)
            random.Random(f"{seed}:order:{e}").shuffle(idx)
            self.batches += [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
        self.total = len(self.batches)
        self.skip = skip_batches

    def __len__(self) -> int:
        return self.total - self.skip

    def __iter__(self):
        return iter(self.batches[self.skip:])


class PackedCollator(T.WhisperDanglishCollator):
    """Single-clip windows use the original exact token construction; packed windows get the
    Whisper multi-segment format (<|t0|> text <|t1|><|t2|> text <|t3|> ... or plain text)."""

    def _window_audio(self, item: Dict[str, Any]) -> tuple[np.ndarray, List[tuple[float, float]]]:
        clips, gaps = item["clips"], item["gaps"]
        same_source = len({c["group"] for c in clips}) == 1 and clips[0]["keep_order"]
        shared = self._rng.uniform(self.gain_jitter_min, self.gain_jitter_max)
        parts, spans, t = [], [], 0.0
        for n, c in enumerate(clips):
            wav = T.load_audio_16k(c["audio_path"])
            if self.apply_gain_jitter and len(wav) and not c["is_silence"]:
                scale = shared if same_source else self._rng.uniform(self.gain_jitter_min, self.gain_jitter_max)
                peak = float(np.max(np.abs(wav)))
                if peak > 0.0 and peak * scale > 0.99:
                    scale = 0.99 / peak
                wav = (wav * scale).astype(np.float32, copy=False)
            if n > 0:
                g = int(gaps[n - 1] * SR)
                parts.append(np.zeros(g, dtype=np.float32)); t += g / SR
            d = len(wav) / SR
            spans.append((t, t + d)); parts.append(wav); t += d
        return (np.concatenate(parts) if len(parts) > 1 else parts[0]), spans

    def _packed_tokens(self, item: Dict[str, Any], spans: List[tuple[float, float]]) -> tuple[List[int], List[int]]:
        sp = self.specials
        use_ts = (self.timestamp_mode == "timestamps") or (
            self.timestamp_mode == "mixed" and (
                self._rng.random() < self.ts_prob if self.is_train
                else T.stable_hash_unit(f"tsmode:{self.seed}:{item['wid']}") < self.ts_prob))
        lang_id = sp.lang_id(item["lang"], self.tokenizer)
        if use_ts:
            base_prefix = [sp.sot_id, lang_id, sp.transcribe_id]
            target: List[int] = []
            for c, (a, b) in zip(item["clips"], spans):
                t0 = sp.ts_0_id if a < 0.01 else sp.timestamp_id(min(a, 30.0))
                target += [t0, *c["text_toks"], sp.timestamp_id(min(b, 30.0))]
            target.append(sp.eot_id)
        else:
            base_prefix = [sp.sot_id, lang_id, sp.transcribe_id, sp.notimestamps_id]
            target = [t for c in item["clips"] for t in c["text_toks"]] + [sp.eot_id]
        prompt_toks = self._encode_prompt({"prompt_text": item["prompt_text"], "sample_id": item["wid"]})
        budget = self.max_target_positions - (len(base_prefix) + len(target) - 1)
        if prompt_toks and budget >= 2:
            prefix = [sp.startofprev_id, *prompt_toks[-(budget - 1):], *base_prefix]
        else:
            prefix = base_prefix
        full = prefix + target
        assert len(full) - 1 <= self.max_target_positions, len(full)
        return full[:-1], [-100] * (len(prefix) - 1) + target

    _worker_seeded = False
    p_augment = 0.0

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        if not self._worker_seeded:      # every DataLoader worker gets its own augmentation stream
            info = torch.utils.data.get_worker_info()
            if info is not None:
                self._rng = random.Random(f"{self.seed}:worker:{info.id}")
            self._worker_seeded = True
        waves, dec_in_list, labels_list = [], [], []
        for item in batch:
            if len(item["clips"]) == 1:
                c = item["clips"][0]
                wav, _ = self._window_audio(item)
                dur = min(max(len(wav) / SR, 0.02), 30.0)
                single = {"whisper_lang": item["lang"], "is_silence": c["is_silence"], "text_toks": c["text_toks"],
                          "prompt_text": item["prompt_text"], "sample_id": item["wid"]}
                di, lb, _ = self.build_token_pair(single, dur)
            else:
                wav, spans = self._window_audio(item)
                di, lb = self._packed_tokens(item, spans)
            wav = wav[: 30 * SR]
            if self.is_train and self.p_augment > 0 and not item["clips"][0]["is_silence"] \
                    and self._rng.random() < self.p_augment:
                wav, _ = augment_window(wav, self._rng)
            waves.append(wav); dec_in_list.append(di); labels_list.append(lb)
        fe = self.feature_extractor(waves, sampling_rate=SR, return_tensors="pt", padding="max_length", truncation=True)
        n = max(len(x) for x in dec_in_list)
        dec = torch.full((len(batch), n), self.specials.eot_id, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        for i, (di, lb) in enumerate(zip(dec_in_list, labels_list)):
            dec[i, : len(di)] = torch.tensor(di); mask[i, : len(di)] = 1; lab[i, : len(lb)] = torch.tensor(lb)
        return {"input_features": fe.input_features, "decoder_input_ids": dec,
                "decoder_attention_mask": mask, "labels": lab}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", required=True)
    p.add_argument("--train-manifest", required=True)
    p.add_argument("--val-manifest", default="")
    p.add_argument("--val-eval-manifest", default="")
    p.add_argument("--context-prompts", default="", help="JSON {lang: [prompt, ...]} for context-prompt windows")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--timestamp-mode", default="mixed", choices=["notimestamps", "mixed", "timestamps"])
    p.add_argument("--ts-prob", type=float, default=0.55)
    p.add_argument("--max-prompt-tokens", type=int, default=128)
    p.add_argument("--max-window-s", type=float, default=29.0)
    p.add_argument("--p-single", type=float, default=0.25, help="share of windows kept as one clip")
    p.add_argument("--max-window-tokens", type=int, default=400)
    p.add_argument("--p-en-for-danglish", type=float, default=0.25)
    p.add_argument("--p-dictation-prompt", type=float, default=0.30)
    p.add_argument("--p-context-prompt", type=float, default=0.10)
    p.add_argument("--lora-r", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=256)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,out_proj,fc1,fc2")
    p.add_argument("--spec-augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mask-time-prob", type=float, default=0.05)
    p.add_argument("--mask-feature-prob", type=float, default=0.04)
    p.add_argument("--p-augment", type=float, default=0.3,
                   help="share of non-silence windows that get reverb / noise / narrow-band / tilt")
    p.add_argument("--gain-jitter-min", type=float, default=0.6)
    p.add_argument("--gain-jitter-max", type=float, default=1.4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (smoke tests)")
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--compile-encoder", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--save-steps", type=int, default=250)
    p.add_argument("--log-steps", type=int, default=20)
    p.add_argument("--val-loss-max-samples", type=int, default=500)
    p.add_argument("--eval-max-new-tokens", type=int, default=256)
    p.add_argument("--bidir-val-eval", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="continue from <output-dir>/last_lora + trainer_state.pt")
    p.add_argument("--init-lora", default="", help="initialise adapter weights from this directory")
    p.add_argument("--mem-fraction", type=float, default=0.55, help="cap on this process's share of GPU memory")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    T.seed_everything(args.seed)
    if args.device == "cuda":
        assert torch.cuda.is_available(), "GPU is not visible to torch; refusing to train on CPU."
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    use_bf16 = bool(args.bf16 and device.type == "cuda")

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir, last_dir, state_path = out_dir / "best_lora", out_dir / "last_lora", out_dir / "trainer_state.pt"
    log_path, hist_path = out_dir / "train_log.jsonl", out_dir / "metrics_history.jsonl"

    base_dir = T.resolve_model_ref(args.base_model)
    processor = WhisperProcessor.from_pretrained(str(base_dir))
    specials = T.WhisperSpecialTokens.from_tokenizer(processor.tokenizer)

    resume_state: Dict[str, Any] = {}
    init_lora = args.init_lora or None
    if args.resume:
        assert last_dir.exists() and state_path.exists(), f"nothing to resume in {out_dir}"
        resume_state = torch.load(state_path, map_location="cpu", weights_only=False)
        init_lora = str(last_dir)
        print(f"[Resume] from step {resume_state['global_step']}", flush=True)

    base_model = WhisperForConditionalGeneration.from_pretrained(
        str(base_dir), dtype=torch.bfloat16 if use_bf16 else torch.float32)
    model = T.apply_whisper_lora(
        base_model, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=[m.strip() for m in args.lora_targets.split(",") if m.strip()],
        spec_augment=args.spec_augment, mask_time_prob=args.mask_time_prob,
        mask_feature_prob=args.mask_feature_prob, gradient_checkpointing=args.gradient_checkpointing,
        resume_from_lora=init_lora)
    model.to(device)
    if args.compile_encoder and device.type == "cuda":
        model.base_model.model.model.encoder.compile()
    model.print_trainable_parameters()
    max_pos = int(getattr(model.config, "max_target_positions", 448))

    store = ClipStore(Path(args.train_manifest).expanduser(), processor.tokenizer, specials)
    ctx_prompts = json.loads(Path(args.context_prompts).read_text()) if args.context_prompts else {}
    windows: List[Dict[str, Any]] = []
    slices: List[range] = []
    for e in range(args.epochs):
        w = build_epoch_windows(
            store, e, args.seed, max_window_s=args.max_window_s, p_single=args.p_single,
            max_tokens=args.max_window_tokens, context_prompts=ctx_prompts,
            p_en_for_danglish=args.p_en_for_danglish, p_dictation_prompt=args.p_dictation_prompt,
            p_context_prompt=args.p_context_prompt)
        slices.append(range(len(windows), len(windows) + len(w)))
        windows += w
        hrs = sum(x["duration_s"] for x in w) / 3600.0
        print(f"[Data] epoch {e}: windows={len(w)} audio={hrs:.1f}h mean={hrs*3600/max(len(w),1):.1f}s "
              f"single={sum(len(x['segs']) == 1 for x in w)} "
              f"prompts={dict(Counter(x['prompt_mode'] for x in w))} langs={dict(Counter(x['lang'] for x in w))}",
              flush=True)

    done_micro = int(resume_state.get("micro_step", 0))
    sampler = EpochBatchSampler(slices, args.batch_size, args.seed, skip_batches=done_micro)
    collator = PackedCollator(
        processor, specials, timestamp_mode=args.timestamp_mode, ts_prob=args.ts_prob,
        max_target_positions=max_pos, max_prompt_tokens=args.max_prompt_tokens, is_train=True,
        gain_jitter_min=args.gain_jitter_min, gain_jitter_max=args.gain_jitter_max,
        apply_gain_jitter=True, seed=args.seed + done_micro)
    collator.p_augment = float(args.p_augment)
    mp_kw: Dict[str, Any] = {}
    if args.num_workers > 0:
        mp_kw = {"multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 4}
    loader = DataLoader(WindowDataset(store, windows), batch_sampler=sampler, num_workers=args.num_workers,
                        collate_fn=collator, pin_memory=(device.type == "cuda"), **mp_kw)

    val_loader = None
    if args.val_manifest:
        val_ds = T.WhisperDanglishDataset(Path(args.val_manifest).expanduser(), processor.tokenizer, specials,
                                          max_target_positions=max_pos, max_samples=args.val_loss_max_samples,
                                          seed=args.seed)
        val_col = T.WhisperDanglishCollator(processor, specials, timestamp_mode=args.timestamp_mode,
                                            ts_prob=args.ts_prob, max_target_positions=max_pos,
                                            max_prompt_tokens=args.max_prompt_tokens, is_train=False,
                                            apply_gain_jitter=False, seed=args.seed + 1)
        val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=2,
                                collate_fn=val_col, pin_memory=(device.type == "cuda"),
                                multiprocessing_context="spawn", persistent_workers=True)
    val_eval_items = T.load_jsonl(Path(args.val_eval_manifest).expanduser()) if args.val_eval_manifest else None
    val_audio_cache: Dict[str, np.ndarray] = {}

    total_micro = sampler.total
    total_steps = math.ceil(total_micro / args.grad_accum)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = int(round(total_steps * args.warmup_ratio))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98),
                                  eps=1e-8, fused=(device.type == "cuda"))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)
    global_step = int(resume_state.get("global_step", 0))
    best_score = float(resume_state.get("best_score", float("inf")))
    if resume_state:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])

    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg.update(created_utc=datetime.now(timezone.utc).isoformat(), base_model=str(base_dir),
               train_clips=len(store.rows), windows_total=len(windows), total_opt_steps=total_steps,
               warmup_steps=warmup, effective_batch_size=args.batch_size * args.grad_accum)
    (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"[Train] steps={total_steps} (micro={total_micro}) warmup={warmup} bs={args.batch_size}x{args.grad_accum} "
          f"lr={args.lr} start_step={global_step}", flush=True)

    def save_state(micro: int) -> None:
        model.save_pretrained(str(last_dir))
        tmp = state_path.with_suffix(".tmp")
        torch.save({"global_step": global_step, "micro_step": micro, "best_score": best_score,
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, tmp)
        os.replace(tmp, state_path)

    def run_eval(step: int, epoch_f: float) -> Dict[str, Any]:
        nonlocal best_score
        if val_loader is None and not val_eval_items:
            return {}
        t_ev = time.time()
        ev = T.evaluate_validation(
            model, processor, specials, val_loader=val_loader, val_eval_items=val_eval_items,
            val_audio_cache=val_audio_cache, device=device, use_bf16=use_bf16,
            return_timestamps=(args.timestamp_mode != "notimestamps"), eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=args.eval_max_new_tokens, bidir_danglish_eval=args.bidir_val_eval,
            pred_out_path=out_dir / f"val_preds_step_{step:06d}.jsonl")
        ev.update(step=step, epoch=round(epoch_f, 4), eval_seconds=round(time.time() - t_ev, 2))
        score = float(ev["composite_score"])
        ev["is_best"] = score < best_score
        if ev["is_best"]:
            best_score = score
            model.save_pretrained(str(best_dir))
            (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2) + "\n")
        with hist_path.open("a") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        print(f"[Eval step={step}/{total_steps}] score={score:.4f} {'*BEST*' if ev['is_best'] else ''} | "
              f"val_loss={ev.get('val_loss')} | da_wer={ev.get('pure_da_wer')} | en_wer={ev.get('pure_en_wer')} | "
              f"dg_wer(da/en)={ev.get('danglish_da_wer')}/{ev.get('danglish_en_wer')} | "
              f"etpr(da/en)={ev.get('danglish_da_etpr_exact')}/{ev.get('danglish_en_etpr_exact')} | "
              f"echo={ev.get('prompt_echo_rate')} | loop={ev.get('loop_rate')} ({ev['eval_seconds']}s)", flush=True)
        model.train()
        return ev

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_start = t_last = time.time()
    micro, accum = done_micro, 0.0
    windows_per_epoch = max(len(slices[0]), 1)
    for batch in loader:
        feats = batch["input_features"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(input_features=feats,
                        decoder_input_ids=batch["decoder_input_ids"].to(device, non_blocking=True),
                        decoder_attention_mask=batch["decoder_attention_mask"].to(device, non_blocking=True),
                        labels=batch["labels"].to(device, non_blocking=True))
            loss = out.loss / float(args.grad_accum)
        loss.backward()
        accum += float(loss.item())
        micro += 1
        if micro % args.grad_accum and micro != total_micro:
            continue
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        global_step += 1
        step_loss, accum = accum, 0.0
        epoch_f = micro * args.batch_size / windows_per_epoch
        if global_step == 1 or global_step % args.log_steps == 0 or global_step == total_steps:
            now = time.time()
            rec = {"step": global_step, "epoch": round(epoch_f, 4), "train_loss": round(step_loss, 6),
                   "grad_norm": round(gnorm, 4), "lr": float(scheduler.get_last_lr()[0]),
                   "elapsed_s": round(now - t_start, 2),
                   "sec_per_step": round((now - t_last) / max(1, min(args.log_steps, global_step)), 3)}
            if device.type == "cuda":
                rec.update(vram_alloc_gb=round(torch.cuda.memory_allocated() / 1e9, 2),
                           vram_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                           vram_reserved_gb=round(torch.cuda.memory_reserved() / 1e9, 2))
            t_last = now
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[Step {global_step:5d}/{total_steps}] ep={epoch_f:.2f} loss={step_loss:.4f} gnorm={gnorm:.3f} "
                  f"lr={rec['lr']:.2e} {rec['sec_per_step']}s/step reserved={rec.get('vram_reserved_gb')}GB", flush=True)
        if args.save_steps and global_step % args.save_steps == 0:
            save_state(micro)
        if args.eval_steps and global_step % args.eval_steps == 0 and global_step < total_steps:
            run_eval(global_step, epoch_f)
            save_state(micro)
        if global_step >= total_steps:
            break

    save_state(micro)
    final_eval = run_eval(global_step, args.epochs)
    if not best_dir.exists():
        model.save_pretrained(str(best_dir))
    summary = {"finished_utc": datetime.now(timezone.utc).isoformat(), "total_opt_steps": global_step,
               "wall_seconds": round(time.time() - t_start, 2),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0,
               "best_score": best_score, "best_lora_dir": str(best_dir), "last_lora_dir": str(last_dir),
               "final_eval": final_eval}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "TRAIN_DONE").write_text(summary["finished_utc"] + "\n")
    print(f"[Done] {global_step} steps in {summary['wall_seconds']}s -> {out_dir}", flush=True)
    del optimizer, scheduler, model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
