#!/usr/bin/env python3
"""
Tier 2 Whisper-Mode Encoder-Heavy LoRA Fine-Tuning, F0-Mask, Paired Feature Distillation,
Multi-Benchmark Whispered Evaluation & Automated WiSE-FT Safety-Gate Pipeline.

Ready to launch on NVIDIA GB10 AFTER core Danglish training completes (<= 28 GB peak VRAM).
100% CPU-testable with `CUDA_VISIBLE_DEVICES=""`.

Key Tier 2 Whisper-Mode Innovations:
  1. Loads ANY merged Danglish base checkpoint (`--base-model`, e.g. `turbo_danglish_v2` or
     `lv3_danglish_v2`) and keeps `embed_tokens` & `proj_out` strictly frozen (bit-identical
     verification at export!).
  2. Encoder-Heavy LoRA:
     - Encoder self-attention projections (`q_proj, k_proj, v_proj, out_proj`) at `r=32, alpha=64,
       dropout=0.05`.
     - Decoder FROZEN by default (`--decoder-lora-r 0`), with optional low-rank decoder adaptation
       (`--decoder-lora-r 8`, `--decoder-lora-alpha 16`).
  3. 85% Normal (`train_final.jsonl`) + 15% Pseudo-Whisper (`train_pseudo_whisper.jsonl`) exact
     per-epoch mixture (`--whisper-ratio 0.15`).
  4. Whisper-Aware Acoustic Augmentations:
     - `F0-Mask` (`mel bins 0..12`, `0–300 Hz`) applied to 30% of normal utterances (`--f0-mask-prob 0.30`),
       forcing the encoder to decode vowels/prosody without glottal fundamental energy.
     - Frequency-Weighted SpecAugment (`--freq-weighted-specaug`): concentrates 75% of frequency masks
       below 1 kHz (`mel bins 0..41`) and uses narrow protective masks above 1 kHz (`>= 1 kHz`) to
       preserve critical whispered F2/F3/fricative formant ridges.
     - `±4 dB` post-AGC waveform gain jitter (`--gain-jitter-db 4.0`).
  5. Optional Paired Encoder Feature-Distillation MSE Loss (`--distill-lambda 0.2`):
     - Aligns pseudo-whisper encoder hidden states to the frozen base encoder's hidden states on the
       paired original normal-speech clip (`orig_audio_path`), masked strictly to valid non-padded
       encoder frames (`ceil(duration_s * 50)`), using `model.disable_adapter()` (ZERO extra VRAM!).
  6. Comprehensive Evaluation + Automated WiSE-FT Safety Gate (`--wise-sweep 0.65,0.75,0.85,1.0`):
     - Evaluates Pure Danish, Pure English, Bidirectional Danglish (`<|da|>` + `<|en|>`, ETPR/DTPR,
       prompt-echo, repetition loops), Held-Out Pseudo-Whisper (`eval_pseudo_whisper.jsonl`), and
       Real Human Whispered English (`eval_real_whisper_en.jsonl`).
     - Sweeps WiSE-FT interpolation alphas in-place via LoRA scaling (`W_base + alpha * DeltaW`) and
       selects the alpha achieving the largest whisper-WER reduction that strictly guarantees
       `DeltaWER_normal <= +0.2%` (`--max-normal-wer-regress 0.002`) across Danish, English, and
       Danglish, then exports clean FP16 safetensors (+ optional GGML).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    get_cosine_schedule_with_warmup,
)
from transformers.modeling_outputs import BaseModelOutput

SAMPLE_RATE = 16_000
MAX_CLIP_SAMPLES = 30 * SAMPLE_RATE
WHISPER_ENCODER_FRAMES_PER_SEC = 50.0  # 100 Hz mel -> stride-2 conv2 -> 50 Hz (1500 frames / 30s)
WHISPER_MEL_FRAMES_PER_SEC = 100.0
WHISPER_IGNORE_PATTERNS = ["*.msgpack", "*.bin", "*.h5", "*fp32*", "*.ot"]

BASE_METADATA_FILES = [
    "config.json",
    "generation_config.json",
    "vocab.json",
    "added_tokens.json",
    "merges.txt",
    "normalizer.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
]

DICTATION_PROMPT: Dict[str, str] = {
    "en": "Hello, this is a dictation. I write in full sentences, with commas where I pause.",
    "da": "Hej, dette er en diktering. Jeg skriver i hele sætninger, med kommaer hvor jeg holder pause.",
}

_PROMPT_ECHO_PHRASES: Tuple[str, ...] = (
    "dette er en diktering",
    "skriver i hele sætninger",
    "med kommaer hvor jeg holder pause",
    "hvor jeg holder pause",
    "this is a dictation",
    "write in full sentences",
    "with commas where i pause",
    "commas where i pause",
)

_PUNCT_SPACE_RE = re.compile(r"[-–—/]+")
_NON_WORD_RE = re.compile(r"[^\w\s']", re.UNICODE)
_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+\|>")

_DANISH_CORE_WORDS: Set[str] = {
    "jeg", "du", "han", "hun", "den", "det", "vi", "mig", "dig", "hende", "jer", "dem",
    "mit", "din", "dit", "dine", "sit", "sine", "vores", "jeres", "deres",
    "denne", "dette", "disse", "der", "hvor", "hvad", "hvem", "hvilken", "hvilket", "hvilke",
    "hvorfor", "hvordan", "hvornår", "når", "hvis", "fordi", "og", "eller", "så", "som",
    "til", "fra", "på", "med", "ved", "efter", "før", "mellem", "gennem", "hos", "uden",
    "ind", "ned", "hjem", "ikke", "også", "bare", "lige", "kun", "altid", "aldrig", "ofte",
    "meget", "mere", "mest", "lidt", "mange", "flere", "alle", "noget", "nogen", "nogle",
    "ingen", "intet", "hele", "helt", "selv", "samme", "andre", "anden", "andet", "ny", "nyt",
    "nye", "sidste", "første", "næste", "godt", "gode", "stor", "stort", "store", "lille",
    "små", "være", "været", "bliver", "blev", "blive", "blevet", "har", "havde", "haft",
    "kunne", "skal", "skulle", "vil", "ville", "må", "måtte", "bør", "burde", "gør", "gjorde",
    "gøre", "gjort", "får", "fik", "få", "fået", "går", "gik", "gå", "gået", "kommer", "kom",
    "komme", "kommet", "ser", "se", "siger", "sagde", "sige", "sagt", "vidste", "vide", "tager",
    "tog", "tage", "taget", "giver", "gav", "give", "givet", "finder", "fandt", "finde",
    "fundet", "laver", "lavede", "lave", "lavet", "bruger", "brugte", "bruge", "tænker",
    "tænkte", "tænke", "mener", "mente", "mene", "forstår", "forstod", "forstå", "hedder",
    "hed", "hedde", "hej", "øh", "altså", "sådan", "egentlig", "faktisk", "stadig", "måske",
    "jo", "vel", "herfra", "derfor", "ellers", "selvom", "inden", "mens", "indtil",
    "dag", "morgen", "aften", "frokost", "uge", "ugen", "klokken", "møde", "mødet", "arbejde",
    "problemer", "løsning", "holdet", "kigge", "kigger", "tjekke", "tjekker", "sende", "sender",
    "snakke", "snakker", "virker", "fungerer", "mangler", "hurtigt", "rigtig", "rigtigt",
    "sikker", "sikre", "plads", "detaljer", "opgave", "opgaven", "levering", "leveringen",
    "kunder", "kunden", "fredag", "mandag", "tirsdag", "onsdag", "torsdag", "lørdag", "søndag",
    "tak", "gerne", "heller", "engang", "igen", "straks", "hurtigst", "muligt",
    "nemlig", "desuden", "samtidig", "senere", "tidligere",
}


# ---------------------------------------------------------------------------
# Metrics (1:1 Parity with train_whisper_danglish.py & eval_hf_gpu.py)
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "").lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = _PUNCT_SPACE_RE.sub(" ", s)
    s = _NON_WORD_RE.sub(" ", s)
    tokens = [tok.strip("'") for tok in s.split()]
    return " ".join(tok for tok in tokens if tok)


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, a in enumerate(seq_a, 1):
        curr = [i] + [0] * len(seq_b)
        for j, b in enumerate(seq_b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if a == b else 1))
        prev = curr
    return prev[-1]


def compute_wer_cer(ref: str, hyp: str) -> Dict[str, Any]:
    ref_norm = normalize_text(ref)
    hyp_norm = normalize_text(hyp)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    word_edits = levenshtein_distance(ref_words, hyp_words)
    char_edits = levenshtein_distance(ref_norm, hyp_norm)
    wer = (word_edits / len(ref_words)) if ref_words else (0.0 if not hyp_words else 1.0)
    cer = (char_edits / len(ref_norm)) if ref_norm else (0.0 if not hyp_norm else 1.0)
    return {
        "ref_words": len(ref_words),
        "hyp_words": len(hyp_words),
        "word_edits": word_edits,
        "wer": wer,
        "ref_chars": len(ref_norm),
        "char_edits": char_edits,
        "cer": cer,
    }


def _find_subsequence(haystack: List[str], needle: List[str], used: List[bool]) -> int:
    m = len(needle)
    if m == 0:
        return -1
    for i in range(len(haystack) - m + 1):
        if any(used[i : i + m]):
            continue
        if haystack[i : i + m] == needle:
            return i
    return -1


def compute_term_preservation(hyp: str, terms: Sequence[str]) -> Dict[str, Any]:
    if not terms:
        return {"total_terms": 0, "matched_exact": 0, "matched_relaxed": 0, "exact": None, "relaxed": None}
    hyp_norm = normalize_text(hyp)
    hyp_tokens = hyp_norm.split()
    hyp_joined = "".join(hyp_tokens)
    used_exact = [False] * len(hyp_tokens)
    matched_exact = 0
    matched_relaxed = 0
    norm_terms = [normalize_text(str(t)) for t in terms if normalize_text(str(t))]
    for term in norm_terms:
        t_toks = term.split()
        idx = _find_subsequence(hyp_tokens, t_toks, used_exact)
        if idx >= 0:
            for k in range(idx, idx + len(t_toks)):
                used_exact[k] = True
            matched_exact += 1
            matched_relaxed += 1
        else:
            t_compact = "".join(t_toks)
            if len(t_compact) >= 4 and t_compact in hyp_joined:
                matched_relaxed += 1
    total = len(norm_terms)
    return {
        "total_terms": total,
        "matched_exact": matched_exact,
        "matched_relaxed": matched_relaxed,
        "exact": (matched_exact / total) if total else None,
        "relaxed": (matched_relaxed / total) if total else None,
    }


def auto_extract_danish_terms(ref_text: str, english_terms: Optional[Sequence[str]] = None) -> List[str]:
    en_toks: Set[str] = set()
    for t in (english_terms or []):
        en_toks.update(normalize_text(str(t)).split())
    out: List[str] = []
    for tok in normalize_text(ref_text).split():
        if tok in en_toks:
            continue
        if any(ch in tok for ch in ("æ", "ø", "å")) or tok in _DANISH_CORE_WORDS:
            out.append(tok)
    return out


def detect_hallucination_flags(ref: str, hyp: str, prompt_used: Optional[str]) -> Dict[str, Any]:
    ref_norm = normalize_text(ref)
    hyp_norm = normalize_text(hyp)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()

    prompt_echo_matches: List[str] = []
    phrases_to_check = list(_PROMPT_ECHO_PHRASES)
    if prompt_used:
        p_words = normalize_text(prompt_used).split()
        for n in (4, 3):
            for i in range(len(p_words) - n + 1):
                phrases_to_check.append(" ".join(p_words[i : i + n]))
    for phrase in dict.fromkeys(phrases_to_check):
        if phrase in hyp_norm and phrase not in ref_norm:
            prompt_echo_matches.append(phrase)

    rep_loop = False
    run = 1
    for i in range(1, len(hyp_words)):
        if hyp_words[i] == hyp_words[i - 1]:
            run += 1
            if run >= 4:
                rep_loop = True
                break
        else:
            run = 1
    if not rep_loop:
        for n in range(2, 9):
            if len(hyp_words) < n * 3:
                continue
            for i in range(len(hyp_words) - n * 3 + 1):
                gram = hyp_words[i : i + n]
                if hyp_words[i + n : i + 2 * n] == gram and hyp_words[i + 2 * n : i + 3 * n] == gram:
                    rep_loop = True
                    break
            if rep_loop:
                break
    if not rep_loop and len(hyp_words) >= 20:
        trigrams = [tuple(hyp_words[i : i + 3]) for i in range(len(hyp_words) - 2)]
        _, top_cnt = Counter(trigrams).most_common(1)[0]
        if top_cnt >= 4 and (top_cnt * 3) / len(hyp_words) > 0.35:
            rep_loop = True

    runaway = bool(ref_words) and len(hyp_words) > max(int(2.5 * len(ref_words)), len(ref_words) + 20)
    return {
        "prompt_echo": len(prompt_echo_matches) > 0,
        "repetition_loop": rep_loop,
        "runaway_length": runaway,
    }


def strip_prompt_prefix(seq: List[int], sot_id: int, sop_id: int) -> List[int]:
    if seq and seq[0] == sop_id:
        try:
            idx = seq.index(sot_id)
            return seq[idx:]
        except ValueError:
            return seq
    return seq


def _agg_wer_cer(recs: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    if not recs:
        return None, None
    we = sum(r["wer_cer"]["word_edits"] for r in recs)
    rw = sum(r["wer_cer"]["ref_words"] for r in recs)
    ce = sum(r["wer_cer"]["char_edits"] for r in recs)
    rc = sum(r["wer_cer"]["ref_chars"] for r in recs)
    return (round(we / rw, 5) if rw else 0.0, round(ce / rc, 5) if rc else 0.0)


def _agg_term(recs: List[Dict[str, Any]], key: str) -> Tuple[Optional[float], Optional[float], int]:
    tot = sum(r[key]["total_terms"] for r in recs)
    me = sum(r[key]["matched_exact"] for r in recs)
    mr = sum(r[key]["matched_relaxed"] for r in recs)
    return (round(me / tot, 5) if tot else None, round(mr / tot, 5) if tot else None, tot)


# ---------------------------------------------------------------------------
# Whisper Special Tokens & Audio/Manifest Helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WhisperSpecialTokens:
    eot_id: int
    sot_id: int
    en_id: int
    da_id: int
    transcribe_id: int
    startofprev_id: int
    nospeech_id: int
    notimestamps_id: int
    ts_0_id: int
    ts_max_id: int
    lang_map: Dict[str, int]

    @classmethod
    def from_tokenizer(cls, tokenizer: Any) -> "WhisperSpecialTokens":
        def must_id(tok_str: str) -> int:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if tid is None or tokenizer.convert_ids_to_tokens(int(tid)) != tok_str:
                raise ValueError(f"Tokenizer missing required special token: {tok_str} (got tid={tid})")
            return int(tid)

        eot = must_id("<|endoftext|>")
        sot = must_id("<|startoftranscript|>")
        en = must_id("<|en|>")
        da = must_id("<|da|>")
        transcribe = must_id("<|transcribe|>")
        startofprev = must_id("<|startofprev|>")
        nospeech = must_id("<|nospeech|>")
        notimestamps = must_id("<|notimestamps|>")
        ts_0 = must_id("<|0.00|>")
        ts_max = must_id("<|30.00|>")
        if ts_max - ts_0 != 1500:
            raise ValueError(f"Expected 1501 timestamp tokens (0.00..30.00), got ts_0={ts_0}, ts_max={ts_max}")
        return cls(
            eot_id=eot,
            sot_id=sot,
            en_id=en,
            da_id=da,
            transcribe_id=transcribe,
            startofprev_id=startofprev,
            nospeech_id=nospeech,
            notimestamps_id=notimestamps,
            ts_0_id=ts_0,
            ts_max_id=ts_max,
            lang_map={"en": en, "da": da},
        )

    def lang_id(self, lang: str, tokenizer: Any = None) -> int:
        code = (lang or "da").strip().lower()
        if code in self.lang_map:
            return self.lang_map[code]
        if tokenizer is not None:
            tok_s = f"<|{code}|>"
            tid = tokenizer.convert_tokens_to_ids(tok_s)
            if tid is not None and tokenizer.convert_ids_to_tokens(int(tid)) == tok_s:
                return int(tid)
        raise ValueError(f"Unsupported Whisper language code: {lang!r}")

    def timestamp_id(self, duration_s: float) -> int:
        clamped = max(0.02, min(float(duration_s), 30.0))
        bin_idx = max(1, min(1500, int(round(clamped / 0.02))))
        return self.ts_0_id + bin_idx


def load_audio_16k(audio_path: str) -> np.ndarray:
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
    if len(wav) > MAX_CLIP_SAMPLES:
        wav = wav[:MAX_CLIP_SAMPLES]
    return np.ascontiguousarray(wav, dtype=np.float32)


def stable_hash_unit(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# F0-Mask & Frequency-Weighted SpecAugment (Whisper 128-Mel Native)
# ---------------------------------------------------------------------------

class WhisperModeMelAugmenter:
    """
    Whisper-Mode log-mel spectrogram augmenter operating on `[B, n_mels=128, T=3000]`:
      1. `F0-Mask` (`mel bins 0..12`, `0–300 Hz` on Whisper's 128-bin Slaney mel scale):
         Applied to normal non-silence utterances with probability `f0_mask_prob` (default 0.30).
         Replaces bins `0..f0_mask_bins-1` (default 13 bins = 0..12 inclusive) with each utterance's
         silent mel floor `mel[i].amin()`, removing glottal fundamental energy while keeping
         F1/F2/F3 vocal-tract cues intact.
      2. Frequency-Weighted SpecAugment (`freq_weighted_specaug=True`):
         Biases frequency masks strongly toward `< 1 kHz` (`mel bins 0..41`, prob `low_freq_bias=0.75`,
         width `4..12` bins) while keeping `>= 1 kHz` masks rare (`0.25`) and narrow (`2..6` bins) to
         protect high-frequency whispered F2/F3/fricative formant ridges, plus duration-aware time masks.
    """

    def __init__(
        self,
        *,
        f0_mask_prob: float = 0.30,
        f0_mask_bins: int = 13,  # bins 0..12 inclusive (~0..304 Hz on Whisper 128-mel)
        f0_mask_granularity: str = "sample",  # "sample" or "batch"
        freq_weighted_specaug: bool = True,
        low_freq_cutoff_bin: int = 42,  # mel[41]=982 Hz, mel[42]=1005 Hz
        low_freq_bias: float = 0.75,
        n_freq_masks: int = 2,
        low_freq_max_width: int = 12,
        high_freq_max_width: int = 5,
        n_time_masks: int = 2,
        time_mask_max_width: int = 35,
        specaug_prob: float = 0.85,
        seed: int = 42,
    ):
        self.f0_mask_prob = float(f0_mask_prob)
        self.f0_mask_bins = int(f0_mask_bins)
        self.f0_mask_granularity = str(f0_mask_granularity)
        self.freq_weighted_specaug = bool(freq_weighted_specaug)
        self.low_freq_cutoff_bin = int(low_freq_cutoff_bin)
        self.low_freq_bias = float(low_freq_bias)
        self.n_freq_masks = int(n_freq_masks)
        self.low_freq_max_width = int(low_freq_max_width)
        self.high_freq_max_width = int(high_freq_max_width)
        self.n_time_masks = int(n_time_masks)
        self.time_mask_max_width = int(time_mask_max_width)
        self.specaug_prob = float(specaug_prob)
        self._rng = random.Random(seed)

    def __call__(
        self,
        mel: torch.Tensor,
        *,
        is_pseudo_whisper: Optional[Sequence[bool]] = None,
        is_silence: Optional[Sequence[bool]] = None,
        valid_mel_frames: Optional[Sequence[int]] = None,
        return_stats: bool = False,
    ) -> Any:
        """
        Apply F0-Mask and Frequency-Weighted SpecAugment on `mel` `[B, n_mels, T]`.
        Returns augmented tensor (or `(augmented, stats_dict)` if `return_stats=True`).
        """
        if mel.ndim != 3:
            raise ValueError(f"Expected 3D mel tensor [B, n_mels, T], got shape {tuple(mel.shape)}")
        bsz, n_mels, n_frames = mel.shape
        out = mel.clone()

        pw_flags = list(is_pseudo_whisper) if is_pseudo_whisper is not None else [False] * bsz
        sil_flags = list(is_silence) if is_silence is not None else [False] * bsz
        v_frames = list(valid_mel_frames) if valid_mel_frames is not None else [n_frames] * bsz

        f0_bins = min(self.f0_mask_bins, n_mels)
        low_cut = min(self.low_freq_cutoff_bin, n_mels)

        # Optional batch-level gate if requested ("30% of normal batches")
        batch_f0_active = (self._rng.random() < self.f0_mask_prob) if self.f0_mask_granularity == "batch" else None

        n_f0_masked = 0
        n_low_fmasks = 0
        n_high_fmasks = 0
        n_tmasks = 0

        for i in range(bsz):
            if sil_flags[i]:
                continue

            # 1. F0-Mask (mel bins 0..12, 0-300 Hz) on normal speech ONLY
            if not pw_flags[i] and self.f0_mask_prob > 0.0 and f0_bins > 0:
                do_f0 = batch_f0_active if batch_f0_active is not None else (self._rng.random() < self.f0_mask_prob)
                if do_f0:
                    floor_val = out[i].amin()
                    out[i, :f0_bins, :] = floor_val
                    n_f0_masked += 1

            # 2. Frequency-Weighted SpecAugment (protects > 1 kHz whisper formant ridges)
            if self.freq_weighted_specaug and self._rng.random() < self.specaug_prob:
                fill_val = out[i].mean()

                # Frequency masks biased toward < 1 kHz
                for _ in range(self.n_freq_masks):
                    if low_cut >= 6 and self._rng.random() < self.low_freq_bias:
                        w = self._rng.randint(3, min(self.low_freq_max_width, low_cut))
                        f0 = self._rng.randint(0, max(0, low_cut - w))
                        out[i, f0 : f0 + w, :] = fill_val
                        n_low_fmasks += 1
                    elif n_mels - low_cut >= 4:
                        hi_span = n_mels - low_cut
                        w = self._rng.randint(2, min(self.high_freq_max_width, hi_span))
                        f0 = self._rng.randint(low_cut, max(low_cut, n_mels - w))
                        out[i, f0 : f0 + w, :] = fill_val
                        n_high_fmasks += 1

                # Duration-aware time masks (strictly inside active audio region)
                vf = max(10, min(int(v_frames[i]), n_frames))
                max_tw = min(self.time_mask_max_width, max(4, int(0.08 * vf)))
                for _ in range(self.n_time_masks):
                    tw = self._rng.randint(4, max(4, max_tw))
                    if vf > tw:
                        t0 = self._rng.randint(0, vf - tw)
                        out[i, :, t0 : t0 + tw] = fill_val
                        n_tmasks += 1

        if return_stats:
            return out, {
                "f0_masked_items": n_f0_masked,
                "low_freq_masks": n_low_fmasks,
                "high_freq_masks": n_high_fmasks,
                "time_masks": n_tmasks,
            }
        return out


# ---------------------------------------------------------------------------
# Dataset, 85/15 Epoch Mixture & Exact Prompt/Timestamp/Distillation Collator
# ---------------------------------------------------------------------------

def _parse_manifest_items(
    manifest_path: Path,
    tokenizer: Any,
    specials: WhisperSpecialTokens,
    *,
    is_pseudo_whisper_default: bool,
    max_target_positions: int = 448,
    leading_space: bool = True,
    max_samples: int = 0,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    raw_rows = load_jsonl(manifest_path)
    if max_samples > 0 and len(raw_rows) > max_samples:
        rng = random.Random(seed)
        indices = list(range(len(raw_rows)))
        rng.shuffle(indices)
        raw_rows = [raw_rows[i] for i in sorted(indices[:max_samples])]

    items: List[Dict[str, Any]] = []
    dropped: Counter = Counter()
    prompt_cache_raw: Dict[str, List[int]] = {}
    prompt_cache_sp: Dict[str, List[int]] = {}

    for idx, r in enumerate(raw_rows):
        audio_path = r.get("audio_path") or r.get("path") or r.get("wav_path")
        is_silence = bool(r.get("is_silence", False)) or (str(r.get("bucket") or "") == "silence_grounding")
        text = r.get("text")
        if not audio_path or not os.path.exists(str(audio_path)):
            dropped["missing_audio"] += 1
            continue
        dur = float(r.get("duration_s") or 0.0)
        if dur <= 0.2 or dur > 30.5:
            dropped["bad_duration"] += 1
            continue

        if is_silence:
            clean_txt = ""
            text_toks = []
        else:
            if text is None or not str(text).strip():
                dropped["empty_text"] += 1
                continue
            clean_txt = _SPECIAL_TAG_RE.sub("", str(text)).strip()
            if not clean_txt:
                dropped["empty_after_clean"] += 1
                continue
            txt_for_tok = (" " + clean_txt) if leading_space else clean_txt
            text_toks = [t for t in tokenizer.encode(txt_for_tok, add_special_tokens=False) if t < specials.eot_id]
            if not text_toks:
                dropped["empty_tokens"] += 1
                continue

        if len(text_toks) + 5 > max_target_positions:
            dropped["too_long_tokens"] += 1
            continue

        wlang = str(r.get("whisper_lang") or r.get("dominant_lang") or r.get("language") or "da").lower().strip()
        if wlang not in ("da", "en"):
            wlang = "da"

        prompt_txt = _SPECIAL_TAG_RE.sub("", str(r.get("prompt_text") or "")).strip()
        if prompt_txt:
            if prompt_txt not in prompt_cache_raw:
                prompt_cache_raw[prompt_txt] = [
                    t for t in tokenizer.encode(prompt_txt, add_special_tokens=False) if t < specials.eot_id
                ]
                prompt_cache_sp[prompt_txt] = [
                    t for t in tokenizer.encode(" " + prompt_txt, add_special_tokens=False) if t < specials.eot_id
                ]
            p_raw = prompt_cache_raw[prompt_txt]
            p_sp = prompt_cache_sp[prompt_txt]
        else:
            p_raw, p_sp = [], []

        is_pw = bool(r.get("is_pseudo_whisper", is_pseudo_whisper_default))
        orig_ap = r.get("orig_audio_path")
        if orig_ap and not os.path.exists(str(orig_ap)):
            orig_ap = None

        items.append({
            "clip_id": str(r.get("clip_id") or r.get("id") or f"clip_{idx:06d}"),
            "sample_id": str(r.get("sample_id") or r.get("clip_id") or f"clip_{idx:06d}"),
            "audio_path": str(audio_path),
            "orig_audio_path": str(orig_ap) if orig_ap else None,
            "duration_s": min(dur, 30.0),
            "text": clean_txt,
            "text_toks": text_toks,
            "whisper_lang": wlang,
            "prompt_mode": str(r.get("prompt_mode") or ("codictate_prompt" if prompt_txt else "none")),
            "prompt_text": prompt_txt,
            "prompt_toks_raw": p_raw,
            "prompt_toks_space": p_sp,
            "bucket": str(r.get("bucket") or "unknown"),
            "is_silence": is_silence,
            "is_pseudo_whisper": is_pw,
            "pw_method": r.get("pw_method"),
            "english_terms": list(r.get("english_terms") or []),
            "danish_terms": list(r.get("danish_terms") or []),
        })

    if dropped:
        print(f"[Dataset] {manifest_path.name}: kept={len(items)} / {len(raw_rows)} | dropped={dict(dropped)}", flush=True)
    return items


class WhisperModeSimpleDataset(Dataset):
    def __init__(self, items: List[Dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


class WhisperModeMixtureDataset(Dataset):
    """
    Exact per-epoch `85% Normal + 15% Pseudo-Whisper` mixture dataset (`--whisper-ratio 0.15`).
    Call `set_epoch(epoch)` at the start of each epoch to refresh deterministic whisper sampling.
    """

    def __init__(
        self,
        normal_items: List[Dict[str, Any]],
        whisper_items: List[Dict[str, Any]],
        *,
        whisper_ratio: float = 0.15,
        seed: int = 42,
    ):
        if not (0.0 <= whisper_ratio < 1.0):
            raise ValueError(f"whisper_ratio must be in [0, 1), got {whisper_ratio}")
        self.normal_items = normal_items
        self.whisper_items = whisper_items
        self.whisper_ratio = float(whisper_ratio)
        self.seed = int(seed)
        self.epoch_items: List[Dict[str, Any]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = random.Random(self.seed + 1009 * int(epoch))
        if not self.whisper_items or self.whisper_ratio <= 0.0:
            self.epoch_items = list(self.normal_items)
            return

        n_norm = len(self.normal_items)
        n_wh_target = max(1, int(round(n_norm * self.whisper_ratio / (1.0 - self.whisper_ratio))))

        wh_pool = list(self.whisper_items)
        rng.shuffle(wh_pool)
        chosen_wh: List[Dict[str, Any]] = []
        while len(chosen_wh) < n_wh_target:
            need = n_wh_target - len(chosen_wh)
            if need >= len(wh_pool):
                chosen_wh.extend(wh_pool)
                rng.shuffle(wh_pool)
            else:
                chosen_wh.extend(wh_pool[:need])

        self.epoch_items = list(self.normal_items) + chosen_wh
        rng.shuffle(self.epoch_items)

    def __len__(self) -> int:
        return len(self.epoch_items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.epoch_items[idx]


class WhisperModeCollator:
    """
    Exact prompt-aware, timestamp-aware, post-AGC gain-jitter, F0-Mask, Frequency-Weighted
    SpecAugment, and paired-distillation collator for Tier 2 Whisper-Mode LoRA training.
    """

    def __init__(
        self,
        processor: WhisperProcessor,
        specials: WhisperSpecialTokens,
        *,
        timestamp_mode: str = "notimestamps",
        ts_prob: float = 0.55,
        max_target_positions: int = 448,
        max_prompt_tokens: int = 128,
        is_train: bool = True,
        gain_jitter_db: float = 4.0,
        apply_gain_jitter: bool = True,
        mel_augmenter: Optional[WhisperModeMelAugmenter] = None,
        load_paired_orig: bool = False,
        seed: int = 42,
    ):
        if timestamp_mode not in ("notimestamps", "mixed", "timestamps"):
            raise ValueError(f"Unsupported timestamp_mode: {timestamp_mode}")
        self.feature_extractor = processor.feature_extractor
        self.tokenizer = processor.tokenizer
        self.specials = specials
        self.timestamp_mode = timestamp_mode
        self.ts_prob = float(ts_prob)
        self.max_target_positions = int(max_target_positions)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.is_train = bool(is_train)
        self.gain_jitter_db = float(gain_jitter_db)
        self.apply_gain_jitter = bool(apply_gain_jitter and is_train and gain_jitter_db > 0.0)
        self.mel_augmenter = mel_augmenter if is_train else None
        self.load_paired_orig = bool(load_paired_orig and is_train)
        self.seed = int(seed)
        self._rng = random.Random(seed)

    def _encode_prompt(self, item: Dict[str, Any]) -> List[int]:
        prompt_text = item.get("prompt_text", "")
        if not prompt_text:
            return []
        if self.is_train:
            use_lead_space = self._rng.random() < 0.30
        else:
            use_lead_space = stable_hash_unit(f"pspace:{self.seed}:{item['sample_id']}") < 0.30
        if "prompt_toks_raw" in item and "prompt_toks_space" in item:
            toks = list(item["prompt_toks_space"] if use_lead_space else item["prompt_toks_raw"])
        else:
            p_str = (" " + prompt_text) if use_lead_space else prompt_text
            toks = [t for t in self.tokenizer.encode(p_str, add_special_tokens=False) if t < self.specials.eot_id]
        if len(toks) > self.max_prompt_tokens:
            toks = toks[-self.max_prompt_tokens :]
        return toks

    def build_token_pair(
        self,
        item: Dict[str, Any],
        actual_duration_s: float,
    ) -> Tuple[List[int], List[int], bool]:
        if self.timestamp_mode == "notimestamps":
            use_ts = False
        elif self.timestamp_mode == "timestamps":
            use_ts = True
        else:
            if self.is_train:
                use_ts = self._rng.random() < self.ts_prob
            else:
                use_ts = stable_hash_unit(f"tsmode:{self.seed}:{item['sample_id']}") < self.ts_prob

        lang_id = self.specials.lang_id(item["whisper_lang"], self.tokenizer)
        is_silence = bool(item.get("is_silence", False))
        text_toks = list(item["text_toks"])

        if is_silence:
            if use_ts:
                base_prefix = [self.specials.sot_id, lang_id, self.specials.transcribe_id]
                target = [self.specials.notimestamps_id, self.specials.eot_id]
            else:
                base_prefix = [self.specials.sot_id, lang_id, self.specials.transcribe_id, self.specials.notimestamps_id]
                target = [self.specials.eot_id]
        elif use_ts:
            ts_end_id = self.specials.timestamp_id(actual_duration_s)
            base_prefix = [self.specials.sot_id, lang_id, self.specials.transcribe_id]
            target = [self.specials.ts_0_id, *text_toks, ts_end_id, self.specials.eot_id]
        else:
            base_prefix = [self.specials.sot_id, lang_id, self.specials.transcribe_id, self.specials.notimestamps_id]
            target = [*text_toks, self.specials.eot_id]

        prompt_toks = self._encode_prompt(item)
        budget_for_prompt = self.max_target_positions - (len(base_prefix) + len(target) - 1)
        if prompt_toks and budget_for_prompt >= 2:
            max_p = budget_for_prompt - 1
            if len(prompt_toks) > max_p:
                prompt_toks = prompt_toks[-max_p:]
            prefix = [self.specials.startofprev_id, *prompt_toks, *base_prefix]
        else:
            prefix = base_prefix

        full_seq = prefix + target
        dec_in = full_seq[:-1]
        labels = [-100] * (len(prefix) - 1) + target
        return dec_in, labels, use_ts

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        waves: List[np.ndarray] = []
        dec_in_list: List[List[int]] = []
        labels_list: List[List[int]] = []
        is_pw_flags: List[bool] = []
        is_sil_flags: List[bool] = []
        valid_mel_frames: List[int] = []
        valid_enc_frames: List[int] = []

        orig_waves: List[np.ndarray] = []
        orig_indices: List[int] = []

        for idx, item in enumerate(batch):
            wav = load_audio_16k(item["audio_path"])
            actual_dur = min(max(len(wav) / float(SAMPLE_RATE), 0.02), 30.0) if len(wav) > 0 else float(item["duration_s"])
            is_sil = bool(item.get("is_silence", False))
            is_pw = bool(item.get("is_pseudo_whisper", False))

            # ±4 dB post-AGC gain jitter
            if self.apply_gain_jitter and len(wav) > 0 and not is_sil:
                gain_db = self._rng.uniform(-self.gain_jitter_db, self.gain_jitter_db)
                scale = float(10.0 ** (gain_db / 20.0))
                peak = float(np.max(np.abs(wav)))
                if peak > 0.0 and peak * scale > 0.99:
                    scale = 0.99 / peak
                wav = (wav * scale).astype(np.float32, copy=False)

            dec_in, lbl, _ = self.build_token_pair(item, actual_dur)
            waves.append(wav)
            dec_in_list.append(dec_in)
            labels_list.append(lbl)
            is_pw_flags.append(is_pw)
            is_sil_flags.append(is_sil)
            valid_mel_frames.append(max(10, min(3000, int(math.ceil(actual_dur * WHISPER_MEL_FRAMES_PER_SEC)))))
            valid_enc_frames.append(max(1, min(1500, int(math.ceil(actual_dur * WHISPER_ENCODER_FRAMES_PER_SEC)))))

            if self.load_paired_orig and is_pw and item.get("orig_audio_path"):
                orig_ap = str(item["orig_audio_path"])
                if os.path.exists(orig_ap):
                    orig_waves.append(load_audio_16k(orig_ap))
                    orig_indices.append(idx)

        fe_out = self.feature_extractor(
            waves,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        )
        input_features = fe_out.input_features  # [B, 128, 3000]

        if self.mel_augmenter is not None:
            input_features = self.mel_augmenter(
                input_features,
                is_pseudo_whisper=is_pw_flags,
                is_silence=is_sil_flags,
                valid_mel_frames=valid_mel_frames,
            )

        max_len = max(len(x) for x in dec_in_list)
        bsz = len(dec_in_list)
        decoder_input_ids = torch.full((bsz, max_len), self.specials.eot_id, dtype=torch.long)
        decoder_attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, (di, lb) in enumerate(zip(dec_in_list, labels_list)):
            n = len(di)
            decoder_input_ids[i, :n] = torch.tensor(di, dtype=torch.long)
            decoder_attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(lb, dtype=torch.long)

        out_batch: Dict[str, Any] = {
            "input_features": input_features,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
            "is_pseudo_whisper": torch.tensor(is_pw_flags, dtype=torch.bool),
            "valid_enc_frames": torch.tensor(valid_enc_frames, dtype=torch.long),
        }

        if orig_waves:
            orig_fe = self.feature_extractor(
                orig_waves,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
            )
            out_batch["orig_input_features"] = orig_fe.input_features
            out_batch["orig_batch_indices"] = torch.tensor(orig_indices, dtype=torch.long)
        else:
            out_batch["orig_input_features"] = None
            out_batch["orig_batch_indices"] = torch.empty((0,), dtype=torch.long)

        return out_batch


# ---------------------------------------------------------------------------
# Encoder-Heavy Whisper-Mode LoRA Setup
# ---------------------------------------------------------------------------

def resolve_model_ref(model_ref: str) -> Path:
    p = Path(model_ref).expanduser()
    if p.exists() and p.is_dir():
        return p.resolve()
    try:
        return Path(snapshot_download(repo_id=model_ref, local_files_only=True, ignore_patterns=WHISPER_IGNORE_PATTERNS))
    except Exception:
        return Path(snapshot_download(repo_id=model_ref, local_files_only=False, ignore_patterns=WHISPER_IGNORE_PATTERNS))


def apply_whisper_mode_lora(
    model: WhisperForConditionalGeneration,
    *,
    encoder_lora_r: int = 32,
    encoder_lora_alpha: int = 64,
    encoder_lora_targets: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
    decoder_lora_r: int = 0,
    decoder_lora_alpha: int = 16,
    decoder_lora_targets: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
    lora_dropout: float = 0.05,
    use_hf_spec_augment: bool = False,
    gradient_checkpointing: bool = True,
    resume_from_lora: Optional[str] = None,
) -> PeftModel:
    """
    Attach Tier 2 Encoder-Heavy LoRA:
      - Encoder attention projections (`q_proj, k_proj, v_proj, out_proj`) at `r=32, alpha=64`.
      - Decoder strictly FROZEN when `decoder_lora_r == 0` (or optional low-rank `r=8` via
        exact `rank_pattern` / `alpha_pattern`).
      - `embed_tokens` and `proj_out` strictly frozen and asserted.
    """
    model.config.use_cache = False
    model.config.apply_spec_augment = bool(use_hf_spec_augment)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if resume_from_lora:
        peft_model = PeftModel.from_pretrained(model, str(Path(resume_from_lora).expanduser()), is_trainable=True)
    else:
        enc_set = set(encoder_lora_targets)
        dec_set = set(decoder_lora_targets)
        matched_enc: List[str] = []
        matched_dec: List[str] = []

        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if name.startswith("model.encoder.layers.") and leaf in enc_set:
                matched_enc.append(name)
            elif decoder_lora_r > 0 and name.startswith("model.decoder.layers.") and leaf in dec_set:
                matched_dec.append(name)

        if not matched_enc:
            raise RuntimeError(f"No encoder Linear modules matched {encoder_lora_targets}!")

        all_targets = matched_enc + matched_dec
        rank_pattern: Dict[str, int] = {}
        alpha_pattern: Dict[str, int] = {}
        if matched_dec and (decoder_lora_r != encoder_lora_r or decoder_lora_alpha != encoder_lora_alpha):
            for mname in matched_dec:
                rank_pattern[mname] = int(decoder_lora_r)
                alpha_pattern[mname] = int(decoder_lora_alpha)

        lora_cfg = LoraConfig(
            r=int(encoder_lora_r),
            lora_alpha=int(encoder_lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=all_targets,
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
            bias="none",
        )
        peft_model = get_peft_model(model, lora_cfg)

    # Hard guarantees: embed_tokens, proj_out (and decoder when decoder_lora_r == 0) remain frozen!
    enc_trainable = 0
    dec_trainable = 0
    for name, param in peft_model.named_parameters():
        if "embed_tokens" in name or "proj_out" in name:
            param.requires_grad = False
        if decoder_lora_r == 0 and ".decoder." in name:
            param.requires_grad = False
        if param.requires_grad:
            if ".encoder." in name:
                enc_trainable += param.numel()
            elif ".decoder." in name:
                dec_trainable += param.numel()

    emb_p = peft_model.base_model.model.model.decoder.embed_tokens.weight
    proj_p = peft_model.base_model.model.proj_out.weight
    assert not emb_p.requires_grad, "CRITICAL: embed_tokens.weight MUST remain frozen!"
    assert not proj_p.requires_grad, "CRITICAL: proj_out.weight MUST remain frozen!"
    if decoder_lora_r == 0:
        assert dec_trainable == 0, f"CRITICAL: Decoder MUST be frozen when decoder_lora_r=0, got {dec_trainable} trainable params!"

    print(
        f"[LoRA] Encoder-Heavy Tier 2 attached | encoder_trainable={enc_trainable:,} (r={encoder_lora_r}, a={encoder_lora_alpha}) | "
        f"decoder_trainable={dec_trainable:,} (r={decoder_lora_r}, a={decoder_lora_alpha})",
        flush=True,
    )
    return peft_model


# ---------------------------------------------------------------------------
# Comprehensive Evaluation (Normal Bidir Danglish + Pseudo-Whisper + Real Whisper)
# ---------------------------------------------------------------------------

def _is_danglish_item(item: Dict[str, Any]) -> bool:
    if item.get("is_danglish") is True:
        return True
    b = str(item.get("bucket") or item.get("eval_source") or "").lower()
    return "danglish" in b or "codeswitch" in b


def _is_en_to_da_item(item: Dict[str, Any], da_terms: Sequence[str]) -> bool:
    if item.get("is_en_to_da") is True:
        return True
    cat = str(item.get("category") or item.get("cat") or "").lower()
    if "en_to_da" in cat or "en_lead" in cat or "english_lead" in cat:
        return True
    return bool(item.get("english_leading") is True and len(da_terms) >= 1)


def _run_greedy_eval_records(
    model: PeftModel,
    processor: WhisperProcessor,
    specials: WhisperSpecialTokens,
    items: List[Dict[str, Any]],
    audio_cache: Dict[str, np.ndarray],
    *,
    device: torch.device,
    use_bf16: bool,
    return_timestamps: bool,
    eval_batch_size: int,
    eval_max_new_tokens: int,
    bidir_danglish: bool = True,
) -> List[Dict[str, Any]]:
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    prompt_tensors = {
        lang: processor.get_prompt_ids(ptxt, return_tensors="pt").to(device)
        for lang, ptxt in DICTATION_PROMPT.items()
    }

    jobs_by_lang: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        is_dg = _is_danglish_item(it)
        if is_dg and bidir_danglish:
            jobs_by_lang["da"].append(it)
            jobs_by_lang["en"].append(it)
        else:
            lang = str(it.get("whisper_lang") or it.get("expected_lang") or it.get("language") or "da").lower()
            if lang not in ("da", "en"):
                lang = "da"
            jobs_by_lang[lang].append(it)

    records: List[Dict[str, Any]] = []
    for lang, lang_items in sorted(jobs_by_lang.items()):
        prompt_txt = DICTATION_PROMPT[lang]
        prompt_ids = prompt_tensors[lang]
        for start in range(0, len(lang_items), eval_batch_size):
            sub = lang_items[start : start + eval_batch_size]
            waves = []
            for it in sub:
                ap = it["audio_path"]
                if ap not in audio_cache:
                    audio_cache[ap] = load_audio_16k(ap)
                waves.append(audio_cache[ap])

            fe = processor.feature_extractor(
                waves,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
            )
            feats = fe.input_features.to(device=device)
            attn_mask = fe.attention_mask.to(device=device)
            if amp_enabled:
                feats = feats.to(dtype=torch.bfloat16)

            with torch.inference_mode():
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    gen_ids = model.generate(
                        input_features=feats,
                        attention_mask=attn_mask,
                        language=lang,
                        task="transcribe",
                        num_beams=1,
                        do_sample=False,
                        return_timestamps=return_timestamps,
                        prompt_ids=prompt_ids,
                        max_new_tokens=eval_max_new_tokens,
                    )

            gen_list = gen_ids.detach().cpu().tolist()
            cleaned = [strip_prompt_prefix(seq, specials.sot_id, specials.startofprev_id) for seq in gen_list]
            hyps = processor.tokenizer.batch_decode(cleaned, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for it, hyp in zip(sub, hyps):
                hyp_s = hyp.strip()
                is_dg = _is_danglish_item(it)
                en_terms = list(it.get("english_terms") or [])
                da_terms = list(it.get("danish_terms") or [])
                if is_dg and not da_terms:
                    da_terms = auto_extract_danish_terms(it["text"], en_terms)
                wc = compute_wer_cer(it["text"], hyp_s)
                et = compute_term_preservation(hyp_s, en_terms) if is_dg else {"total_terms": 0, "matched_exact": 0, "matched_relaxed": 0, "exact": None, "relaxed": None}
                dt = compute_term_preservation(hyp_s, da_terms) if is_dg else {"total_terms": 0, "matched_exact": 0, "matched_relaxed": 0, "exact": None, "relaxed": None}
                fl = detect_hallucination_flags(it["text"], hyp_s, prompt_txt)
                records.append({
                    "clip_id": it.get("clip_id", ""),
                    "bucket": it.get("bucket", "unknown"),
                    "eval_source": it.get("eval_source", it.get("source", "unknown")),
                    "pw_method": it.get("pw_method"),
                    "airpods_profile": bool(it.get("airpods_profile", False)),
                    "is_danglish": is_dg,
                    "is_en_to_da": _is_en_to_da_item(it, da_terms),
                    "forced_lang": lang,
                    "ref": it["text"],
                    "hyp": hyp_s,
                    "wer_cer": wc,
                    "etpr": et,
                    "dtpr": dt,
                    "flags": fl,
                })
    return records


def evaluate_all_benchmarks(
    model: PeftModel,
    processor: WhisperProcessor,
    specials: WhisperSpecialTokens,
    *,
    val_loader: Optional[DataLoader],
    val_eval_items: Optional[List[Dict[str, Any]]],
    pseudo_whisper_items: Optional[List[Dict[str, Any]]],
    real_whisper_items: Optional[List[Dict[str, Any]]],
    audio_cache: Dict[str, np.ndarray],
    device: torch.device,
    use_bf16: bool,
    return_timestamps: bool,
    eval_batch_size: int,
    eval_max_new_tokens: int,
    bidir_danglish_eval: bool = True,
    baseline_metrics: Optional[Dict[str, Any]] = None,
    max_normal_wer_regress: float = 0.002,
) -> Dict[str, Any]:
    """
    Unified evaluation across:
      1. Validation loss (`val_loader`)
      2. Normal speech (`val_eval_subset.jsonl`: Pure DA, Pure EN, Bidirectional Danglish DA/EN)
      3. Pseudo-whisper benchmark (`eval_pseudo_whisper.jsonl`: overall + per-source DA/EN/Danglish)
      4. Real human whispered English benchmark (`eval_real_whisper_en.jsonl`)
    """
    was_training = model.training
    prev_use_cache = model.config.use_cache
    prev_spec_aug = getattr(model.config, "apply_spec_augment", False)
    base_cfg = model.base_model.model.config

    model.eval()
    model.config.use_cache = True
    base_cfg.use_cache = True
    model.config.apply_spec_augment = False
    base_cfg.apply_spec_augment = False

    gen_cfg = model.base_model.model.generation_config
    gen_cfg.forced_decoder_ids = None
    gen_cfg.max_length = None
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.forced_decoder_ids = None
        model.generation_config.max_length = None

    results: Dict[str, Any] = {}
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    try:
        stack = contextlib.ExitStack()
        stack.enter_context(_force_eager_ctx())
        # 1. Validation loss
        if val_loader is not None:
            total_loss = 0.0
            total_tokens = 0
            with torch.inference_mode():
                for batch in val_loader:
                    feats = batch["input_features"].to(device=device)
                    dec_in = batch["decoder_input_ids"].to(device=device)
                    dec_mask = batch["decoder_attention_mask"].to(device=device)
                    lbls = batch["labels"].to(device=device)
                    n_tok = int((lbls != -100).sum().item())
                    if n_tok == 0:
                        continue
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        out = model(
                            input_features=feats,
                            decoder_input_ids=dec_in,
                            decoder_attention_mask=dec_mask,
                            labels=lbls,
                        )
                    total_loss += float(out.loss.item()) * n_tok
                    total_tokens += n_tok
            results["val_loss"] = round(total_loss / max(total_tokens, 1), 6)

        # 2. Normal speech evaluation (Danish, English, Bidirectional Danglish)
        if val_eval_items:
            recs = _run_greedy_eval_records(
                model, processor, specials, val_eval_items, audio_cache,
                device=device, use_bf16=use_bf16, return_timestamps=return_timestamps,
                eval_batch_size=eval_batch_size, eval_max_new_tokens=eval_max_new_tokens,
                bidir_danglish=bidir_danglish_eval,
            )
            da_recs = [r for r in recs if not r["is_danglish"] and r["bucket"] in ("pure_da", "podcast_da")]
            en_recs = [r for r in recs if not r["is_danglish"] and r["bucket"] == "pure_en"]
            dg_all = [r for r in recs if r["is_danglish"]]
            dg_da = [r for r in dg_all if r["forced_lang"] == "da"]
            dg_en = [r for r in dg_all if r["forced_lang"] == "en"]

            da_wer, _ = _agg_wer_cer(da_recs)
            en_wer, _ = _agg_wer_cer(en_recs)
            dg_da_wer, _ = _agg_wer_cer(dg_da)
            dg_en_wer, _ = _agg_wer_cer(dg_en)
            dg_all_wer, _ = _agg_wer_cer(dg_all)
            etpr_ex, _, _ = _agg_term(dg_all, "etpr")
            dtpr_ex, _, _ = _agg_term(dg_all, "dtpr")
            n_all = max(len(recs), 1)
            results.update({
                "pure_da_wer": da_wer,
                "pure_en_wer": en_wer,
                "danglish_da_wer": dg_da_wer,
                "danglish_en_wer": dg_en_wer,
                "danglish_all_wer": dg_all_wer,
                "danglish_etpr_exact": etpr_ex,
                "danglish_dtpr_exact": dtpr_ex,
                "prompt_echo_rate": round(sum(1 for r in recs if r["flags"]["prompt_echo"]) / n_all, 5),
                "loop_rate": round(sum(1 for r in recs if r["flags"]["repetition_loop"]) / n_all, 5),
            })

        # 3. Held-out pseudo-whisper eval benchmark (DA, EN, Hard Danglish, Real Podcast Danglish)
        if pseudo_whisper_items:
            pw_recs = _run_greedy_eval_records(
                model, processor, specials, pseudo_whisper_items, audio_cache,
                device=device, use_bf16=use_bf16, return_timestamps=return_timestamps,
                eval_batch_size=eval_batch_size, eval_max_new_tokens=eval_max_new_tokens,
                bidir_danglish=False,  # primary expected_lang for speed & clean comparison
            )
            pw_wer, pw_cer = _agg_wer_cer(pw_recs)
            results["pseudo_whisper_wer"] = pw_wer
            results["pseudo_whisper_cer"] = pw_cer
            for src in ("fleurs_da", "fleurs_en", "hard_danglish", "real_podcast_danglish"):
                sub = [r for r in pw_recs if r["eval_source"] == src]
                if sub:
                    sw, _ = _agg_wer_cer(sub)
                    results[f"pw_{src}_wer"] = sw
            for meth in ("pyworld", "lpc"):
                sub = [r for r in pw_recs if r.get("pw_method") == meth]
                if sub:
                    sw, _ = _agg_wer_cer(sub)
                    results[f"pw_method_{meth}_wer"] = sw
            ap_sub = [r for r in pw_recs if r.get("airpods_profile")]
            non_ap_sub = [r for r in pw_recs if not r.get("airpods_profile")]
            if ap_sub:
                sw, _ = _agg_wer_cer(ap_sub)
                results["pw_airpods_pro3_wer"] = sw
            if non_ap_sub:
                sw, _ = _agg_wer_cer(non_ap_sub)
                results["pw_clean_mic_wer"] = sw

        # 4. Real human whispered English eval benchmark
        if real_whisper_items:
            rw_recs = _run_greedy_eval_records(
                model, processor, specials, real_whisper_items, audio_cache,
                device=device, use_bf16=use_bf16, return_timestamps=return_timestamps,
                eval_batch_size=eval_batch_size, eval_max_new_tokens=eval_max_new_tokens,
                bidir_danglish=False,
            )
            rw_wer, rw_cer = _agg_wer_cer(rw_recs)
            results["real_whisper_en_wer"] = rw_wer
            results["real_whisper_en_cer"] = rw_cer

        # Compute whisper aggregate metric (LOWER IS BETTER)
        w_parts: List[Tuple[float, float]] = []
        if results.get("real_whisper_en_wer") is not None:
            w_parts.append((0.55, float(results["real_whisper_en_wer"])))
        if results.get("pseudo_whisper_wer") is not None:
            w_parts.append((0.45, float(results["pseudo_whisper_wer"])))
        if w_parts:
            wsum = sum(w for w, _ in w_parts)
            results["whisper_composite_wer"] = round(sum((w / wsum) * v for w, v in w_parts), 5)

        # Compute normal-speech safety deltas vs baseline (alpha=0.0) if available
        if baseline_metrics:
            deltas: Dict[str, Optional[float]] = {}
            for k in ("pure_da_wer", "pure_en_wer", "danglish_da_wer", "danglish_en_wer"):
                if results.get(k) is not None and baseline_metrics.get(k) is not None:
                    deltas[f"delta_{k}"] = round(float(results[k]) - float(baseline_metrics[k]), 5)
            results.update(deltas)
            present_d = [v for v in deltas.values() if v is not None]
            max_delta = max(present_d) if present_d else 0.0
            results["max_normal_wer_delta"] = round(max_delta, 5)
            results["passes_normal_safety_gate"] = bool(max_delta <= max_normal_wer_regress + 1e-9)

            if results.get("whisper_composite_wer") is not None and baseline_metrics.get("whisper_composite_wer") is not None:
                results["whisper_wer_reduction"] = round(
                    float(baseline_metrics["whisper_composite_wer"]) - float(results["whisper_composite_wer"]), 5
                )

        # Selection score (LOWER IS BETTER; heavily penalizes any normal-WER regression > +0.2%)
        base_score = float(results.get("whisper_composite_wer") or results.get("val_loss") or 1.0)
        regress_penalty = 0.0
        if results.get("max_normal_wer_delta") is not None:
            excess = max(0.0, float(results["max_normal_wer_delta"]) - max_normal_wer_regress)
            regress_penalty = 10.0 * excess
        halluc_penalty = 0.5 * float(results.get("prompt_echo_rate") or 0.0) + 0.5 * float(results.get("loop_rate") or 0.0)
        results["selection_score"] = round(base_score + regress_penalty + halluc_penalty, 6)
    finally:
        stack.close()
        model.config.use_cache = prev_use_cache
        base_cfg.use_cache = prev_use_cache
        model.config.apply_spec_augment = prev_spec_aug
        base_cfg.apply_spec_augment = prev_spec_aug
        if was_training:
            model.train()

    return results


# ---------------------------------------------------------------------------
# Automated WiSE-FT Safety Gate Sweep (In-Place LoRA Scaling, Zero Extra VRAM!)
# ---------------------------------------------------------------------------

def _snapshot_lora_scalings(model: PeftModel) -> Dict[str, Dict[str, float]]:
    snap: Dict[str, Dict[str, float]] = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and hasattr(mod, "lora_A"):
            snap[name] = {k: float(v) for k, v in mod.scaling.items()}
    return snap


def _set_lora_alpha_scale(model: PeftModel, orig_scalings: Dict[str, Dict[str, float]], alpha: float) -> None:
    """
    Exact WiSE-FT interpolation in weight space for a LoRA adapter:
      W(alpha) = (1 - alpha) * W_base + alpha * (W_base + DeltaW) = W_base + alpha * DeltaW.
    Scaling `mod.scaling[adapter] = orig_scaling * alpha` realizes exact WiSE-FT with zero reload!
    """
    for name, mod in model.named_modules():
        if name in orig_scalings:
            for k, orig_s in orig_scalings[name].items():
                mod.scaling[k] = orig_s * float(alpha)


def run_wise_ft_safety_sweep(
    model: PeftModel,
    processor: WhisperProcessor,
    specials: WhisperSpecialTokens,
    *,
    alphas: Sequence[float],
    max_normal_wer_regress: float,
    val_eval_items: Optional[List[Dict[str, Any]]],
    pseudo_whisper_items: Optional[List[Dict[str, Any]]],
    real_whisper_items: Optional[List[Dict[str, Any]]],
    audio_cache: Dict[str, np.ndarray],
    device: torch.device,
    use_bf16: bool,
    return_timestamps: bool,
    eval_batch_size: int,
    eval_max_new_tokens: int,
    bidir_danglish_eval: bool,
    out_dir: Path,
) -> Dict[str, Any]:
    """
    Sweep WiSE-FT merge alphas (e.g. `0.65, 0.75, 0.85, 1.0`) against `alpha=0.0` baseline and
    select the alpha achieving the HIGHEST whisper WER reduction that strictly guarantees
    `DeltaWER_normal <= +0.2%` across Danish, English, and Danglish!
    """
    orig_scalings = _snapshot_lora_scalings(model)
    print(
        f"\n[WiSE-FT Gate] Running automated safety-gate sweep over alphas={list(alphas)} "
        f"(max normal WER regress <= +{max_normal_wer_regress * 100:.2f}%)",
        flush=True,
    )

    # 1. Measure exact alpha=0.0 baseline (adapter disabled)
    with model.disable_adapter():
        baseline = evaluate_all_benchmarks(
            model, processor, specials,
            val_loader=None,
            val_eval_items=val_eval_items,
            pseudo_whisper_items=pseudo_whisper_items,
            real_whisper_items=real_whisper_items,
            audio_cache=audio_cache,
            device=device,
            use_bf16=use_bf16,
            return_timestamps=return_timestamps,
            eval_batch_size=eval_batch_size,
            eval_max_new_tokens=eval_max_new_tokens,
            bidir_danglish_eval=bidir_danglish_eval,
            baseline_metrics=None,
            max_normal_wer_regress=max_normal_wer_regress,
        )
    print(
        f"[WiSE-FT Base alpha=0.00] da={baseline.get('pure_da_wer')} | en={baseline.get('pure_en_wer')} | "
        f"dg(da/en)={baseline.get('danglish_da_wer')}/{baseline.get('danglish_en_wer')} | "
        f"pw_wer={baseline.get('pseudo_whisper_wer')} | real_w_en={baseline.get('real_whisper_en_wer')}",
        flush=True,
    )

    sweep_rows: List[Dict[str, Any]] = []
    tested_alphas = [float(a) for a in alphas]

    def _eval_alpha(a: float) -> Dict[str, Any]:
        _set_lora_alpha_scale(model, orig_scalings, a)
        ev = evaluate_all_benchmarks(
            model, processor, specials,
            val_loader=None,
            val_eval_items=val_eval_items,
            pseudo_whisper_items=pseudo_whisper_items,
            real_whisper_items=real_whisper_items,
            audio_cache=audio_cache,
            device=device,
            use_bf16=use_bf16,
            return_timestamps=return_timestamps,
            eval_batch_size=eval_batch_size,
            eval_max_new_tokens=eval_max_new_tokens,
            bidir_danglish_eval=bidir_danglish_eval,
            baseline_metrics=baseline,
            max_normal_wer_regress=max_normal_wer_regress,
        )
        ev["alpha"] = round(a, 4)
        gate_tag = "PASS" if ev.get("passes_normal_safety_gate") else "FAIL"
        print(
            f"[WiSE-FT alpha={a:.2f} {gate_tag}] max_norm_delta={ev.get('max_normal_wer_delta'):+.4f} | "
            f"da={ev.get('pure_da_wer')} ({ev.get('delta_pure_da_wer', 0.0):+.4f}) | "
            f"en={ev.get('pure_en_wer')} ({ev.get('delta_pure_en_wer', 0.0):+.4f}) | "
            f"dg={ev.get('danglish_da_wer')}/{ev.get('danglish_en_wer')} | "
            f"pw={ev.get('pseudo_whisper_wer')} (airpods={ev.get('pw_airpods_pro3_wer')}/clean={ev.get('pw_clean_mic_wer')}) | "
            f"real_w_en={ev.get('real_whisper_en_wer')} | "
            f"w_gain={ev.get('whisper_wer_reduction')}",
            flush=True,
        )
        return ev

    try:
        for a in tested_alphas:
            sweep_rows.append(_eval_alpha(a))

        passing = [r for r in sweep_rows if r.get("passes_normal_safety_gate")]
        # If none passed, probe conservative fallback alphas automatically
        if not passing:
            print("[WiSE-FT Gate] No primary alpha passed <= +0.2% gate; probing conservative fallback alphas [0.50, 0.35, 0.25]...", flush=True)
            for a_fb in (0.50, 0.35, 0.25):
                if all(abs(a_fb - prev) > 1e-4 for prev in tested_alphas):
                    tested_alphas.append(a_fb)
                    sweep_rows.append(_eval_alpha(a_fb))
            passing = [r for r in sweep_rows if r.get("passes_normal_safety_gate")]

        if passing:
            # Highest whisper WER reduction (tie-break: lower max_normal_wer_delta)
            best = max(
                passing,
                key=lambda r: (
                    float(r.get("whisper_wer_reduction") or -float(r.get("whisper_composite_wer") or 1.0)),
                    -float(r.get("max_normal_wer_delta") or 0.0),
                ),
            )
            gate_passed = True
        else:
            # Fallback: smallest normal regression
            best = min(sweep_rows, key=lambda r: float(r.get("max_normal_wer_delta") or 1.0))
            gate_passed = False
    finally:
        # Always restore original LoRA scaling (alpha=1.0)
        _set_lora_alpha_scale(model, orig_scalings, 1.0)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "max_normal_wer_regress": max_normal_wer_regress,
        "baseline_alpha_0": baseline,
        "sweep_results": sweep_rows,
        "gate_passed": gate_passed,
        "selected_alpha": float(best["alpha"]),
        "selected_metrics": best,
    }
    report_path = out_dir / "wise_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[WiSE-FT Gate] Selected alpha={report['selected_alpha']:.2f} (gate_passed={gate_passed}) -> {report_path}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Clean FP32 CPU Merge, WiSE-FT Soup, FP16 Safetensors & GGML Export
# ---------------------------------------------------------------------------

class LazySafetensorsReader:
    def __init__(self, model_dir: Path):
        self._handles: Dict[Path, Any] = {}
        self._key_to_file: Dict[str, Path] = {}
        single = model_dir / "model.safetensors"
        index = model_dir / "model.safetensors.index.json"
        if single.exists():
            h = safe_open(single, framework="pt", device="cpu")
            self._handles[single] = h
            for k in h.keys():
                self._key_to_file[k] = single
        elif index.exists():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            for k, rel in weight_map.items():
                sp = model_dir / rel
                if sp not in self._handles:
                    self._handles[sp] = safe_open(sp, framework="pt", device="cpu")
                self._key_to_file[k] = sp
        else:
            raise FileNotFoundError(f"No model.safetensors or index.json in {model_dir}")

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._handles[self._key_to_file[key]].get_tensor(key)

    def has_key(self, key: str) -> bool:
        return key in self._key_to_file

    def close(self) -> None:
        self._handles.clear()
        self._key_to_file.clear()


def copy_clean_metadata(meta_src_dir: Path, export_dir: Path) -> List[str]:
    copied: List[str] = []
    for fname in BASE_METADATA_FILES:
        src = meta_src_dir / fname
        if src.exists():
            shutil.copy2(src, export_dir / fname)
            copied.append(fname)
    cfg_path = export_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {meta_src_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["apply_spec_augment"] = False
    cfg["mask_feature_prob"] = 0.0
    cfg["use_cache"] = True
    cfg["torch_dtype"] = "float16"
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return copied


def export_to_ggml(
    hf_dir: Path,
    ggml_out_dir: Path,
    model_stem: str,
    quantize_types: List[str],
    keep_f16: bool,
    convert_script: Path,
    whisper_repo: Path,
    quantize_bin: Path,
) -> Dict[str, str]:
    ggml_out_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix=f".tmp_ggml_{model_stem}_", dir=str(ggml_out_dir)) as tmp_dir:
        tmp_path = Path(tmp_dir)
        cmd = [sys.executable, str(convert_script), str(hf_dir), str(whisper_repo), str(tmp_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"convert-h5-to-ggml.py failed: {res.stderr[-1500:]}")
        raw_bin = tmp_path / "ggml-model.bin"
        f16_path = ggml_out_dir / f"{model_stem}-f16.bin"
        shutil.move(str(raw_bin), str(f16_path))
        exported["f16"] = str(f16_path)

    for qtype in quantize_types:
        q_path = ggml_out_dir / f"{model_stem}-{qtype}.bin"
        res = subprocess.run([str(quantize_bin), str(f16_path), str(q_path), qtype], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"whisper-quantize ({qtype}) failed: {res.stderr[-1500:]}")
        exported[qtype] = str(q_path)

    if quantize_types and not keep_f16:
        f16_path.unlink(missing_ok=True)
        exported.pop("f16", None)
    return exported


def merge_and_export_checkpoint(
    *,
    base_model_dir: Path,
    lora_dir: Path,
    export_dir: Path,
    clean_metadata_dir: Optional[Path] = None,
    post_soup_beta: float = 1.0,
    do_export_ggml: bool = False,
    ggml_out_dir: Optional[Path] = None,
    quantize: str = "",
    keep_f16: bool = True,
    convert_script: Optional[Path] = None,
    whisper_repo: Optional[Path] = None,
    quantize_bin: Optional[Path] = None,
) -> Dict[str, Any]:
    """FP32 CPU merge + exact WiSE-FT soup (`beta * trained + (1 - beta) * base`) + FP16 safetensors."""
    if not (0.0 < post_soup_beta <= 1.0):
        raise ValueError(f"post_soup_beta must be in (0, 1], got {post_soup_beta}")

    t0 = time.time()
    export_dir.mkdir(parents=True, exist_ok=True)
    meta_src = clean_metadata_dir or base_model_dir

    print(f"\n[Export] FP32 CPU merge {lora_dir} -> {base_model_dir} (wise_alpha={post_soup_beta:.4f})...", flush=True)
    base_fp32 = WhisperForConditionalGeneration.from_pretrained(str(base_model_dir), dtype=torch.float32)
    base_embed_orig = base_fp32.model.decoder.embed_tokens.weight.detach().clone()

    peft_m = PeftModel.from_pretrained(base_fp32, str(lora_dir), is_trainable=False)
    merged_fp32 = peft_m.merge_and_unload()

    assert torch.equal(merged_fp32.model.decoder.embed_tokens.weight.detach(), base_embed_orig), (
        "CRITICAL: embed_tokens.weight changed during Whisper-Mode training/merge!"
    )

    sd_fp32 = merged_fp32.state_dict()
    reader = LazySafetensorsReader(base_model_dir) if post_soup_beta < 1.0 else None

    state_f16: Dict[str, torch.Tensor] = {}
    ordered_keys = sorted(sd_fp32.keys(), key=lambda k: (0 if k == "model.decoder.embed_tokens.weight" else 1, k))
    for key in ordered_keys:
        if key == "proj_out.weight" and "model.decoder.embed_tokens.weight" in state_f16:
            state_f16[key] = state_f16["model.decoder.embed_tokens.weight"].clone()
            continue
        t = sd_fp32[key].detach().to(dtype=torch.float32, device="cpu")
        if reader is not None and key != "model.decoder.embed_tokens.weight" and reader.has_key(key):
            t_start = reader.get_tensor(key).to(dtype=torch.float32, device="cpu")
            t = post_soup_beta * t + (1.0 - post_soup_beta) * t_start
            del t_start
        if not torch.isfinite(t).all():
            raise RuntimeError(f"Non-finite values in merged FP32 tensor {key}")
        t16 = t.to(torch.float16).contiguous()
        if not torch.isfinite(t16).all():
            raise RuntimeError(f"Float16 overflow in tensor {key}")
        state_f16[key] = t16

    if reader is not None:
        reader.close()
    del sd_fp32, merged_fp32, peft_m, base_fp32, base_embed_orig
    gc.collect()

    st_out = export_dir / "model.safetensors"
    save_file(state_f16, str(st_out), metadata={"format": "pt"})
    st_mb = st_out.stat().st_size / 1e6
    n_tensors = len(state_f16)
    del state_f16
    gc.collect()

    copied = copy_clean_metadata(meta_src, export_dir)
    ggml_exports: Dict[str, str] = {}
    if do_export_ggml:
        root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
        gdir = ggml_out_dir or (root / "models/ggml" / export_dir.name)
        qtypes = [q.strip() for q in quantize.split(",") if q.strip() and q.strip().lower() != "none"]
        ggml_exports = export_to_ggml(
            hf_dir=export_dir,
            ggml_out_dir=gdir,
            model_stem=f"ggml-{export_dir.name}",
            quantize_types=qtypes,
            keep_f16=keep_f16,
            convert_script=convert_script or (root / "tools/whisper.cpp/models/convert-h5-to-ggml.py"),
            whisper_repo=whisper_repo or (root / "tools/openai-whisper"),
            quantize_bin=quantize_bin or (root / "bin/whisper-quantize"),
        )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_model_dir": str(base_model_dir),
        "lora_dir": str(lora_dir),
        "export_dir": str(export_dir),
        "wise_alpha": post_soup_beta,
        "dtype": "float16",
        "apply_spec_augment": False,
        "embed_tokens_frozen_verified": True,
        "total_tensors": n_tensors,
        "safetensors_mb": round(st_mb, 2),
        "copied_metadata_files": copied,
        "ggml_exports": ggml_exports,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (export_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Training Loop & CLI
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    p = argparse.ArgumentParser(
        description="Tier 2 Whisper-Mode Encoder-Heavy LoRA Trainer with F0-Mask, Paired Distillation & WiSE-FT Safety Gate."
    )
    # Core paths
    p.add_argument("--base-model", required=True, help="Merged Danglish base checkpoint (e.g. turbo_danglish_v2 or lv3_danglish_v2)")
    p.add_argument("--train-manifest", type=str, default=str(root / "data/merged/train_final.jsonl"))
    p.add_argument("--whisper-manifest", type=str, default=str(root / "data/pseudo_whisper/train_pseudo_whisper.jsonl"))
    p.add_argument("--val-manifest", type=str, default=str(root / "data/merged/val_final.jsonl"))
    p.add_argument("--val-eval-manifest", type=str, default=str(root / "data/merged/val_eval_subset.jsonl"))
    p.add_argument("--eval-pseudo-whisper", type=str, default=str(root / "data/eval/eval_pseudo_whisper.jsonl"))
    p.add_argument("--eval-real-whisper-en", type=str, default=str(root / "data/eval/eval_real_whisper_en.jsonl"))
    p.add_argument("--output-dir", type=str, default="", help="Output directory for LoRA checkpoints, logs, and WiSE-FT report")

    # Mixture & Whisper-Mode Acoustic Augmentations
    p.add_argument("--whisper-ratio", type=float, default=0.15, help="Per-epoch pseudo-whisper fraction (default: 0.15 -> 85/15 split)")
    p.add_argument("--f0-mask-prob", type=float, default=0.30, help="Probability of F0-Mask (mel bins 0..12, 0-300 Hz) on normal speech")
    p.add_argument("--f0-mask-bins", type=int, default=13, help="Number of low mel bins to mask for F0-Mask (13 = bins 0..12 inclusive)")
    p.add_argument("--f0-mask-granularity", choices=["sample", "batch"], default="sample")
    p.add_argument("--freq-weighted-specaug", action=argparse.BooleanOptionalAction, default=True, help="Bias SpecAugment freq masks < 1 kHz, protecting > 1 kHz whisper formants")
    p.add_argument("--low-freq-bias", type=float, default=0.75, help="Fraction of frequency masks below 1 kHz (mel bin < 42)")
    p.add_argument("--gain-jitter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gain-jitter-db", type=float, default=4.0, help="Post-AGC ±dB waveform gain jitter (default: 4.0 dB)")

    # Paired Encoder Feature-Distillation Loss
    p.add_argument("--distill-lambda", type=float, default=0.2, help="MSE weight aligning pseudo-whisper encoder features to frozen base normal encoder features (0.0 disables)")

    # Codictate conditioning & timestamps
    p.add_argument("--timestamp-mode", choices=["notimestamps", "mixed", "timestamps"], default="notimestamps")
    p.add_argument("--ts-prob", type=float, default=0.55)
    p.add_argument("--leading-space", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-prompt-tokens", type=int, default=128)

    # Encoder-Heavy LoRA
    p.add_argument("--encoder-lora-r", type=int, default=32)
    p.add_argument("--encoder-lora-alpha", type=int, default=64)
    p.add_argument("--encoder-lora-targets", type=str, default="q_proj,k_proj,v_proj,out_proj")
    p.add_argument("--decoder-lora-r", type=int, default=0, help="0 freezes decoder completely (default); set 8 for light decoder LoRA")
    p.add_argument("--decoder-lora-alpha", type=int, default=16)
    p.add_argument("--decoder-lora-targets", type=str, default="q_proj,k_proj,v_proj,out_proj")
    p.add_argument("--lora-dropout", type=float, default=0.05)

    # Optimization (GB10 BF16 / TF32 / <= 28 GB VRAM)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile-encoder", action=argparse.BooleanOptionalAction, default=False)

    # Eval, logging & workers
    p.add_argument("--eval-steps", type=int, default=250)
    p.add_argument("--log-steps", type=int, default=20)
    p.add_argument("--val-loss-max-samples", type=int, default=400)
    p.add_argument("--eval-max-new-tokens", type=int, default=256)
    p.add_argument("--bidir-val-eval", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every-eval", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume-from-lora", type=str, default="")

    # Automated WiSE-FT Safety Gate & Export
    p.add_argument("--wise-sweep", type=str, default="0.65,0.75,0.85,1.0", help="Comma-separated WiSE-FT alphas to sweep (empty disables sweep)")
    p.add_argument("--max-normal-wer-regress", type=float, default=0.002, help="Max allowed normal WER regression (+0.2%% = 0.002)")
    p.add_argument("--wise-sweep-only", action="store_true", help="Skip training; run WiSE-FT safety-gate sweep on --lora-dir")
    p.add_argument("--export-only", action="store_true", help="Skip training & sweep; CPU-merge --lora-dir with --post-soup-beta")
    p.add_argument("--lora-dir", type=str, default="")
    p.add_argument("--export-dir", type=str, default="")
    p.add_argument("--clean-metadata-from", type=str, default="")
    p.add_argument("--post-soup-beta", type=float, default=1.0, help="Manual alpha when --wise-sweep is empty or --export-only")
    p.add_argument("--export-ggml", action="store_true")
    p.add_argument("--ggml-out-dir", type=str, default="")
    p.add_argument("--quantize", type=str, default="")
    p.add_argument("--no-keep-f16", action="store_true")
    p.add_argument("--convert-script", type=str, default=str(root / "tools/whisper.cpp/models/convert-h5-to-ggml.py"))
    p.add_argument("--whisper-repo", type=str, default=str(root / "tools/openai-whisper"))
    p.add_argument("--quantize-bin", type=str, default=str(root / "bin/whisper-quantize"))
    return p.parse_args(argv)


def _force_eager_ctx():
    """Temporarily bypass torch.compile for dynamic-batch teacher distillation or eval passes."""
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance"):
        return torch.compiler.set_stance("force_eager")
    return contextlib.nullcontext()


def _compute_paired_distill_loss(
    student_enc_hidden: torch.Tensor,
    teacher_enc_hidden: torch.Tensor,
    orig_batch_indices: torch.Tensor,
    valid_enc_frames: torch.Tensor,
) -> torch.Tensor:
    """Valid-frame masked FP32 MSE between pseudo-whisper student encoder and frozen normal teacher encoder."""
    student_pw = student_enc_hidden.index_select(0, orig_batch_indices).float()  # [K, 1500, D]
    teacher_norm = teacher_enc_hidden.detach().float()                           # [K, 1500, D]
    k_lens = valid_enc_frames.index_select(0, orig_batch_indices)                # [K]
    t_steps = student_pw.size(1)
    t_idx = torch.arange(t_steps, device=student_pw.device).unsqueeze(0)         # [1, 1500]
    mask = (t_idx < k_lens.unsqueeze(1)).unsqueeze(-1).float()                   # [K, 1500, 1]
    sq_err = (student_pw - teacher_norm) ** 2
    denom = (mask.sum() * float(student_pw.size(-1))).clamp_min(1.0)
    return (sq_err * mask).sum() / denom


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    seed_everything(args.seed)

    base_model_dir = resolve_model_ref(args.base_model)
    clean_meta_dir = resolve_model_ref(args.clean_metadata_from) if args.clean_metadata_from else base_model_dir

    # Standalone export-only (ZERO GPU VRAM)
    if args.export_only:
        if not args.lora_dir or not args.export_dir:
            raise ValueError("--export-only requires --lora-dir and --export-dir")
        return merge_and_export_checkpoint(
            base_model_dir=base_model_dir,
            lora_dir=Path(args.lora_dir).expanduser().resolve(),
            export_dir=Path(args.export_dir).expanduser().resolve(),
            clean_metadata_dir=clean_meta_dir,
            post_soup_beta=args.post_soup_beta,
            do_export_ggml=args.export_ggml,
            ggml_out_dir=Path(args.ggml_out_dir).expanduser().resolve() if args.ggml_out_dir else None,
            quantize=args.quantize,
            keep_f16=not args.no_keep_f16,
            convert_script=Path(args.convert_script).expanduser(),
            whisper_repo=Path(args.whisper_repo).expanduser(),
            quantize_bin=Path(args.quantize_bin).expanduser(),
        )

    if not args.output_dir:
        raise ValueError("Training / WiSE-FT sweep requires --output-dir")

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    best_lora_dir = out_dir / "best_lora"
    last_lora_dir = out_dir / "last_lora"
    train_log_path = out_dir / "train_log.jsonl"
    metrics_hist_path = out_dir / "metrics_history.jsonl"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = (device.type == "cuda") if args.bf16 is None else bool(args.bf16)
    if use_bf16 and device.type != "cuda":
        use_bf16 = False
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    eval_return_timestamps = args.timestamp_mode != "notimestamps"

    processor = WhisperProcessor.from_pretrained(str(base_model_dir))
    specials = WhisperSpecialTokens.from_tokenizer(processor.tokenizer)

    # Load eval manifests if present
    def _opt_jsonl(p_str: str) -> Optional[List[Dict[str, Any]]]:
        if not p_str:
            return None
        pp = Path(p_str).expanduser()
        if not pp.exists():
            print(f"[Eval] Optional manifest not found, skipping: {pp}", flush=True)
            return None
        rows = load_jsonl(pp)
        print(f"[Eval] Loaded {len(rows)} clips from {pp.name}", flush=True)
        return rows

    val_eval_items = _opt_jsonl(args.val_eval_manifest)
    pseudo_whisper_items = _opt_jsonl(args.eval_pseudo_whisper)
    real_whisper_items = _opt_jsonl(args.eval_real_whisper_en)
    audio_cache: Dict[str, np.ndarray] = {}

    sweep_alphas = [float(x.strip()) for x in args.wise_sweep.split(",") if x.strip()] if args.wise_sweep else []

    # Standalone WiSE-FT safety-gate sweep mode
    if args.wise_sweep_only:
        if not args.lora_dir:
            raise ValueError("--wise-sweep-only requires --lora-dir")
        base_model = WhisperForConditionalGeneration.from_pretrained(str(base_model_dir), dtype=load_dtype)
        model = PeftModel.from_pretrained(base_model, str(Path(args.lora_dir).expanduser().resolve()), is_trainable=False)
        model.to(device)
        report = run_wise_ft_safety_sweep(
            model, processor, specials,
            alphas=sweep_alphas or [0.65, 0.75, 0.85, 1.0],
            max_normal_wer_regress=args.max_normal_wer_regress,
            val_eval_items=val_eval_items,
            pseudo_whisper_items=pseudo_whisper_items,
            real_whisper_items=real_whisper_items,
            audio_cache=audio_cache,
            device=device,
            use_bf16=use_bf16,
            return_timestamps=eval_return_timestamps,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=args.eval_max_new_tokens,
            bidir_danglish_eval=args.bidir_val_eval,
            out_dir=out_dir,
        )
        del model, base_model, audio_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.export_dir:
            report["export"] = merge_and_export_checkpoint(
                base_model_dir=base_model_dir,
                lora_dir=Path(args.lora_dir).expanduser().resolve(),
                export_dir=Path(args.export_dir).expanduser().resolve(),
                clean_metadata_dir=clean_meta_dir,
                post_soup_beta=report["selected_alpha"],
                do_export_ggml=args.export_ggml,
                ggml_out_dir=Path(args.ggml_out_dir).expanduser().resolve() if args.ggml_out_dir else None,
                quantize=args.quantize,
                keep_f16=not args.no_keep_f16,
                convert_script=Path(args.convert_script).expanduser(),
                whisper_repo=Path(args.whisper_repo).expanduser(),
                quantize_bin=Path(args.quantize_bin).expanduser(),
            )
        return report

    # Full Tier 2 Whisper-Mode LoRA training
    base_model = WhisperForConditionalGeneration.from_pretrained(str(base_model_dir), dtype=load_dtype)
    enc_targets = [m.strip() for m in args.encoder_lora_targets.split(",") if m.strip()]
    dec_targets = [m.strip() for m in args.decoder_lora_targets.split(",") if m.strip()]

    model = apply_whisper_mode_lora(
        base_model,
        encoder_lora_r=args.encoder_lora_r,
        encoder_lora_alpha=args.encoder_lora_alpha,
        encoder_lora_targets=enc_targets,
        decoder_lora_r=args.decoder_lora_r,
        decoder_lora_alpha=args.decoder_lora_alpha,
        decoder_lora_targets=dec_targets,
        lora_dropout=args.lora_dropout,
        use_hf_spec_augment=False,  # Replaced by custom F0-Mask + Frequency-Weighted SpecAugment
        gradient_checkpointing=args.gradient_checkpointing,
        resume_from_lora=args.resume_from_lora or None,
    )
    model.to(device)
    if args.compile_encoder and device.type == "cuda":
        print("[Speed] Compiling fixed-shape Whisper encoder in-place via encoder.compile()...", flush=True)
        model.base_model.model.model.encoder.compile()
    model.print_trainable_parameters()

    max_target_pos = int(getattr(model.config, "max_target_positions", 448))
    normal_items = _parse_manifest_items(
        Path(args.train_manifest).expanduser(),
        processor.tokenizer, specials,
        is_pseudo_whisper_default=False,
        max_target_positions=max_target_pos,
        leading_space=args.leading_space,
    )
    whisper_items = _parse_manifest_items(
        Path(args.whisper_manifest).expanduser(),
        processor.tokenizer, specials,
        is_pseudo_whisper_default=True,
        max_target_positions=max_target_pos,
        leading_space=args.leading_space,
    )
    if not normal_items or not whisper_items:
        raise RuntimeError(f"Empty training manifests: normal={len(normal_items)}, whisper={len(whisper_items)}")

    mixture_ds = WhisperModeMixtureDataset(
        normal_items, whisper_items, whisper_ratio=args.whisper_ratio, seed=args.seed
    )
    print(
        f"[Mixture] normal={len(normal_items)} + pseudo_whisper={len(whisper_items)} -> "
        f"epoch_size={len(mixture_ds)} (whisper_ratio={args.whisper_ratio:.2f})",
        flush=True,
    )

    mel_aug = WhisperModeMelAugmenter(
        f0_mask_prob=args.f0_mask_prob,
        f0_mask_bins=args.f0_mask_bins,
        f0_mask_granularity=args.f0_mask_granularity,
        freq_weighted_specaug=args.freq_weighted_specaug,
        low_freq_bias=args.low_freq_bias,
        seed=args.seed,
    )
    train_collator = WhisperModeCollator(
        processor, specials,
        timestamp_mode=args.timestamp_mode,
        ts_prob=args.ts_prob,
        max_target_positions=max_target_pos,
        max_prompt_tokens=args.max_prompt_tokens,
        is_train=True,
        gain_jitter_db=args.gain_jitter_db,
        apply_gain_jitter=args.gain_jitter,
        mel_augmenter=mel_aug,
        load_paired_orig=(args.distill_lambda > 0.0),
        seed=args.seed,
    )

    dl_mp_kwargs: Dict[str, Any] = {}
    if args.num_workers > 0:
        dl_mp_kwargs["multiprocessing_context"] = "spawn"
        dl_mp_kwargs["persistent_workers"] = False  # allows clean mixture_ds.set_epoch() refresh between epochs!
        dl_mp_kwargs["prefetch_factor"] = 4

    def make_train_loader() -> DataLoader:
        return DataLoader(
            mixture_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=train_collator,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            **dl_mp_kwargs,
        )

    val_loader: Optional[DataLoader] = None
    if args.val_manifest and Path(args.val_manifest).expanduser().exists():
        val_items = _parse_manifest_items(
            Path(args.val_manifest).expanduser(),
            processor.tokenizer, specials,
            is_pseudo_whisper_default=False,
            max_target_positions=max_target_pos,
            leading_space=args.leading_space,
            max_samples=args.val_loss_max_samples,
            seed=args.seed,
        )
        if val_items:
            val_collator = WhisperModeCollator(
                processor, specials,
                timestamp_mode=args.timestamp_mode,
                ts_prob=args.ts_prob,
                max_target_positions=max_target_pos,
                max_prompt_tokens=args.max_prompt_tokens,
                is_train=False,
                apply_gain_jitter=False,
                mel_augmenter=None,
                load_paired_orig=False,
                seed=args.seed + 1,
            )
            val_nw = min(args.num_workers, 2)
            v_mp = {"multiprocessing_context": "spawn", "persistent_workers": True} if val_nw > 0 else {}
            val_loader = DataLoader(
                WhisperModeSimpleDataset(val_items),
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=val_nw,
                collate_fn=val_collator,
                pin_memory=(device.type == "cuda"),
                **v_mp,
            )

    steps_per_epoch = max(1, math.ceil(math.ceil(len(mixture_ds) / args.batch_size) / args.grad_accum))
    total_opt_steps = args.max_steps if args.max_steps > 0 else max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    warmup_steps = args.warmup_steps if args.warmup_steps > 0 else int(round(total_opt_steps * args.warmup_ratio))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    try:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=args.lr, weight_decay=args.weight_decay,
            betas=(0.9, 0.98), eps=1e-8, fused=(device.type == "cuda"),
        )
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(
            trainable_params, lr=args.lr, weight_decay=args.weight_decay,
            betas=(0.9, 0.98), eps=1e-8,
        )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    # Save exact training config
    run_cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    run_cfg.update({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "resolved_base_model": str(base_model_dir),
        "normal_train_samples": len(normal_items),
        "whisper_train_samples": len(whisper_items),
        "epoch_mixture_size": len(mixture_ds),
        "total_opt_steps": total_opt_steps,
        "warmup_steps": warmup_steps,
        "bf16_effective": use_bf16,
    })
    (out_dir / "train_config.json").write_text(json.dumps(run_cfg, indent=2) + "\n", encoding="utf-8")

    # Measure step-0 baseline (base model with adapter disabled) so normal-speech drift is tracked live!
    print("[Baseline] Measuring step-0 base checkpoint metrics (adapter disabled)...", flush=True)
    with model.disable_adapter():
        baseline_metrics = evaluate_all_benchmarks(
            model, processor, specials,
            val_loader=val_loader,
            val_eval_items=val_eval_items,
            pseudo_whisper_items=pseudo_whisper_items,
            real_whisper_items=real_whisper_items,
            audio_cache=audio_cache,
            device=device,
            use_bf16=use_bf16,
            return_timestamps=eval_return_timestamps,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=args.eval_max_new_tokens,
            bidir_danglish_eval=args.bidir_val_eval,
        )
    (out_dir / "baseline_metrics.json").write_text(json.dumps(baseline_metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Step 0 Base] da={baseline_metrics.get('pure_da_wer')} | en={baseline_metrics.get('pure_en_wer')} | "
        f"dg(da/en)={baseline_metrics.get('danglish_da_wer')}/{baseline_metrics.get('danglish_en_wer')} | "
        f"pw_wer={baseline_metrics.get('pseudo_whisper_wer')} (ap3={baseline_metrics.get('pw_airpods_pro3_wer')}/mic={baseline_metrics.get('pw_clean_mic_wer')}) | "
        f"real_w_en={baseline_metrics.get('real_whisper_en_wer')}",
        flush=True,
    )

    best_score = float("inf")
    best_metrics: Dict[str, Any] = {}
    global_step = 0
    micro_step = 0
    accum_ce = 0.0
    accum_distill = 0.0
    accum_total = 0.0
    t_start = time.time()
    t_last_log = t_start
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    def run_eval_and_checkpoint(step: int, epoch_f: float) -> Dict[str, Any]:
        nonlocal best_score, best_metrics
        t_ev = time.time()
        ev = evaluate_all_benchmarks(
            model, processor, specials,
            val_loader=val_loader,
            val_eval_items=val_eval_items,
            pseudo_whisper_items=pseudo_whisper_items,
            real_whisper_items=real_whisper_items,
            audio_cache=audio_cache,
            device=device,
            use_bf16=use_bf16,
            return_timestamps=eval_return_timestamps,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=args.eval_max_new_tokens,
            bidir_danglish_eval=args.bidir_val_eval,
            baseline_metrics=baseline_metrics,
            max_normal_wer_regress=args.max_normal_wer_regress,
        )
        ev["step"] = step
        ev["epoch"] = round(epoch_f, 4)
        ev["eval_seconds"] = round(time.time() - t_ev, 2)
        if device.type == "cuda":
            ev["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

        score = float(ev["selection_score"])
        improved = score < best_score
        ev["is_best"] = improved
        if improved:
            best_score = score
            best_metrics = dict(ev)
            model.save_pretrained(str(best_lora_dir))
            (out_dir / "best_metrics.json").write_text(json.dumps(best_metrics, indent=2) + "\n", encoding="utf-8")
        if args.save_every_eval:
            model.save_pretrained(str(out_dir / f"lora_step_{step:06d}"))

        with metrics_hist_path.open("a", encoding="utf-8") as fm:
            fm.write(json.dumps(ev, ensure_ascii=False) + "\n")

        print(
            f"[Eval step={step}/{total_opt_steps}] score={score:.4f} {'*BEST*' if improved else ''} | "
            f"gate={'PASS' if ev.get('passes_normal_safety_gate') else 'WARN'} (max_d={ev.get('max_normal_wer_delta')}) | "
            f"da={ev.get('pure_da_wer')} | en={ev.get('pure_en_wer')} | "
            f"dg={ev.get('danglish_da_wer')}/{ev.get('danglish_en_wer')} | "
            f"pw={ev.get('pseudo_whisper_wer')} (ap3={ev.get('pw_airpods_pro3_wer')}/mic={ev.get('pw_clean_mic_wer')}) | "
            f"real_w_en={ev.get('real_whisper_en_wer')} ({ev['eval_seconds']}s)",
            flush=True,
        )
        return ev

    # Training loop
    model.train()
    optimizer.zero_grad(set_to_none=True)
    num_full_epochs = max(1, math.ceil(args.epochs if args.max_steps == 0 else total_opt_steps / steps_per_epoch))
    encoder_mod = model.base_model.model.model.encoder

    for epoch in range(num_full_epochs):
        mixture_ds.set_epoch(epoch)
        train_loader = make_train_loader()
        for batch_idx, batch in enumerate(train_loader):
            feats = batch["input_features"].to(device=device, non_blocking=(device.type == "cuda"))
            dec_in = batch["decoder_input_ids"].to(device=device, non_blocking=(device.type == "cuda"))
            dec_mask = batch["decoder_attention_mask"].to(device=device, non_blocking=(device.type == "cuda"))
            lbls = batch["labels"].to(device=device, non_blocking=(device.type == "cuda"))
            orig_feats = batch["orig_input_features"]
            orig_idx = batch["orig_batch_indices"]
            valid_enc = batch["valid_enc_frames"].to(device=device, non_blocking=(device.type == "cuda"))

            use_distill = bool(args.distill_lambda > 0.0 and orig_feats is not None and orig_idx.numel() > 0)
            partial_bs = (feats.size(0) != args.batch_size)
            enc_ctx = _force_eager_ctx() if partial_bs else contextlib.nullcontext()

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                with enc_ctx:
                    enc_out = encoder_mod(input_features=feats)
                out = model(
                    encoder_outputs=BaseModelOutput(last_hidden_state=enc_out.last_hidden_state),
                    decoder_input_ids=dec_in,
                    decoder_attention_mask=dec_mask,
                    labels=lbls,
                )
                ce_loss = out.loss
                if use_distill:
                    orig_feats_dev = orig_feats.to(device=device, non_blocking=(device.type == "cuda"))
                    orig_idx_dev = orig_idx.to(device=device, non_blocking=(device.type == "cuda"))
                    with torch.no_grad(), model.disable_adapter(), _force_eager_ctx():
                        teacher_hidden = encoder_mod(input_features=orig_feats_dev).last_hidden_state
                    distill_loss = _compute_paired_distill_loss(
                        enc_out.last_hidden_state, teacher_hidden, orig_idx_dev, valid_enc
                    )
                    total_loss = ce_loss + float(args.distill_lambda) * distill_loss
                else:
                    distill_loss = torch.zeros((), device=device)
                    total_loss = ce_loss

                loss_scaled = total_loss / float(args.grad_accum)

            loss_scaled.backward()
            accum_ce += float(ce_loss.item()) / float(args.grad_accum)
            accum_distill += float(distill_loss.item()) / float(args.grad_accum)
            accum_total += float(loss_scaled.item())
            micro_step += 1

            is_boundary = (micro_step % args.grad_accum == 0) or (
                batch_idx + 1 == len(train_loader) and epoch + 1 == num_full_epochs
            )
            if is_boundary:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                step_ce, step_distill, step_tot = accum_ce, accum_distill, accum_total
                accum_ce = accum_distill = accum_total = 0.0
                epoch_f = epoch + (batch_idx + 1) / float(len(train_loader))

                if global_step == 1 or global_step % args.log_steps == 0 or global_step == total_opt_steps:
                    now = time.time()
                    lr_now = float(scheduler.get_last_lr()[0])
                    log_rec: Dict[str, Any] = {
                        "step": global_step,
                        "epoch": round(epoch_f, 4),
                        "loss": round(step_tot, 6),
                        "ce_loss": round(step_ce, 6),
                        "distill_loss": round(step_distill, 6),
                        "grad_norm": round(grad_norm, 4),
                        "lr": lr_now,
                        "elapsed_s": round(now - t_start, 2),
                    }
                    if device.type == "cuda":
                        log_rec["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
                    t_last_log = now
                    with train_log_path.open("a", encoding="utf-8") as fl:
                        fl.write(json.dumps(log_rec) + "\n")
                    print(
                        f"[Step {global_step:5d}/{total_opt_steps}] ep={epoch_f:.2f} | tot={step_tot:.4f} "
                        f"(ce={step_ce:.4f}, dist={step_distill:.4f}) | gn={grad_norm:.3f} | lr={lr_now:.2e}"
                        + (f" | peak_vram={log_rec.get('vram_peak_gb')}GB" if device.type == "cuda" else ""),
                        flush=True,
                    )

                if args.eval_steps > 0 and global_step % args.eval_steps == 0 and global_step < total_opt_steps:
                    run_eval_and_checkpoint(global_step, epoch_f)

                if global_step >= total_opt_steps:
                    break
        if global_step >= total_opt_steps:
            break

    model.save_pretrained(str(last_lora_dir))
    final_eval = run_eval_and_checkpoint(global_step, args.epochs if args.max_steps == 0 else global_step / steps_per_epoch)
    if not best_lora_dir.exists():
        model.save_pretrained(str(best_lora_dir))

    # Reload best_lora for Automated WiSE-FT Safety Gate Sweep
    selected_alpha = args.post_soup_beta
    wise_report: Optional[Dict[str, Any]] = None
    if sweep_alphas:
        del optimizer, scheduler, model, base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        base_for_sweep = WhisperForConditionalGeneration.from_pretrained(str(base_model_dir), dtype=load_dtype)
        peft_best = PeftModel.from_pretrained(base_for_sweep, str(best_lora_dir), is_trainable=False)
        peft_best.to(device)
        wise_report = run_wise_ft_safety_sweep(
            peft_best, processor, specials,
            alphas=sweep_alphas,
            max_normal_wer_regress=args.max_normal_wer_regress,
            val_eval_items=val_eval_items,
            pseudo_whisper_items=pseudo_whisper_items,
            real_whisper_items=real_whisper_items,
            audio_cache=audio_cache,
            device=device,
            use_bf16=use_bf16,
            return_timestamps=eval_return_timestamps,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=args.eval_max_new_tokens,
            bidir_danglish_eval=args.bidir_val_eval,
            out_dir=out_dir,
        )
        selected_alpha = float(wise_report["selected_alpha"])
        del peft_best, base_for_sweep
    else:
        del optimizer, scheduler, model, base_model

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else 0.0
    del audio_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_summary: Dict[str, Any] = {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "total_opt_steps": global_step,
        "wall_seconds": round(time.time() - t_start, 2),
        "peak_vram_gb": peak_vram_gb,
        "best_lora_dir": str(best_lora_dir),
        "last_lora_dir": str(last_lora_dir),
        "baseline_metrics": baseline_metrics,
        "best_metrics": best_metrics,
        "final_eval": final_eval,
        "wise_sweep_report": wise_report,
        "selected_wise_alpha": selected_alpha,
    }

    if args.export_dir:
        train_summary["export"] = merge_and_export_checkpoint(
            base_model_dir=base_model_dir,
            lora_dir=best_lora_dir,
            export_dir=Path(args.export_dir).expanduser().resolve(),
            clean_metadata_dir=clean_meta_dir,
            post_soup_beta=selected_alpha,
            do_export_ggml=args.export_ggml,
            ggml_out_dir=Path(args.ggml_out_dir).expanduser().resolve() if args.ggml_out_dir else None,
            quantize=args.quantize,
            keep_f16=not args.no_keep_f16,
            convert_script=Path(args.convert_script).expanduser(),
            whisper_repo=Path(args.whisper_repo).expanduser(),
            quantize_bin=Path(args.quantize_bin).expanduser(),
        )

    (out_dir / "train_summary.json").write_text(json.dumps(train_summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Tier 2 Whisper-Mode LoRA finished in {train_summary['wall_seconds']}s | selected_alpha={selected_alpha:.2f}", flush=True)
    return train_summary


if __name__ == "__main__":
    main()
