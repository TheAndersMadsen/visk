#!/usr/bin/env python3
"""
Production BF16 Whisper Danglish LoRA Fine-Tuning, Evaluation, Merge & GGML Export Pipeline.

Designed for NVIDIA GB10 unified memory (<= 28 GB peak VRAM for Whisper Large V3,
<= 14 GB for Whisper Large V3 Turbo) and 100% CPU-testable with `CUDA_VISIBLE_DEVICES=""`.

Key Guarantees:
  1. Frozen `embed_tokens` & `proj_out` throughout training (bit-identical verification at export!),
     preserving calibrated `<|en|>`, `<|da|>`, `<|nospeech|>`, and timestamp embeddings.
  2. High-rank LoRA (`r=64, alpha=128, dropout=0.05`) on encoder + decoder attention & MLP
     (`q_proj, k_proj, v_proj, out_proj, fc1, fc2`) + light SpecAugment (reset to `false` on export!).
  3. EXACT Prompt-Aware & Timestamp-Aware Collator (`transformers 5.27.1` verified):
     - Constructs BOTH `decoder_input_ids` AND `labels` AND `decoder_attention_mask` explicitly
       so `WhisperForConditionalGeneration.forward` NEVER runs `shift_tokens_right(labels)` over
       `-100`-masked `<|startofprev|>` prompt or prefix positions!
     - Supports `--timestamp-mode notimestamps` (Large V3 `nt-vad`) and `--timestamp-mode mixed`
       with `--ts-prob 0.55` (Turbo `timestamps`).
     - Prepends Whisper's BPE leading space (`" " + text`) by default so first tokens match OpenAI
       Whisper & `whisper.cpp` multi-segment concatenation cleanly.
  4. Mid-training evaluation every `--eval-steps`: validation loss + greedy generation on
     `val_eval_subset.jsonl` tracking Pure DA WER, Pure/Accented EN WER, Real/Synth Danglish WER,
     ETPR (exact & relaxed), prompt-echo rate, and repetition-loop rate; saves `best_lora/`.
  5. Standalone or post-training FP32 `merge_and_unload()`, optional post-training WiSE-FT weight
     soup (`--post-soup-beta`, e.g. `0.85`), clean FP16 safetensors + OpenAI metadata export,
     and optional GGML conversion (`f16` -> `q8_0`, `q5_0`).
"""

from __future__ import annotations

import argparse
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

SAMPLE_RATE = 16_000
MAX_CLIP_SAMPLES = 30 * SAMPLE_RATE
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

# EXACT Codictate production dictation prompts (matched 1:1 to eval_hf_gpu.py & assemble_dataset.py)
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
# Metrics (matched 1:1 to eval_hf_gpu.py / eval_codictate_mac.py)
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Danish-safe ASR normalization: NFC, lowercase, preserves æ/ø/å and internal apostrophes."""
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


def compute_etpr(hyp: str, english_terms: Sequence[str]) -> Dict[str, Any]:
    if not english_terms:
        return {
            "total_terms": 0,
            "matched_exact": 0,
            "matched_relaxed": 0,
            "etpr_exact": None,
            "etpr_relaxed": None,
        }
    hyp_norm = normalize_text(hyp)
    hyp_tokens = hyp_norm.split()
    hyp_joined = "".join(hyp_tokens)
    used_exact = [False] * len(hyp_tokens)
    matched_exact = 0
    matched_relaxed = 0
    norm_terms = [normalize_text(str(t)) for t in english_terms if normalize_text(str(t))]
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
        "etpr_exact": (matched_exact / total) if total else None,
        "etpr_relaxed": (matched_relaxed / total) if total else None,
    }


def auto_extract_danish_terms(ref_text: str, english_terms: Optional[Sequence[str]] = None) -> List[str]:
    """Extract unambiguous Danish tokens (æ/ø/å or unambiguous Danish lexicon) for DTPR."""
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


def compute_dtpr(hyp: str, danish_terms: Sequence[str]) -> Dict[str, Any]:
    """Compute Danish-Term Preservation Rate (exact and compound-tolerant) — symmetric counterpart to ETPR."""
    if not danish_terms:
        return {
            "total_terms": 0,
            "matched_exact": 0,
            "matched_relaxed": 0,
            "dtpr_exact": None,
            "dtpr_relaxed": None,
        }
    hyp_norm = normalize_text(hyp)
    hyp_tokens = hyp_norm.split()
    hyp_joined = "".join(hyp_tokens)
    used_exact = [False] * len(hyp_tokens)
    matched_exact = 0
    matched_relaxed = 0
    norm_terms = [normalize_text(str(t)) for t in danish_terms if normalize_text(str(t))]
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
        "dtpr_exact": (matched_exact / total) if total else None,
        "dtpr_relaxed": (matched_relaxed / total) if total else None,
    }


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


# ---------------------------------------------------------------------------
# Special Token Lookup & Exact Prompt/Timestamp-Aware Collator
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


class WhisperDanglishDataset(Dataset):
    """Manifest-backed dataset with upfront sanity filtering for Whisper max_target_positions."""

    def __init__(
        self,
        manifest_path: Path,
        tokenizer: Any,
        specials: WhisperSpecialTokens,
        *,
        max_target_positions: int = 448,
        leading_space: bool = True,
        max_samples: int = 0,
        seed: int = 42,
    ):
        raw_rows = load_jsonl(manifest_path)
        if max_samples > 0 and len(raw_rows) > max_samples:
            rng = random.Random(seed)
            indices = list(range(len(raw_rows)))
            rng.shuffle(indices)
            raw_rows = [raw_rows[i] for i in sorted(indices[:max_samples])]

        self.items: List[Dict[str, Any]] = []
        dropped = Counter()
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

            # Worst-case unprompted length (timestamps mode): [sot, lang, transcribe, ts_0, *text_toks, ts_end, eot] -> len-1 = len(text_toks) + 5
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
                p_raw = []
                p_sp = []
            self.items.append({
                "clip_id": str(r.get("clip_id") or r.get("id") or f"clip_{idx:06d}"),
                "sample_id": str(r.get("sample_id") or r.get("clip_id") or f"clip_{idx:06d}"),
                "audio_path": str(audio_path),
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
                "english_terms": list(r.get("english_terms") or []),
            })

        self.dropped_summary = dict(dropped)
        if dropped:
            print(
                f"[Dataset] {manifest_path.name}: kept={len(self.items)} / {len(raw_rows)} | dropped={dict(dropped)}",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


class WhisperDanglishCollator:
    """
    Exact Whisper prompt-aware & timestamp-aware collator.

    Constructs `decoder_input_ids`, `decoder_attention_mask`, and `labels` EXPLICITLY so that
    `WhisperForConditionalGeneration.forward` NEVER calls `shift_tokens_right(labels)` over
    `-100`-masked prefix tokens:

      notimestamps:
        prefix = ([startofprev, *prompt_toks] if prompt) + [sot, lang, transcribe, notimestamps]
        target = [*text_toks, eot]

      timestamps:
        prefix = ([startofprev, *prompt_toks] if prompt) + [sot, lang, transcribe]
        target = [ts_0, *text_toks, ts_end, eot]

      full_seq          = prefix + target
      decoder_input_ids = full_seq[:-1]
      labels            = [-100] * (len(prefix) - 1) + target

    Invariant: for every position `t`, `decoder_input_ids[t]` attends causally to `0..t` and
    directly predicts `labels[t]`, with loss masked (`-100`) on all prefix predictions and padding!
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
        gain_jitter_min: float = 0.7,
        gain_jitter_max: float = 1.3,
        apply_gain_jitter: bool = True,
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
        self.gain_jitter_min = float(gain_jitter_min)
        self.gain_jitter_max = float(gain_jitter_max)
        self.apply_gain_jitter = bool(apply_gain_jitter and is_train)
        self.seed = int(seed)
        self._rng = random.Random(seed)

    def _encode_prompt(self, item: Dict[str, Any]) -> List[int]:
        prompt_text = item.get("prompt_text", "")
        if not prompt_text:
            return []
        # Match BOTH whisper.cpp raw tokenization (70% train) and HF get_prompt_ids leading space (30% train)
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
        *,
        force_timestamps: Optional[bool] = None,
    ) -> Tuple[List[int], List[int], bool]:
        """Build exact `(decoder_input_ids, labels, used_timestamps)` for a single item."""
        if force_timestamps is not None:
            use_ts = force_timestamps
        elif self.timestamp_mode == "notimestamps":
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
            # Silence / non-speech grounding: teaches Whisper to emit empty transcript & NEVER echo DICTATION_PROMPT
            # without touching suppressed <|nospeech|> decoding semantics!
            if use_ts:
                base_prefix = [self.specials.sot_id, lang_id, self.specials.transcribe_id]
                target = [self.specials.notimestamps_id, self.specials.eot_id]
            else:
                base_prefix = [
                    self.specials.sot_id,
                    lang_id,
                    self.specials.transcribe_id,
                    self.specials.notimestamps_id,
                ]
                target = [self.specials.eot_id]
        elif use_ts:
            ts_end_id = self.specials.timestamp_id(actual_duration_s)
            base_prefix = [self.specials.sot_id, lang_id, self.specials.transcribe_id]
            target = [self.specials.ts_0_id, *text_toks, ts_end_id, self.specials.eot_id]
        else:
            base_prefix = [
                self.specials.sot_id,
                lang_id,
                self.specials.transcribe_id,
                self.specials.notimestamps_id,
            ]
            target = [*text_toks, self.specials.eot_id]

        prompt_toks = self._encode_prompt(item)
        # Ensure `len(prefix) + len(target) - 1 <= max_target_positions`
        budget_for_prompt = self.max_target_positions - (len(base_prefix) + len(target) - 1)
        if prompt_toks and budget_for_prompt >= 2:
            # 1 token reserved for <|startofprev|>
            max_p = budget_for_prompt - 1
            if len(prompt_toks) > max_p:
                prompt_toks = prompt_toks[-max_p:]
            prefix = [self.specials.startofprev_id, *prompt_toks, *base_prefix]
        else:
            prefix = base_prefix

        full_seq = prefix + target
        dec_in = full_seq[:-1]
        labels = [-100] * (len(prefix) - 1) + target

        assert len(dec_in) == len(labels), f"Length mismatch: dec_in={len(dec_in)} vs labels={len(labels)}"
        assert len(dec_in) <= self.max_target_positions, f"Exceeded max_target_positions: {len(dec_in)}"
        return dec_in, labels, use_ts

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        waves: List[np.ndarray] = []
        dec_in_list: List[List[int]] = []
        labels_list: List[List[int]] = []

        for item in batch:
            wav = load_audio_16k(item["audio_path"])
            actual_dur = min(max(len(wav) / float(SAMPLE_RATE), 0.02), 30.0) if len(wav) > 0 else float(item["duration_s"])

            if self.apply_gain_jitter and len(wav) > 0 and not item.get("is_silence", False):
                scale = self._rng.uniform(self.gain_jitter_min, self.gain_jitter_max)
                peak = float(np.max(np.abs(wav)))
                if peak > 0.0 and peak * scale > 0.99:
                    scale = 0.99 / peak
                wav = (wav * scale).astype(np.float32, copy=False)

            dec_in, lbl, _ = self.build_token_pair(item, actual_dur)
            waves.append(wav)
            dec_in_list.append(dec_in)
            labels_list.append(lbl)

        fe_out = self.feature_extractor(
            waves,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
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

        return {
            "input_features": fe_out.input_features,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
        }


# ---------------------------------------------------------------------------
# Model & LoRA Setup
# ---------------------------------------------------------------------------

def resolve_model_ref(model_ref: str) -> Path:
    p = Path(model_ref).expanduser()
    if p.exists() and p.is_dir():
        return p.resolve()
    try:
        return Path(snapshot_download(repo_id=model_ref, local_files_only=True, ignore_patterns=WHISPER_IGNORE_PATTERNS))
    except Exception:
        return Path(snapshot_download(repo_id=model_ref, local_files_only=False, ignore_patterns=WHISPER_IGNORE_PATTERNS))


def apply_whisper_lora(
    model: WhisperForConditionalGeneration,
    *,
    lora_r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"),
    spec_augment: bool = True,
    mask_time_prob: float = 0.05,
    mask_feature_prob: float = 0.04,
    gradient_checkpointing: bool = True,
    resume_from_lora: Optional[str] = None,
) -> PeftModel:
    """Configure SpecAugment, gradient checkpointing, high-rank LoRA, and strictly frozen embeddings."""
    model.config.use_cache = False
    if spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = float(mask_time_prob)
        model.config.mask_time_length = 10
        model.config.mask_time_min_masks = 2
        model.config.mask_feature_prob = float(mask_feature_prob)
        model.config.mask_feature_length = 10
        model.config.mask_feature_min_masks = 0
    else:
        model.config.apply_spec_augment = False

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if resume_from_lora:
        peft_model = PeftModel.from_pretrained(model, str(Path(resume_from_lora).expanduser()), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=list(target_modules),
            bias="none",
        )
        peft_model = get_peft_model(model, lora_cfg)

    # Hard guarantee: embed_tokens and proj_out remain 100% frozen!
    for name, param in peft_model.named_parameters():
        if "embed_tokens" in name or "proj_out" in name:
            param.requires_grad = False

    emb_p = peft_model.base_model.model.model.decoder.embed_tokens.weight
    proj_p = peft_model.base_model.model.proj_out.weight
    assert not emb_p.requires_grad, "CRITICAL: embed_tokens.weight MUST remain frozen!"
    assert not proj_p.requires_grad, "CRITICAL: proj_out.weight MUST remain frozen!"

    return peft_model


# ---------------------------------------------------------------------------
# Mid-Training Evaluation (Val Loss + Greedy WER / CER / ETPR / Prompt-Echo)
# ---------------------------------------------------------------------------

def compute_composite_score(metrics: Dict[str, Any]) -> float:
    """
    Balanced Bidirectional Danglish composite validation score (LOWER IS BETTER):
      - 0.20 * danglish_da_wer       (forced <|da|> on Danglish)
      - 0.15 * danglish_en_wer       (forced <|en|> on Danglish — catches Danish->English translation!)
      - 0.20 * pure_da_wer
      - 0.15 * pure_en_wer
      - 0.15 * (1.0 - danglish_etpr_exact)  (English-Term Preservation Rate)
      - 0.15 * (1.0 - danglish_dtpr_exact)  (Danish-Term Preservation Rate)
      + 0.50 * prompt_echo_rate + 0.50 * loop_rate
    Renormalizes weights cleanly over present metrics; falls back to val_loss if no eval subset.
    """
    components: List[Tuple[float, float]] = []
    if metrics.get("danglish_da_wer") is not None:
        components.append((0.20, float(metrics["danglish_da_wer"])))
    elif metrics.get("danglish_all_wer") is not None:
        components.append((0.20, float(metrics["danglish_all_wer"])))
    if metrics.get("danglish_en_wer") is not None:
        components.append((0.15, float(metrics["danglish_en_wer"])))
    if metrics.get("pure_da_wer") is not None:
        components.append((0.20, float(metrics["pure_da_wer"])))
    if metrics.get("pure_en_wer") is not None:
        components.append((0.15, float(metrics["pure_en_wer"])))
    if metrics.get("danglish_etpr_exact") is not None:
        components.append((0.15, 1.0 - float(metrics["danglish_etpr_exact"])))
    if metrics.get("danglish_dtpr_exact") is not None:
        components.append((0.15, 1.0 - float(metrics["danglish_dtpr_exact"])))

    if not components:
        return float(metrics.get("val_loss", float("inf")))

    w_sum = sum(w for w, _ in components)
    score = sum((w / w_sum) * v for w, v in components)
    score += 0.50 * float(metrics.get("prompt_echo_rate") or 0.0)
    score += 0.50 * float(metrics.get("loop_rate") or 0.0)
    return round(score, 6)


def _is_danglish_bucket(item: Dict[str, Any]) -> bool:
    if item.get("is_danglish") is True:
        return True
    b = str(item.get("bucket") or "").lower()
    return "danglish" in b or "codeswitch" in b


def _is_en_to_da_item(item: Dict[str, Any], da_terms: Sequence[str]) -> bool:
    if item.get("is_en_to_da") is True:
        return True
    cat = str(item.get("category") or item.get("cat") or "").lower()
    if "en_to_da" in cat or "en_lead" in cat or "english_lead" in cat:
        return True
    return bool(item.get("english_leading") is True and len(da_terms) >= 1)


def evaluate_validation(
    model: PeftModel,
    processor: WhisperProcessor,
    specials: WhisperSpecialTokens,
    *,
    val_loader: Optional[DataLoader],
    val_eval_items: Optional[List[Dict[str, Any]]],
    val_audio_cache: Dict[str, np.ndarray],
    device: torch.device,
    use_bf16: bool,
    return_timestamps: bool,
    eval_batch_size: int,
    eval_max_new_tokens: int,
    bidir_danglish_eval: bool = True,
    pred_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Run validation loss and greedy generation metrics (Pure DA, Pure EN, and Bidirectional
    `<|da|>` + `<|en|>` forced decoding on Danglish clips tracking WER, CER, ETPR, DTPR,
    `en_to_da` survival, prompt-echo, and repetition loops).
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

    results: Dict[str, Any] = {}
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    try:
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
            results["val_loss_tokens"] = total_tokens

        # 2. Greedy generation on val_eval_subset.jsonl with Codictate dictation prompts
        #    Pure DA -> forced <|da|>, Pure EN -> forced <|en|>,
        #    Danglish -> BOTH forced <|da|> AND forced <|en|> when bidir_danglish_eval=True!
        if val_eval_items:
            prompt_tensors = {
                lang: processor.get_prompt_ids(ptxt, return_tensors="pt").to(device)
                for lang, ptxt in DICTATION_PROMPT.items()
            }
            eval_jobs_by_lang: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for it in val_eval_items:
                is_dg = _is_danglish_bucket(it)
                if is_dg and bidir_danglish_eval:
                    eval_jobs_by_lang["da"].append(it)
                    eval_jobs_by_lang["en"].append(it)
                else:
                    lang = str(it.get("whisper_lang") or it.get("expected_lang") or "da").lower()
                    if lang not in ("da", "en"):
                        lang = "da"
                    eval_jobs_by_lang[lang].append(it)

            records: List[Dict[str, Any]] = []
            for lang, lang_items in sorted(eval_jobs_by_lang.items()):
                prompt_txt = DICTATION_PROMPT[lang]
                prompt_ids = prompt_tensors[lang]
                for start in range(0, len(lang_items), eval_batch_size):
                    sub = lang_items[start : start + eval_batch_size]
                    waves = []
                    for it in sub:
                        ap = it["audio_path"]
                        if ap not in val_audio_cache:
                            val_audio_cache[ap] = load_audio_16k(ap)
                        waves.append(val_audio_cache[ap])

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
                    hyps = processor.tokenizer.batch_decode(
                        cleaned,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    for it, hyp in zip(sub, hyps):
                        hyp_s = hyp.strip()
                        is_dg = _is_danglish_bucket(it)
                        en_terms = list(it.get("english_terms") or [])
                        da_terms = list(it.get("danish_terms") or [])
                        if is_dg and not da_terms:
                            da_terms = auto_extract_danish_terms(it["text"], en_terms)
                        wc = compute_wer_cer(it["text"], hyp_s)
                        et = compute_etpr(hyp_s, en_terms) if is_dg else {"total_terms": 0, "matched_exact": 0, "matched_relaxed": 0, "etpr_exact": None, "etpr_relaxed": None}
                        dt = compute_dtpr(hyp_s, da_terms) if is_dg else {"total_terms": 0, "matched_exact": 0, "matched_relaxed": 0, "dtpr_exact": None, "dtpr_relaxed": None}
                        fl = detect_hallucination_flags(it["text"], hyp_s, prompt_txt)
                        records.append({
                            "clip_id": it["clip_id"],
                            "bucket": it.get("bucket", "unknown"),
                            "category": it.get("category"),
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

            if pred_out_path is not None:
                pred_out_path.parent.mkdir(parents=True, exist_ok=True)
                with pred_out_path.open("w", encoding="utf-8") as fp:
                    for rec in records:
                        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

            def agg_wer_cer(recs: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
                if not recs:
                    return None, None
                we = sum(r["wer_cer"]["word_edits"] for r in recs)
                rw = sum(r["wer_cer"]["ref_words"] for r in recs)
                ce = sum(r["wer_cer"]["char_edits"] for r in recs)
                rc = sum(r["wer_cer"]["ref_chars"] for r in recs)
                return (
                    round(we / rw, 5) if rw else 0.0,
                    round(ce / rc, 5) if rc else 0.0,
                )

            def agg_term_rate(recs: List[Dict[str, Any]], key: str) -> Tuple[Optional[float], Optional[float], int]:
                tot = sum(r[key]["total_terms"] for r in recs)
                me = sum(r[key]["matched_exact"] for r in recs)
                mr = sum(r[key]["matched_relaxed"] for r in recs)
                return (
                    round(me / tot, 5) if tot else None,
                    round(mr / tot, 5) if tot else None,
                    tot,
                )

            da_recs = [r for r in records if not r["is_danglish"] and r["bucket"] in ("pure_da", "podcast_da")]
            en_recs = [r for r in records if not r["is_danglish"] and r["bucket"] == "pure_en"]
            dg_all = [r for r in records if r["is_danglish"]]
            dg_da = [r for r in dg_all if r["forced_lang"] == "da"]
            dg_en = [r for r in dg_all if r["forced_lang"] == "en"]
            dg_real = [r for r in dg_all if r["bucket"] == "podcast_danglish"]
            dg_synth = [r for r in dg_all if r["bucket"] == "synth_danglish"]
            en2da_da = [r for r in dg_da if r["is_en_to_da"]]
            en2da_en = [r for r in dg_en if r["is_en_to_da"]]

            da_wer, da_cer = agg_wer_cer(da_recs)
            en_wer, en_cer = agg_wer_cer(en_recs)
            dg_da_wer, dg_da_cer = agg_wer_cer(dg_da)
            dg_en_wer, dg_en_cer = agg_wer_cer(dg_en)
            dg_real_wer, _ = agg_wer_cer(dg_real)
            dg_synth_wer, _ = agg_wer_cer(dg_synth)
            dg_all_wer, dg_all_cer = agg_wer_cer(dg_all)

            etpr_all_ex, etpr_all_rel, tot_en_terms = agg_term_rate(dg_all, "etpr")
            etpr_da_ex, _, _ = agg_term_rate(dg_da, "etpr")
            etpr_en_ex, _, _ = agg_term_rate(dg_en, "etpr")

            dtpr_all_ex, dtpr_all_rel, tot_da_terms = agg_term_rate(dg_all, "dtpr")
            dtpr_da_ex, _, _ = agg_term_rate(dg_da, "dtpr")
            dtpr_en_ex, _, _ = agg_term_rate(dg_en, "dtpr")

            en2da_en_wer, _ = agg_wer_cer(en2da_en)
            en2da_en_dtpr_ex, _, _ = agg_term_rate(en2da_en, "dtpr")
            en2da_da_wer, _ = agg_wer_cer(en2da_da)
            en2da_da_etpr_ex, _, _ = agg_term_rate(en2da_da, "etpr")

            sym_gap = (
                round(abs(dg_da_wer - dg_en_wer), 5)
                if (dg_da_wer is not None and dg_en_wer is not None)
                else None
            )

            n_all = max(len(records), 1)
            results.update({
                "val_eval_n_decodes": len(records),
                "bidir_danglish_eval": bidir_danglish_eval,
                "pure_da_wer": da_wer,
                "pure_da_cer": da_cer,
                "pure_en_wer": en_wer,
                "pure_en_cer": en_cer,
                "danglish_da_wer": dg_da_wer,
                "danglish_da_cer": dg_da_cer,
                "danglish_en_wer": dg_en_wer,
                "danglish_en_cer": dg_en_cer,
                "danglish_sym_gap_wer": sym_gap,
                "danglish_real_wer": dg_real_wer,
                "danglish_synth_wer": dg_synth_wer,
                "danglish_all_wer": dg_all_wer,
                "danglish_all_cer": dg_all_cer,
                "danglish_etpr_exact": etpr_all_ex,
                "danglish_etpr_relaxed": etpr_all_rel,
                "danglish_da_etpr_exact": etpr_da_ex,
                "danglish_en_etpr_exact": etpr_en_ex,
                "danglish_total_en_terms": tot_en_terms,
                "danglish_dtpr_exact": dtpr_all_ex,
                "danglish_dtpr_relaxed": dtpr_all_rel,
                "danglish_da_dtpr_exact": dtpr_da_ex,
                "danglish_en_dtpr_exact": dtpr_en_ex,
                "danglish_total_da_terms": tot_da_terms,
                "en_to_da_en_wer": en2da_en_wer,
                "en_to_da_en_dtpr_exact": en2da_en_dtpr_ex,
                "en_to_da_da_wer": en2da_da_wer,
                "en_to_da_da_etpr_exact": en2da_da_etpr_ex,
                "prompt_echo_rate": round(sum(1 for r in records if r["flags"]["prompt_echo"]) / n_all, 5),
                "loop_rate": round(sum(1 for r in records if r["flags"]["repetition_loop"]) / n_all, 5),
                "runaway_rate": round(sum(1 for r in records if r["flags"]["runaway_length"]) / n_all, 5),
            })

        results["composite_score"] = compute_composite_score(results)
    finally:
        model.config.use_cache = prev_use_cache
        base_cfg.use_cache = prev_use_cache
        model.config.apply_spec_augment = prev_spec_aug
        base_cfg.apply_spec_augment = prev_spec_aug
        if was_training:
            model.train()

    return results


# ---------------------------------------------------------------------------
# Clean FP32 Merge, Optional WiSE-FT Soup, FP16 Safetensors & GGML Export
# ---------------------------------------------------------------------------

class LazySafetensorsReader:
    """Streams starting checkpoint tensors lazily from disk for low-RAM post-training WiSE-FT soup."""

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
    """Copy clean multilingual config, generation_config, and tokenizer files; reset SpecAugment=False."""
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
    """Convert HF FP16 checkpoint to GGML f16 + optional whisper-quantize targets."""
    ggml_out_dir.mkdir(parents=True, exist_ok=True)
    if not convert_script.exists():
        raise FileNotFoundError(f"convert-h5-to-ggml.py not found: {convert_script}")
    if not (whisper_repo / "whisper/assets/mel_filters.npz").exists():
        raise FileNotFoundError(f"mel_filters.npz not found under {whisper_repo}/whisper/assets/")

    exported: Dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix=f".tmp_ggml_{model_stem}_", dir=str(ggml_out_dir)) as tmp_dir:
        tmp_path = Path(tmp_dir)
        cmd = [sys.executable, str(convert_script), str(hf_dir), str(whisper_repo), str(tmp_path)]
        print(f"[GGML] Running: {' '.join(cmd)}", flush=True)
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:], file=sys.stderr)
            print(res.stderr[-2000:], file=sys.stderr)
            raise RuntimeError(f"convert-h5-to-ggml.py failed (exit {res.returncode})")
        raw_bin = tmp_path / "ggml-model.bin"
        if not raw_bin.exists():
            raise FileNotFoundError(f"Expected {raw_bin} was not created")
        f16_path = ggml_out_dir / f"{model_stem}-f16.bin"
        shutil.move(str(raw_bin), str(f16_path))
        print(f"[GGML] f16 -> {f16_path} ({f16_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
        exported["f16"] = str(f16_path)

    for qtype in quantize_types:
        if not quantize_bin.exists():
            raise FileNotFoundError(f"whisper-quantize not found: {quantize_bin}")
        q_path = ggml_out_dir / f"{model_stem}-{qtype}.bin"
        qcmd = [str(quantize_bin), str(f16_path), str(q_path), qtype]
        print(f"[GGML] Running: {' '.join(qcmd)}", flush=True)
        t0 = time.time()
        res = subprocess.run(qcmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:], file=sys.stderr)
            print(res.stderr[-2000:], file=sys.stderr)
            raise RuntimeError(f"whisper-quantize ({qtype}) failed (exit {res.returncode})")
        print(f"[GGML] {qtype} -> {q_path} ({q_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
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
    """
    Merge LoRA adapter into base model in FP32 on CPU (zero GPU VRAM!), optionally apply
    post-training WiSE-FT soup (`beta * trained + (1 - beta) * start`), cast cleanly to FP16,
    copy clean metadata (`apply_spec_augment: false`), and optionally export GGML.
    """
    if not (0.0 < post_soup_beta <= 1.0):
        raise ValueError(f"--post-soup-beta must be in (0, 1], got {post_soup_beta}")

    t0 = time.time()
    export_dir.mkdir(parents=True, exist_ok=True)
    meta_src = clean_metadata_dir or base_model_dir

    print(
        f"\n[Export] Merging LoRA {lora_dir} into {base_model_dir} (FP32 CPU, post_soup_beta={post_soup_beta})...",
        flush=True,
    )
    base_fp32 = WhisperForConditionalGeneration.from_pretrained(str(base_model_dir), dtype=torch.float32)
    base_embed_orig = base_fp32.model.decoder.embed_tokens.weight.detach().clone()

    peft_m = PeftModel.from_pretrained(base_fp32, str(lora_dir), is_trainable=False)
    merged_fp32 = peft_m.merge_and_unload()

    # Verify frozen embeddings did not drift by even 1 ULP!
    merged_embed = merged_fp32.model.decoder.embed_tokens.weight.detach()
    assert torch.equal(merged_embed, base_embed_orig), "CRITICAL: embed_tokens.weight changed during training/merge!"

    sd_fp32 = merged_fp32.state_dict()
    reader: Optional[LazySafetensorsReader] = None
    if post_soup_beta < 1.0:
        reader = LazySafetensorsReader(base_model_dir)

    state_f16: Dict[str, torch.Tensor] = {}
    ordered_keys = sorted(sd_fp32.keys(), key=lambda k: (0 if k == "model.decoder.embed_tokens.weight" else 1, k))

    for key in ordered_keys:
        if key == "proj_out.weight" and "model.decoder.embed_tokens.weight" in state_f16:
            # Strict tying (whisper.cpp uses token_embedding for both input & lm_head)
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
            raise RuntimeError(f"Overflow to Inf/NaN casting {key} to float16")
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
    print(
        f"[Export] Saved {n_tensors} FP16 tensors -> {st_out} ({st_mb:.1f} MB) | metadata={len(copied)} files",
        flush=True,
    )

    ggml_exports: Dict[str, str] = {}
    if do_export_ggml:
        danish_root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
        gdir = ggml_out_dir or (danish_root / "models/ggml" / export_dir.name)
        qtypes = [q.strip() for q in quantize.split(",") if q.strip() and q.strip().lower() != "none"]
        ggml_exports = export_to_ggml(
            hf_dir=export_dir,
            ggml_out_dir=gdir,
            model_stem=f"ggml-{export_dir.name}",
            quantize_types=qtypes,
            keep_f16=keep_f16,
            convert_script=convert_script or (danish_root / "tools/whisper.cpp/models/convert-h5-to-ggml.py"),
            whisper_repo=whisper_repo or (danish_root / "tools/openai-whisper"),
            quantize_bin=quantize_bin or (danish_root / "bin/whisper-quantize"),
        )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_model_dir": str(base_model_dir),
        "lora_dir": str(lora_dir),
        "export_dir": str(export_dir),
        "clean_metadata_dir": str(meta_src),
        "post_soup_beta": post_soup_beta,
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
    danish_root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    p = argparse.ArgumentParser(
        description="BF16 Whisper Danglish LoRA trainer, validator, post-soup merger & GGML exporter."
    )
    # Core paths
    p.add_argument("--base-model", required=True, help="Base HF Whisper checkpoint dir or repo ID")
    p.add_argument("--train-manifest", type=str, default="", help="Path to train_final.jsonl")
    p.add_argument("--val-manifest", type=str, default="", help="Path to val_final.jsonl")
    p.add_argument("--val-eval-manifest", type=str, default="", help="Path to val_eval_subset.jsonl")
    p.add_argument("--output-dir", type=str, default="", help="Output directory for LoRA checkpoints & logs")

    # Codictate conditioning & timestamps
    p.add_argument(
        "--timestamp-mode",
        choices=["notimestamps", "mixed", "timestamps"],
        default="notimestamps",
        help="'notimestamps' for Large V3 nt-vad, 'mixed' for Turbo timestamps",
    )
    p.add_argument("--ts-prob", type=float, default=0.55, help="Timestamp example probability in 'mixed' mode")
    p.add_argument("--leading-space", action=argparse.BooleanOptionalAction, default=True, help="Prepend BPE leading space to targets")
    p.add_argument("--max-prompt-tokens", type=int, default=128)

    # LoRA & regularization
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", type=str, default="q_proj,k_proj,v_proj,out_proj,fc1,fc2")
    p.add_argument("--spec-augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mask-time-prob", type=float, default=0.05)
    p.add_argument("--mask-feature-prob", type=float, default=0.04)
    p.add_argument("--gain-jitter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gain-jitter-min", type=float, default=0.7)
    p.add_argument("--gain-jitter-max", type=float, default=1.3)

    # Optimization
    p.add_argument("--batch-size", type=int, default=8, help="Per-step micro-batch size")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (effective bs = bs * grad_accum)")
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = use --epochs)")
    p.add_argument("--lr", type=float, default=5e-5, help="Peak learning rate (default: 5e-5 for Turbo; recommend 4e-5 for Large V3)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08, help="Linear warmup fraction (default: 0.08)")
    p.add_argument("--warmup-steps", type=int, default=0, help="Overrides --warmup-ratio if > 0")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None, help="BF16 autocast (default: True on CUDA, False on CPU)")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile-encoder", action=argparse.BooleanOptionalAction, default=False, help="Use in-place torch.compile on the fixed-shape Whisper encoder (keeps decoder eager & state_dict clean)")

    # Eval, logging & workers
    p.add_argument("--eval-steps", type=int, default=250)
    p.add_argument("--log-steps", type=int, default=20)
    p.add_argument("--val-loss-max-samples", type=int, default=500)
    p.add_argument("--eval-max-new-tokens", type=int, default=256)
    p.add_argument("--bidir-val-eval", action=argparse.BooleanOptionalAction, default=True, help="Evaluate Danglish val clips under BOTH <|da|> and <|en|> forced decoding (default: True)")
    p.add_argument("--save-every-eval", action="store_true", help="Also snapshot lora_step_<N> at every eval")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume-from-lora", type=str, default="", help="Initialize LoRA weights from existing adapter dir")

    # Merge, soup & GGML export
    p.add_argument("--export-only", action="store_true", help="Skip training; merge/soup/export --lora-dir directly")
    p.add_argument("--lora-dir", type=str, default="", help="LoRA adapter dir for --export-only")
    p.add_argument("--export-dir", type=str, default="", help="Output dir for merged FP16 HF checkpoint")
    p.add_argument("--export-last", action="store_true", help="Export last_lora instead of best_lora after training")
    p.add_argument("--clean-metadata-from", type=str, default="", help="Optional OpenAI base dir for clean metadata")
    p.add_argument(
        "--post-soup-beta",
        type=float,
        default=1.0,
        help="Optional post-training WiSE-FT soup beta (e.g. 0.85 = 0.85*trained + 0.15*base; 1.0 = no soup)",
    )
    p.add_argument("--export-ggml", action="store_true", help="Convert exported HF checkpoint to GGML")
    p.add_argument("--ggml-out-dir", type=str, default="", help="GGML output dir")
    p.add_argument("--quantize", type=str, default="", help="Comma-separated quant types, e.g. 'q8_0,q5_0'")
    p.add_argument("--no-keep-f16", action="store_true", help="Delete intermediate f16 GGML after quantization")
    p.add_argument("--convert-script", type=str, default=str(danish_root / "tools/whisper.cpp/models/convert-h5-to-ggml.py"))
    p.add_argument("--whisper-repo", type=str, default=str(danish_root / "tools/openai-whisper"))
    p.add_argument("--quantize-bin", type=str, default=str(danish_root / "bin/whisper-quantize"))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    seed_everything(args.seed)

    base_model_dir = resolve_model_ref(args.base_model)
    clean_meta_dir = resolve_model_ref(args.clean_metadata_from) if args.clean_metadata_from else base_model_dir

    # Standalone export-only mode (ZERO GPU VRAM!)
    if args.export_only:
        if not args.lora_dir or not args.export_dir:
            raise ValueError("--export-only requires both --lora-dir and --export-dir")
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

    if not args.train_manifest or not args.output_dir:
        raise ValueError("Training requires --train-manifest and --output-dir")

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
        print("[Warn] --bf16 requested on CPU; falling back to FP32 for CPU safety.", flush=True)
        use_bf16 = False

    load_dtype = torch.bfloat16 if use_bf16 else torch.float32

    print(
        f"[Train] base={base_model_dir} | device={device} | bf16={use_bf16} | "
        f"ts_mode={args.timestamp_mode} (p={args.ts_prob}) | bs={args.batch_size}x{args.grad_accum}={args.batch_size * args.grad_accum}",
        flush=True,
    )

    processor = WhisperProcessor.from_pretrained(str(base_model_dir))
    specials = WhisperSpecialTokens.from_tokenizer(processor.tokenizer)
    base_model = WhisperForConditionalGeneration.from_pretrained(str(base_model_dir), dtype=load_dtype)

    target_modules = [m.strip() for m in args.lora_targets.split(",") if m.strip()]
    model = apply_whisper_lora(
        base_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        spec_augment=args.spec_augment,
        mask_time_prob=args.mask_time_prob,
        mask_feature_prob=args.mask_feature_prob,
        gradient_checkpointing=args.gradient_checkpointing,
        resume_from_lora=args.resume_from_lora or None,
    )
    model.to(device)
    if args.compile_encoder and device.type == "cuda":
        print("[Speed] Compiling fixed-shape Whisper encoder in-place via encoder.compile()...", flush=True)
        model.base_model.model.model.encoder.compile()
    model.print_trainable_parameters()

    max_target_pos = int(getattr(model.config, "max_target_positions", 448))
    train_ds = WhisperDanglishDataset(
        Path(args.train_manifest).expanduser(),
        processor.tokenizer,
        specials,
        max_target_positions=max_target_pos,
        leading_space=args.leading_space,
    )
    if len(train_ds) == 0:
        raise RuntimeError(f"Training dataset is empty after filtering: {args.train_manifest}")

    train_collator = WhisperDanglishCollator(
        processor,
        specials,
        timestamp_mode=args.timestamp_mode,
        ts_prob=args.ts_prob,
        max_target_positions=max_target_pos,
        max_prompt_tokens=args.max_prompt_tokens,
        is_train=True,
        gain_jitter_min=args.gain_jitter_min,
        gain_jitter_max=args.gain_jitter_max,
        apply_gain_jitter=args.gain_jitter,
        seed=args.seed,
    )
    dl_mp_kwargs: Dict[str, Any] = {}
    if args.num_workers > 0:
        dl_mp_kwargs["multiprocessing_context"] = "spawn"
        dl_mp_kwargs["persistent_workers"] = True
        dl_mp_kwargs["prefetch_factor"] = 4
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=train_collator,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        **dl_mp_kwargs,
    )

    val_loader: Optional[DataLoader] = None
    if args.val_manifest:
        val_ds = WhisperDanglishDataset(
            Path(args.val_manifest).expanduser(),
            processor.tokenizer,
            specials,
            max_target_positions=max_target_pos,
            leading_space=args.leading_space,
            max_samples=args.val_loss_max_samples,
            seed=args.seed,
        )
        if len(val_ds) > 0:
            val_collator = WhisperDanglishCollator(
                processor,
                specials,
                timestamp_mode=args.timestamp_mode,
                ts_prob=args.ts_prob,
                max_target_positions=max_target_pos,
                max_prompt_tokens=args.max_prompt_tokens,
                is_train=False,
                apply_gain_jitter=False,
                seed=args.seed + 1,
            )
            val_nw = min(args.num_workers, 2)
            val_mp_kwargs: Dict[str, Any] = {"multiprocessing_context": "spawn", "persistent_workers": True} if val_nw > 0 else {}
            val_loader = DataLoader(
                val_ds,
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=val_nw,
                collate_fn=val_collator,
                pin_memory=(device.type == "cuda"),
                **val_mp_kwargs,
            )

    val_eval_items: Optional[List[Dict[str, Any]]] = None
    if args.val_eval_manifest:
        val_eval_items = load_jsonl(Path(args.val_eval_manifest).expanduser())
        print(f"[Eval] Loaded {len(val_eval_items)} clips from {args.val_eval_manifest}", flush=True)
    val_audio_cache: Dict[str, np.ndarray] = {}

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_opt_steps = args.max_steps if args.max_steps > 0 else max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    warmup_steps = args.warmup_steps if args.warmup_steps > 0 else int(round(total_opt_steps * args.warmup_ratio))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    try:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=(device.type == "cuda"),
        )
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-8,
        )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    run_config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": str(base_model_dir),
        "train_manifest": str(Path(args.train_manifest).expanduser()),
        "train_samples": len(train_ds),
        "val_manifest": args.val_manifest,
        "val_eval_manifest": args.val_eval_manifest,
        "timestamp_mode": args.timestamp_mode,
        "ts_prob": args.ts_prob,
        "leading_space": args.leading_space,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_targets": target_modules,
        "spec_augment": args.spec_augment,
        "mask_time_prob": args.mask_time_prob,
        "mask_feature_prob": args.mask_feature_prob,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "epochs": args.epochs,
        "total_opt_steps": total_opt_steps,
        "warmup_steps": warmup_steps,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "bf16": use_bf16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "compile_encoder": args.compile_encoder,
        "seed": args.seed,
    }
    (out_dir / "train_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")

    eval_return_timestamps = args.timestamp_mode != "notimestamps"
    best_score = float("inf")
    best_metrics: Dict[str, Any] = {}
    global_step = 0
    micro_step = 0
    accum_loss = 0.0
    t_start = time.time()
    t_last_log = t_start
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    def run_eval_and_checkpoint(step: int, epoch_f: float) -> Dict[str, Any]:
        nonlocal best_score, best_metrics
        if val_loader is None and not val_eval_items:
            return {}
        t_ev = time.time()
        ev = evaluate_validation(
            model,
            processor,
            specials,
            val_loader=val_loader,
            val_eval_items=val_eval_items,
            val_audio_cache=val_audio_cache,
            device=device,
            use_bf16=use_bf16,
            return_timestamps=eval_return_timestamps,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=args.eval_max_new_tokens,
            bidir_danglish_eval=args.bidir_val_eval,
            pred_out_path=out_dir / f"val_preds_step_{step:06d}.jsonl",
        )
        ev["step"] = step
        ev["epoch"] = round(epoch_f, 4)
        ev["eval_seconds"] = round(time.time() - t_ev, 2)
        if device.type == "cuda":
            ev["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

        score = float(ev["composite_score"])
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
            f"val_loss={ev.get('val_loss')} | da_wer={ev.get('pure_da_wer')} | en_wer={ev.get('pure_en_wer')} | "
            f"dg_wer(da/en)={ev.get('danglish_da_wer')}/{ev.get('danglish_en_wer')} | "
            f"etpr(da/en)={ev.get('danglish_da_etpr_exact')}/{ev.get('danglish_en_etpr_exact')} | "
            f"dtpr(da/en)={ev.get('danglish_da_dtpr_exact')}/{ev.get('danglish_en_dtpr_exact')} | "
            f"en2da_dtpr_en={ev.get('en_to_da_en_dtpr_exact')} | "
            f"echo={ev.get('prompt_echo_rate')} | loop={ev.get('loop_rate')} ({ev['eval_seconds']}s)",
            flush=True,
        )
        return ev

    # Training epochs loop
    model.train()
    optimizer.zero_grad(set_to_none=True)
    num_full_epochs = max(1, math.ceil(args.epochs if args.max_steps == 0 else total_opt_steps / steps_per_epoch))

    for epoch in range(num_full_epochs):
        for batch_idx, batch in enumerate(train_loader):
            feats = batch["input_features"].to(device=device, non_blocking=(device.type == "cuda"))
            dec_in = batch["decoder_input_ids"].to(device=device, non_blocking=(device.type == "cuda"))
            dec_mask = batch["decoder_attention_mask"].to(device=device, non_blocking=(device.type == "cuda"))
            lbls = batch["labels"].to(device=device, non_blocking=(device.type == "cuda"))

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(
                    input_features=feats,
                    decoder_input_ids=dec_in,
                    decoder_attention_mask=dec_mask,
                    labels=lbls,
                )
                loss = out.loss / float(args.grad_accum)

            loss.backward()
            accum_loss += float(loss.item())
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
                step_loss = accum_loss
                accum_loss = 0.0
                epoch_f = epoch + (batch_idx + 1) / float(len(train_loader))

                if global_step == 1 or global_step % args.log_steps == 0 or global_step == total_opt_steps:
                    now = time.time()
                    lr_now = float(scheduler.get_last_lr()[0])
                    log_rec: Dict[str, Any] = {
                        "step": global_step,
                        "epoch": round(epoch_f, 4),
                        "train_loss": round(step_loss, 6),
                        "grad_norm": round(grad_norm, 4),
                        "lr": lr_now,
                        "elapsed_s": round(now - t_start, 2),
                        "sec_per_step": round((now - t_last_log) / max(1, min(args.log_steps, global_step)), 3),
                    }
                    if device.type == "cuda":
                        log_rec["vram_alloc_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
                        log_rec["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
                    t_last_log = now
                    with train_log_path.open("a", encoding="utf-8") as fl:
                        fl.write(json.dumps(log_rec) + "\n")
                    print(
                        f"[Step {global_step:5d}/{total_opt_steps}] ep={epoch_f:.2f} | loss={step_loss:.4f} | "
                        f"gnorm={grad_norm:.3f} | lr={lr_now:.2e}"
                        + (f" | peak_vram={log_rec.get('vram_peak_gb')}GB" if device.type == "cuda" else ""),
                        flush=True,
                    )

                if args.eval_steps > 0 and global_step % args.eval_steps == 0 and global_step < total_opt_steps:
                    run_eval_and_checkpoint(global_step, epoch_f)

                if global_step >= total_opt_steps:
                    break
        if global_step >= total_opt_steps:
            break

    # Final save & final eval
    model.save_pretrained(str(last_lora_dir))
    final_eval = run_eval_and_checkpoint(global_step, args.epochs if args.max_steps == 0 else global_step / steps_per_epoch)
    if not best_lora_dir.exists():
        model.save_pretrained(str(best_lora_dir))

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else 0.0
    train_summary: Dict[str, Any] = {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "total_opt_steps": global_step,
        "wall_seconds": round(time.time() - t_start, 2),
        "peak_vram_gb": peak_vram_gb,
        "best_lora_dir": str(best_lora_dir),
        "last_lora_dir": str(last_lora_dir),
        "best_metrics": best_metrics,
        "final_eval": final_eval,
    }

    # Unload training model & free ALL GPU VRAM before CPU FP32 merge & export!
    del optimizer, scheduler, model, base_model, val_audio_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.export_dir:
        chosen_lora = last_lora_dir if args.export_last else best_lora_dir
        export_manifest = merge_and_export_checkpoint(
            base_model_dir=base_model_dir,
            lora_dir=chosen_lora,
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
        train_summary["export"] = export_manifest

    (out_dir / "train_summary.json").write_text(json.dumps(train_summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Training complete in {train_summary['wall_seconds']}s | peak_vram={peak_vram_gb}GB -> {out_dir}", flush=True)
    return train_summary


if __name__ == "__main__":
    main()
