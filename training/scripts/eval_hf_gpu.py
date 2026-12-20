#!/usr/bin/env python3
"""
Fast batched GPU evaluation suite for Phase 1 WiSE-FT merges & Phase 2 Danglish Whisper checkpoints.

Evaluates any list of Hugging Face Whisper checkpoints sequentially (ONE model on GPU at a time,
<= 12 GB VRAM with bf16 + SDPA, full CUDA cleanup between models) across multiple named JSONL
evaluation buckets.

Supports 3 realistic Codictate inference modes per model:
  1. auto_noprompt       : language=None (free auto-detect via model.detect_language()), no prompt.
                           Tracks Auto-detect accuracy + WER/CER/ETPR/DTPR.
  2. da_codictate_prompt : language="da" + Codictate's EXACT DICTATION_PROMPT["da"] via prompt_ids.
  3. en_codictate_prompt : language="en" + Codictate's EXACT DICTATION_PROMPT["en"] via prompt_ids
                           (runs on pure/accented EN and Danglish buckets, plus tracks `da_with_en`
                           vs `en_to_da` sub-slices for bidirectional code-switch symmetry!).

Metrics match `eval_codictate_mac.py` 1:1 (Danish-safe NFC normalization, corpus micro-WER/CER,
exact & compound-tolerant ETPR and DTPR, Auto-detect accuracy, prompt-echo rate, repetition-loop rate).

Outputs in `--out-dir`:
  - eval_results.json              : complete structured metrics
  - eval_summary.md                : clean Markdown comparison tables
  - predictions/<model_name>.jsonl : per-clip hypotheses and error flags for qualitative analysis
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

WHISPER_IGNORE_PATTERNS = ["*.msgpack", "*.bin", "*.h5", "*fp32*", "*.ot"]
SAMPLE_RATE = 16_000
MAX_CLIP_SAMPLES = 30 * SAMPLE_RATE

# EXACT Codictate production dictation prompts (matched 1:1 to eval_codictate_mac.py)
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

_DANISH_WORDS: Set[str] = {
    "jeg", "du", "han", "hun", "den", "det", "vi", "i", "de", "mig", "dig", "ham", "hende",
    "os", "jer", "dem", "min", "mit", "mine", "din", "dit", "dine", "sin", "sit", "sine",
    "vores", "jeres", "deres", "en", "et", "denne", "dette", "disse", "her", "der", "hvor",
    "hvad", "hvem", "hvilken", "hvilket", "hvilke", "hvorfor", "hvordan", "hvornår", "når",
    "hvis", "fordi", "men", "og", "eller", "så", "at", "om", "som", "til", "fra", "på", "af",
    "med", "for", "ved", "over", "under", "efter", "før", "mellem", "gennem", "mod", "hos",
    "uden", "ind", "ud", "op", "ned", "hen", "hjem", "ikke", "også", "bare", "lige", "kun",
    "altid", "aldrig", "ofte", "meget", "mere", "mest", "lidt", "mange", "flere", "alle",
    "alt", "noget", "nogen", "nogle", "ingen", "intet", "hele", "helt", "selv", "samme",
    "andre", "anden", "andet", "ny", "nyt", "nye", "sidste", "første", "næste", "god", "godt",
    "gode", "stor", "stort", "store", "lille", "små", "er", "var", "være", "været", "bliver",
    "blev", "blive", "blevet", "har", "havde", "have", "haft", "kan", "kunne", "skal", "skulle",
    "vil", "ville", "må", "måtte", "bør", "burde", "gør", "gjorde", "gøre", "gjort", "får",
    "fik", "få", "fået", "går", "gik", "gå", "gået", "kommer", "kom", "komme", "kommet",
    "ser", "se", "set", "siger", "sagde", "sige", "sagt", "vidste", "vide", "tager", "tog",
    "tage", "taget", "giver", "gav", "give", "givet", "finder", "fandt", "finde", "fundet",
    "laver", "lavede", "lave", "lavet", "bruger", "brugte", "bruge", "tænker", "tænkte",
    "tænke", "mener", "mente", "mene", "forstår", "forstod", "forstå", "hedder", "hed", "hedde",
    "installeret", "fejler", "tjekke", "tjekker", "flytte", "mødet", "morgen", "klokken", "ti",
    "sidder", "fast", "trafikken", "motorvejen", "hej", "overhovedet", "ting", "dag", "tid",
    "år", "gang", "vej", "mand", "folk", "verden", "del", "sted", "arbejde", "arbejder",
    "arbejdede", "serveren", "koden", "filen",
}

_KNOWN_ENGLISH_DANGLISH_TERMS: Set[str] = {
    "agent", "agents", "ai", "api", "app", "aws", "azure", "backend", "before", "benchmark",
    "branch", "branches", "bug", "bugs", "build", "cache", "ci", "cd", "cli", "cloud",
    "cluster", "code", "codictate", "commit", "commits", "container", "cpu", "cron",
    "dashboard", "data", "database", "debug", "debugging", "default", "deploy", "deploye",
    "deployer", "deployed", "deployment", "dev", "devops", "diff", "docker", "docs",
    "dotspeak", "endpoint", "env", "error", "feature", "feedback", "fix", "fixes", "flow",
    "framework", "frontend", "function", "git", "github", "gitlab", "governance", "gpu",
    "hotfix", "inference", "issue", "issues", "json", "kubernetes", "k8s", "latency", "latest",
    "library", "lint", "llm", "log", "logging", "logs", "main", "master", "meeting",
    "meetings", "memory", "merge", "merged", "merging", "metrics", "microservice", "ml",
    "mock", "model", "models", "monitoring", "node", "npm", "onboarding", "our", "package",
    "patch", "performance", "pipeline", "pipelines", "please", "pod", "pr", "prod",
    "production", "prompt", "pull", "push", "pushe", "pusher", "pushed", "python", "query",
    "queue", "react", "refactor", "refactoring", "release", "releases", "repo", "repository",
    "request", "requests", "revenue", "review", "roadmap", "rollback", "runtime", "scale",
    "scaling", "schema", "script", "sdk", "server", "service", "setup", "slack", "sprint",
    "sql", "ssh", "stack", "staging", "standup", "startup", "state", "stream", "streaming",
    "sync", "tag", "team", "test", "testing", "tests", "the", "thread", "ticket", "timeout",
    "to", "token", "tokens", "tool", "trace", "training", "trigger", "typescript", "ui",
    "unit", "update", "upgrade", "upload", "user", "ux", "version", "vibe", "webhook",
    "whisper", "workflow", "workspace", "yaml",
}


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


def auto_extract_english_terms(ref_text: str, bucket: str) -> List[str]:
    if bucket_is_pure_da(bucket) or bucket_is_pure_en(bucket):
        return []
    tokens = normalize_text(ref_text).split()
    return [tok for tok in tokens if tok not in _DANISH_WORDS and tok in _KNOWN_ENGLISH_DANGLISH_TERMS]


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


def compute_term_preservation(hyp: str, terms: List[str]) -> Dict[str, Any]:
    """Compute Term Preservation Rate (exact and compound-tolerant) for ETPR or DTPR."""
    if not terms:
        return {
            "total_terms": 0,
            "matched_exact": 0,
            "matched_relaxed": 0,
            "rate_exact": None,
            "rate_relaxed": None,
            "misses_exact": [],
            "misses_relaxed": [],
        }

    hyp_norm = normalize_text(hyp)
    hyp_tokens = hyp_norm.split()
    hyp_joined = "".join(hyp_tokens)

    used_exact = [False] * len(hyp_tokens)
    misses_exact: List[str] = []
    misses_relaxed: List[str] = []
    matched_exact = 0
    matched_relaxed = 0

    norm_terms = [normalize_text(t) for t in terms if normalize_text(t)]
    for term in norm_terms:
        t_toks = term.split()
        idx = _find_subsequence(hyp_tokens, t_toks, used_exact)
        if idx >= 0:
            for k in range(idx, idx + len(t_toks)):
                used_exact[k] = True
            matched_exact += 1
            matched_relaxed += 1
        else:
            misses_exact.append(term)
            t_compact = "".join(t_toks)
            if len(t_compact) >= 4 and t_compact in hyp_joined:
                matched_relaxed += 1
            else:
                misses_relaxed.append(term)

    total = len(norm_terms)
    return {
        "total_terms": total,
        "matched_exact": matched_exact,
        "matched_relaxed": matched_relaxed,
        "rate_exact": matched_exact / total if total else None,
        "rate_relaxed": matched_relaxed / total if total else None,
        "misses_exact": misses_exact,
        "misses_relaxed": misses_relaxed,
    }


def compute_etpr(hyp: str, english_terms: List[str]) -> Dict[str, Any]:
    r = compute_term_preservation(hyp, english_terms)
    return {
        "total_terms": r["total_terms"],
        "matched_exact": r["matched_exact"],
        "matched_relaxed": r["matched_relaxed"],
        "etpr_exact": r["rate_exact"],
        "etpr_relaxed": r["rate_relaxed"],
        "misses_exact": r["misses_exact"],
        "misses_relaxed": r["misses_relaxed"],
    }


def compute_dtpr(hyp: str, danish_terms: List[str]) -> Dict[str, Any]:
    r = compute_term_preservation(hyp, danish_terms)
    return {
        "total_terms": r["total_terms"],
        "matched_exact": r["matched_exact"],
        "matched_relaxed": r["matched_relaxed"],
        "dtpr_exact": r["rate_exact"],
        "dtpr_relaxed": r["rate_relaxed"],
        "misses_exact": r["misses_exact"],
        "misses_relaxed": r["misses_relaxed"],
    }


def detect_hallucination_flags(ref: str, hyp: str, prompt_used: Optional[str]) -> Dict[str, Any]:
    """Matched 1:1 to eval_codictate_mac.py prompt-echo, repetition-loop, and runaway checks."""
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

    rep_reasons: List[str] = []
    run = 1
    for i in range(1, len(hyp_words)):
        if hyp_words[i] == hyp_words[i - 1]:
            run += 1
            if run == 4:
                rep_reasons.append(f"word_repeat_4x:{hyp_words[i]}")
        else:
            run = 1

    for n in range(2, 9):
        if len(hyp_words) < n * 3:
            continue
        for i in range(len(hyp_words) - n * 3 + 1):
            gram = hyp_words[i : i + n]
            if hyp_words[i + n : i + 2 * n] == gram and hyp_words[i + 2 * n : i + 3 * n] == gram:
                rep_reasons.append(f"ngram_{n}_repeat_3x:{' '.join(gram)}")
                break
        if rep_reasons:
            break

    if len(hyp_words) >= 20:
        trigrams = [tuple(hyp_words[i : i + 3]) for i in range(len(hyp_words) - 2)]
        top_gram, top_cnt = Counter(trigrams).most_common(1)[0]
        if top_cnt >= 4 and (top_cnt * 3) / len(hyp_words) > 0.35:
            rep_reasons.append(f"trigram_dominance:{' '.join(top_gram)}({top_cnt}x)")

    runaway = bool(ref_words) and len(hyp_words) > max(int(2.5 * len(ref_words)), len(ref_words) + 20)

    return {
        "prompt_echo": len(prompt_echo_matches) > 0,
        "prompt_echo_matches": prompt_echo_matches[:5],
        "repetition_loop": len(rep_reasons) > 0,
        "repetition_reasons": rep_reasons,
        "runaway_length": runaway,
    }


def bucket_is_danglish(bucket: str) -> bool:
    b = bucket.lower()
    return "danglish" in b or "codeswitch" in b or "podcast" in b


def bucket_is_pure_en(bucket: str) -> bool:
    b = bucket.lower()
    if bucket_is_danglish(b):
        return False
    return (
        "pure_en" in b
        or "accented_en" in b
        or "fleurs_en" in b
        or "voxpopuli_en" in b
        or "edacc_en" in b
        or b == "en"
        or b.startswith("en_")
        or b.endswith("_en")
        or "_en_" in b
    )


def bucket_is_pure_da(bucket: str) -> bool:
    b = bucket.lower()
    if bucket_is_danglish(b):
        return False
    return (
        "pure_da" in b
        or "coral" in b
        or "fleurs_da" in b
        or "cv17_da" in b
        or b == "da"
        or b.startswith("da_")
        or b.endswith("_da")
        or "_da_" in b
    )


def infer_expected_lang(item: Dict[str, Any], bucket: str) -> Optional[str]:
    for key in ("expected_lang", "dominant_lang", "language", "lang"):
        val = item.get(key)
        if isinstance(val, str) and val.lower().strip() in ("da", "en"):
            return val.lower().strip()
    if bucket_is_pure_en(bucket):
        return "en"
    if bucket_is_pure_da(bucket):
        return "da"
    if bucket_is_danglish(bucket):
        return "da"
    return None


def is_english_leading_item(item: Dict[str, Any]) -> bool:
    if item.get("english_leading") is True:
        return True
    if str(item.get("bucket") or "").lower() == "en_to_da":
        return True
    for key in ("expected_lang", "dominant_lang", "language", "lang"):
        val = item.get(key)
        if isinstance(val, str) and val.lower().strip() == "en":
            return True
    tags = item.get("tags") or item.get("category") or ""
    if isinstance(tags, list):
        tags = " ".join(str(x) for x in tags)
    t_low = str(tags).lower()
    return "en_leading" in t_low or "english_leading" in t_low or "en_to_da" in t_low


def should_run_mode_on_bucket(mode: str, bucket: str, all_modes_all_buckets: bool) -> bool:
    if all_modes_all_buckets:
        return True
    if mode == "auto_noprompt":
        return True
    if mode == "da_codictate_prompt":
        return not bucket_is_pure_en(bucket)
    if mode == "en_codictate_prompt":
        return bucket_is_pure_en(bucket) or bucket_is_danglish(bucket)
    return True


def resolve_model_ref(model_ref: str) -> Path:
    p = Path(model_ref).expanduser()
    if p.exists() and p.is_dir():
        return p.resolve()
    try:
        return Path(snapshot_download(repo_id=model_ref, local_files_only=True, ignore_patterns=WHISPER_IGNORE_PATTERNS))
    except Exception:
        return Path(snapshot_download(repo_id=model_ref, local_files_only=False, ignore_patterns=WHISPER_IGNORE_PATTERNS))


def parse_named_spec(spec: str, fallback_fn) -> Tuple[str, str]:
    if "=" in spec:
        name, val = spec.split("=", 1)
        return name.strip(), val.strip()
    return fallback_fn(spec), spec.strip()


def load_eval_manifest(path: Path, bucket: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            clip_id = str(obj.get("clip_id") or obj.get("id") or f"{bucket}_{idx:05d}")
            audio_path = obj.get("audio_path") or obj.get("path") or obj.get("wav_path")
            ref_text = obj.get("text") if obj.get("text") is not None else obj.get("reference")
            if not audio_path or ref_text is None:
                raise ValueError(f"{path}:{idx + 1} requires audio_path and text/reference")
            en_terms = obj.get("english_terms")
            if not isinstance(en_terms, list):
                en_terms = auto_extract_english_terms(str(ref_text), bucket)
            da_terms = obj.get("danish_terms")
            if not isinstance(da_terms, list):
                da_terms = []
            items.append({
                "clip_id": clip_id,
                "audio_path": str(audio_path),
                "text": str(ref_text),
                "bucket": bucket,
                "subbucket": str(obj.get("bucket")) if obj.get("bucket") in ("da_with_en", "en_to_da") else None,
                "english_terms": [str(t) for t in en_terms if str(t).strip()],
                "danish_terms": [str(t) for t in da_terms if str(t).strip()],
                "expected_lang": infer_expected_lang(obj, bucket),
                "english_leading": is_english_leading_item(obj),
                "duration_s": float(obj.get("duration_s") or 10.0),
            })
            if limit is not None and len(items) >= limit:
                break
    return items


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


def strip_prompt_prefix(seq: List[int], sot_id: int, sop_id: int) -> List[int]:
    if seq and seq[0] == sop_id:
        try:
            idx = seq.index(sot_id)
            return seq[idx:]
        except ValueError:
            return seq
    return seq


def aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    total_word_edits = sum(r["wer_cer"]["word_edits"] for r in records)
    total_ref_words = sum(r["wer_cer"]["ref_words"] for r in records)
    total_char_edits = sum(r["wer_cer"]["char_edits"] for r in records)
    total_ref_chars = sum(r["wer_cer"]["ref_chars"] for r in records)

    total_en_terms = sum(r["etpr"]["total_terms"] for r in records)
    matched_en_exact = sum(r["etpr"]["matched_exact"] for r in records)
    matched_en_relaxed = sum(r["etpr"]["matched_relaxed"] for r in records)

    total_da_terms = sum(r["dtpr"]["total_terms"] for r in records)
    matched_da_exact = sum(r["dtpr"]["matched_exact"] for r in records)
    matched_da_relaxed = sum(r["dtpr"]["matched_relaxed"] for r in records)

    lang_eval = [r for r in records if r.get("expected_lang") in ("da", "en") and r.get("detected_lang") is not None]
    lang_correct = sum(1 for r in lang_eval if r["detected_lang"] == r["expected_lang"])
    lang_dist = Counter(r.get("detected_lang") or "none" for r in records)

    n_echo = sum(1 for r in records if r["flags"]["prompt_echo"])
    n_loop = sum(1 for r in records if r["flags"]["repetition_loop"])
    n_runaway = sum(1 for r in records if r["flags"]["runaway_length"])

    return {
        "n": n,
        "wer": round(total_word_edits / total_ref_words, 5) if total_ref_words else 0.0,
        "cer": round(total_char_edits / total_ref_chars, 5) if total_ref_chars else 0.0,
        "ref_words": total_ref_words,
        "word_edits": total_word_edits,
        "etpr_exact": round(matched_en_exact / total_en_terms, 5) if total_en_terms else None,
        "etpr_relaxed": round(matched_en_relaxed / total_en_terms, 5) if total_en_terms else None,
        "total_en_terms": total_en_terms,
        "dtpr_exact": round(matched_da_exact / total_da_terms, 5) if total_da_terms else None,
        "dtpr_relaxed": round(matched_da_relaxed / total_da_terms, 5) if total_da_terms else None,
        "total_da_terms": total_da_terms,
        "auto_lang_acc": round(lang_correct / len(lang_eval), 5) if lang_eval else None,
        "auto_lang_n": len(lang_eval),
        "detected_lang_dist": dict(lang_dist),
        "prompt_echo_rate": round(n_echo / n, 5),
        "prompt_echo_n": n_echo,
        "loop_rate": round(n_loop / n, 5),
        "loop_n": n_loop,
        "runaway_rate": round(n_runaway / n, 5),
    }


def evaluate_model(
    model_name: str,
    model_ref: str,
    eval_sets: Dict[str, List[Dict[str, Any]]],
    audio_cache: Dict[str, np.ndarray],
    modes: List[str],
    *,
    batch_size: int,
    num_beams: int,
    return_timestamps_opt: str,
    all_modes_all_buckets: bool,
    device: str,
    dtype: torch.dtype,
    pred_out_path: Path,
) -> Dict[str, Any]:
    t_model = time.time()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model_dir = resolve_model_ref(model_ref)
    processor = WhisperProcessor.from_pretrained(str(model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(
        str(model_dir),
        dtype=dtype,
        attn_implementation="sdpa",
    )
    model.eval()
    model.generation_config.forced_decoder_ids = None
    model.generation_config.max_length = None
    model.to(device)

    dec_layers = int(getattr(model.config, "decoder_layers", 32))
    if return_timestamps_opt == "auto":
        use_timestamps = dec_layers <= 8
    else:
        use_timestamps = return_timestamps_opt == "true"

    lang_to_id = getattr(model.generation_config, "lang_to_id", None) or {}
    id_to_lang = {int(v): k.strip("<|>") for k, v in lang_to_id.items()}
    sot_id = int(processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>"))
    sop_id = int(processor.tokenizer.convert_tokens_to_ids("<|startofprev|>"))

    prompt_tensors = {
        lang: processor.get_prompt_ids(prompt_txt, return_tensors="pt").to(device)
        for lang, prompt_txt in DICTATION_PROMPT.items()
    }

    print(
        f"\n[eval] Model: {model_name} ({model_dir}) | dec_layers={dec_layers} | "
        f"timestamps={use_timestamps} | beams={num_beams} | bs={batch_size}",
        flush=True,
    )

    model_summary: Dict[str, Any] = {
        "model_name": model_name,
        "model_ref": model_ref,
        "model_path": str(model_dir),
        "decoder_layers": dec_layers,
        "return_timestamps": use_timestamps,
        "num_beams": num_beams,
        "buckets": {},
    }

    pred_out_path.parent.mkdir(parents=True, exist_ok=True)
    with pred_out_path.open("w", encoding="utf-8") as fpred:
        for bucket, items in eval_sets.items():
            # Duration-sorted order cuts batch decoding padding waste significantly
            sorted_items = sorted(items, key=lambda x: x["duration_s"])
            model_summary["buckets"][bucket] = {}

            for mode in modes:
                if not should_run_mode_on_bucket(mode, bucket, all_modes_all_buckets):
                    continue

                if mode == "auto_noprompt":
                    lang_arg: Optional[str] = None
                    prompt_used: Optional[str] = None
                    prompt_ids: Optional[torch.Tensor] = None
                elif mode == "da_codictate_prompt":
                    lang_arg = "da"
                    prompt_used = DICTATION_PROMPT["da"]
                    prompt_ids = prompt_tensors["da"]
                elif mode == "en_codictate_prompt":
                    lang_arg = "en"
                    prompt_used = DICTATION_PROMPT["en"]
                    prompt_ids = prompt_tensors["en"]
                else:
                    raise ValueError(f"Unsupported mode: {mode}")

                records: List[Dict[str, Any]] = []
                t_mode = time.time()

                for start in tqdm(
                    range(0, len(sorted_items), batch_size),
                    desc=f"{model_name}:{bucket}:{mode}",
                    unit="batch",
                    leave=False,
                ):
                    batch = sorted_items[start : start + batch_size]
                    waves = [audio_cache[it["audio_path"]] for it in batch]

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
                        "return_timestamps": use_timestamps,
                        "max_new_tokens": 256,
                        "attention_mask": attn_mask,
                    }
                    if prompt_ids is not None:
                        gen_kwargs["prompt_ids"] = prompt_ids

                    with torch.inference_mode():
                        if lang_arg is None:
                            # Explicitly clear default language (critical for edda checkpoints!)
                            model.generation_config.language = None
                            det_ids = model.detect_language(feats).detach().cpu().tolist()
                            det_langs = [id_to_lang.get(int(lid)) for lid in det_ids]
                        else:
                            gen_kwargs["language"] = lang_arg
                            det_langs = [lang_arg] * len(batch)
                        gen_ids = model.generate(feats, **gen_kwargs)

                    gen_list = gen_ids.detach().cpu().tolist()
                    cleaned_seqs = [strip_prompt_prefix(seq, sot_id, sop_id) for seq in gen_list]
                    hyps = processor.tokenizer.batch_decode(
                        cleaned_seqs,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )

                    for it, det_lang, hyp in zip(batch, det_langs, hyps):
                        hyp_s = hyp.strip()
                        wc = compute_wer_cer(it["text"], hyp_s)
                        et = compute_etpr(hyp_s, it["english_terms"])
                        dt = compute_dtpr(hyp_s, it["danish_terms"])
                        fl = detect_hallucination_flags(it["text"], hyp_s, prompt_used)
                        rec = {
                            "model": model_name,
                            "bucket": bucket,
                            "subbucket": it["subbucket"],
                            "mode": mode,
                            "clip_id": it["clip_id"],
                            "ref": it["text"],
                            "hyp": hyp_s,
                            "expected_lang": it["expected_lang"],
                            "detected_lang": det_lang,
                            "english_leading": it["english_leading"],
                            "wer_cer": wc,
                            "etpr": et,
                            "dtpr": dt,
                            "flags": fl,
                        }
                        records.append(rec)
                        fpred.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    del feats, attn_mask, gen_ids

                agg = aggregate_records(records)
                agg["elapsed_s"] = round(time.time() - t_mode, 2)

                # Track sub-buckets (e.g., `da_with_en` vs `en_to_da` on hard_danglish)
                subbuckets = sorted({r["subbucket"] for r in records if r["subbucket"]})
                if subbuckets:
                    agg["subbuckets"] = {
                        sb: aggregate_records([r for r in records if r["subbucket"] == sb])
                        for sb in subbuckets
                    }

                model_summary["buckets"][bucket][mode] = agg
                etpr_str = (
                    f"ETPR={agg['etpr_exact']*100:.1f}/{agg['etpr_relaxed']*100:.1f}%"
                    if agg.get("etpr_exact") is not None
                    else "ETPR=—"
                )
                dtpr_str = (
                    f"DTPR={agg['dtpr_exact']*100:.1f}/{agg['dtpr_relaxed']*100:.1f}%"
                    if agg.get("dtpr_exact") is not None
                    else "DTPR=—"
                )
                lang_str = (
                    f"LangAcc={agg['auto_lang_acc']*100:.1f}%"
                    if (mode == "auto_noprompt" and agg.get("auto_lang_acc") is not None)
                    else ""
                )
                print(
                    f"  {bucket:22s} | {mode:20s} | WER={agg['wer']*100:5.2f}% CER={agg['cer']*100:5.2f}% "
                    f"| {etpr_str:16s} | {dtpr_str:16s} | Echo={agg['prompt_echo_rate']*100:4.1f}% Loop={agg['loop_rate']*100:4.1f}% {lang_str}",
                    flush=True,
                )

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else None
    )
    model_summary["peak_vram_gb"] = peak_vram_gb
    model_summary["total_elapsed_s"] = round(time.time() - t_model, 2)
    print(f"  [done {model_name}] elapsed={model_summary['total_elapsed_s']}s, peak_vram={peak_vram_gb} GB", flush=True)

    del model, processor, prompt_tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model_summary


def fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.2f}%" if val is not None else "—"


def render_markdown_report(results: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Danglish Whisper GPU Evaluation Report",
        f"- Generated UTC: `{results['created_utc']}`",
        f"- Modes: `{', '.join(results['modes'])}` | Beams: `{results['num_beams']}` | Dtype: `{results['dtype']}`",
        "",
    ]
    buckets = results["bucket_names"]
    models = results["models"]

    for mode in results["modes"]:
        lines.append(f"## Mode: `{mode}`")
        lines.append("")
        lines.append(
            "| Model | Bucket | N | WER | CER | ETPR (Ex/Rel) | DTPR (Ex/Rel) | Auto-Lang Acc | Echo | Loop |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in models:
            mname = m["model_name"]
            for b in buckets:
                agg = m["buckets"].get(b, {}).get(mode)
                if not agg:
                    continue
                etpr_cell = (
                    f"{agg['etpr_exact']*100:.1f}% / {agg['etpr_relaxed']*100:.1f}%"
                    if agg.get("etpr_exact") is not None
                    else "—"
                )
                dtpr_cell = (
                    f"{agg['dtpr_exact']*100:.1f}% / {agg['dtpr_relaxed']*100:.1f}%"
                    if agg.get("dtpr_exact") is not None
                    else "—"
                )
                lang_acc = fmt_pct(agg.get("auto_lang_acc")) if mode == "auto_noprompt" else "—"
                lines.append(
                    f"| `{mname}` | `{b}` | {agg['n']} | {fmt_pct(agg.get('wer'))} | {fmt_pct(agg.get('cer'))} "
                    f"| {etpr_cell} | {dtpr_cell} | {lang_acc} | {fmt_pct(agg.get('prompt_echo_rate'))} | {fmt_pct(agg.get('loop_rate'))} |"
                )
                # Also print subbucket breakdown (da_with_en / en_to_da) cleanly
                for sb_name, sb_agg in (agg.get("subbuckets") or {}).items():
                    sb_etpr = (
                        f"{sb_agg['etpr_exact']*100:.1f}% / {sb_agg['etpr_relaxed']*100:.1f}%"
                        if sb_agg.get("etpr_exact") is not None
                        else "—"
                    )
                    sb_dtpr = (
                        f"{sb_agg['dtpr_exact']*100:.1f}% / {sb_agg['dtpr_relaxed']*100:.1f}%"
                        if sb_agg.get("dtpr_exact") is not None
                        else "—"
                    )
                    sb_lang = fmt_pct(sb_agg.get("auto_lang_acc")) if mode == "auto_noprompt" else "—"
                    lines.append(
                        f"| `{mname}` | `↳ {b}/{sb_name}` | {sb_agg['n']} | {fmt_pct(sb_agg.get('wer'))} | {fmt_pct(sb_agg.get('cer'))} "
                        f"| {sb_etpr} | {sb_dtpr} | {sb_lang} | {fmt_pct(sb_agg.get('prompt_echo_rate'))} | {fmt_pct(sb_agg.get('loop_rate'))} |"
                    )
        lines.append("")

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fast batched GPU Whisper evaluation across Codictate modes (auto, da+prompt, en+prompt)."
    )
    p.add_argument("--models", nargs="+", required=True, help="HF model dirs or repo IDs (optionally aliased name=path)")
    p.add_argument("--eval-sets", nargs="+", required=True, help="Eval JSONL manifests as bucket=path.jsonl")
    p.add_argument("--out-dir", required=True, help="Output directory for eval_results.json, eval_summary.md, predictions/")
    p.add_argument(
        "--modes",
        default="auto_noprompt,da_codictate_prompt,en_codictate_prompt",
        help="Comma-separated Codictate eval modes",
    )
    p.add_argument("--all-modes-all-buckets", action="store_true", help="Run every mode on every bucket")
    p.add_argument(
        "--return-timestamps",
        choices=["false", "true", "auto"],
        default="false",
        help="Decoder timestamp mode (default: false; auto = true for <=8-layer Turbo)",
    )
    p.add_argument("--batch-size", type=int, default=24, help="Inference batch size (default: 24)")
    p.add_argument("--num-beams", type=int, default=1, help="Beam size (default: 1 for fast GPU sweeps; 5 matches Codictate)")
    p.add_argument("--limit", type=int, default=None, help="Max clips per eval set (for fast smoke tests)")
    p.add_argument("--device", default="cuda", help="Device: cuda or cpu (default: cuda)")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Model precision (default: bf16)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    valid_modes = {"auto_noprompt", "da_codictate_prompt", "en_codictate_prompt"}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in valid_modes]
    if bad:
        raise ValueError(f"Unknown mode(s): {bad}. Valid: {sorted(valid_modes)}")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    eval_sets: Dict[str, List[Dict[str, Any]]] = {}
    audio_cache: Dict[str, np.ndarray] = {}
    for spec in args.eval_sets:
        bucket, path_str = parse_named_spec(spec, lambda s: Path(s).stem)
        p = Path(path_str).expanduser().resolve()
        items = load_eval_manifest(p, bucket, limit=args.limit)
        eval_sets[bucket] = items
        for it in items:
            ap = it["audio_path"]
            if ap not in audio_cache:
                audio_cache[ap] = load_audio_16k(ap)
        print(f"[eval] Loaded bucket '{bucket}': {len(items)} clips from {p}", flush=True)

    model_specs: List[Tuple[str, str]] = [
        parse_named_spec(m, lambda s: Path(s).name if Path(s).expanduser().exists() else s.replace("/", "__"))
        for m in args.models
    ]

    all_model_results: List[Dict[str, Any]] = []
    for mname, mref in model_specs:
        pred_path = out_dir / "predictions" / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', mname)}.jsonl"
        res = evaluate_model(
            model_name=mname,
            model_ref=mref,
            eval_sets=eval_sets,
            audio_cache=audio_cache,
            modes=modes,
            batch_size=args.batch_size,
            num_beams=args.num_beams,
            return_timestamps_opt=args.return_timestamps,
            all_modes_all_buckets=args.all_modes_all_buckets,
            device=device,
            dtype=dtype,
            pred_out_path=pred_path,
        )
        all_model_results.append(res)

    results = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "dtype": args.dtype,
        "num_beams": args.num_beams,
        "return_timestamps_opt": args.return_timestamps,
        "modes": modes,
        "bucket_names": list(eval_sets.keys()),
        "bucket_sizes": {k: len(v) for k, v in eval_sets.items()},
        "models": all_model_results,
    }

    json_path = out_dir / "eval_results.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = render_markdown_report(results)
    md_path = out_dir / "eval_summary.md"
    md_path.write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"[eval] Wrote JSON -> {json_path}")
    print(f"[eval] Wrote Markdown -> {md_path}")


if __name__ == "__main__":
    main()
