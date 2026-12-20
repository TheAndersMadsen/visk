#!/usr/bin/env python3
"""
Balanced, Codictate-Aligned, Bidirectional, Zero-Leakage Dataset Assembler for Danglish Whisper ASR.

Combines 4 training buckets into `train_final.jsonl`, `val_final.jsonl`, and a compact
balanced 180-clip `val_eval_subset.jsonl` for fast mid-training bidirectional WER/CER/ETPR/DTPR evaluation:

  1. Real Multi-Teacher Danglish & Tech Danish Podcasts (~32% default)
     - Includes ALL high-confidence `is_danglish == True` clips first
     - Upsamples top-density multi-word Danglish clips up to `--max-danglish-upsample` (default 2x)
     - Supplements with clean conversational tech Danish podcast clips balanced across shows
  2. Pure Danish (~30% default; coral_conversation, coral_read_aloud, voxpopuli_da, nota)
  3. Pure & Accented English (~25% default; voxpopuli_en_accented, earnings22, voxpopuli_en, cv17_en)
  4. Verified Synthetic Danglish (~13% default; STRICTLY capped <= 15% of final EFFECTIVE training hours
     including all upsampling & dual-language conditioning copies!)

Symmetric Dual-Language Conditioning (Bidirectional Danglish):
  - `--dual-cond-da-to-en` (default 0.30): fraction of Danish-leading / inline Danglish clips that
    ALSO get a second training entry conditioned on `whisper_lang="en"` (and `DICTATION_PROMPT["en"]`
    when prompted), teaching `<|en|>` never to translate Danish clauses into English.
  - `--dual-cond-en-to-da` (default 0.50): fraction of `en_to_da` / `dominant_lang == "en"` Danglish
    clips that ALSO get a second training entry conditioned on `whisper_lang="da"` (and
    `DICTATION_PROMPT["da"]` when prompted), teaching `<|da|>` to keep English openings verbatim!
  - Every training row has a strictly unique `sample_id` per `(clip_id, whisper_lang, rep)`.
  - Dual-conditioned copies NEVER cross train/val/eval splits and obey the hard `<= 15%` synthetic cap.

Per-row Codictate Prompt Conditioning (deterministic SHA-256 hash per `sample_id`):
  - 30% `codictate_prompt`: exact `DICTATION_PROMPT[whisper_lang]`
  - 10% `context_prompt`  : previous clip from same episode/show (within SAME split only!)
                            or curated domain-matched dictation context sentence
  - 60% `none`            : ""

Hard Zero-Leakage Audit (fails loudly with AssertionError on ANY violation):
  - Zero `clip_id` overlap between `train_final` and ANY `val` / `eval_*.jsonl`
  - Zero canonical `audio_path` overlap between `train_final` and ANY `val` / `eval_*.jsonl`
  - Zero `speaker_id` / `show_slug` / `speaker_or_show_id` overlap between `train_final` and ANY `val` / `eval_*.jsonl`
  - Zero exact Danish-safe normalized `text` overlap between `train_final` and ANY `val` / `eval_*.jsonl`
  - Zero `context_prompt` leak from `val` / `eval_*.jsonl`
  - Zero forbidden CoRal syvai shards (00689, 00690, 00691)
  - Strict uniqueness of `sample_id` in `train_final.jsonl`
  - Hard assertion that effective synthetic Danglish hours <= `--max-synth-ratio` (15%) of effective training hours
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000

# EXACT Codictate production dictation prompts (matched 1:1 to eval_hf_gpu.py & eval_codictate_mac.py)
DICTATION_PROMPT: Dict[str, str] = {
    "en": "Hello, this is a dictation. I write in full sentences, with commas where I pause.",
    "da": "Hej, dette er en diktering. Jeg skriver i hele sætninger, med kommaer hvor jeg holder pause.",
}

FORBIDDEN_SHARDS: Tuple[str, ...] = ("00689", "00690", "00691")

_PUNCT_SPACE_RE = re.compile(r"[-–—/]+")
_NON_WORD_RE = re.compile(r"[^\w\s']", re.UNICODE)

# Danish high-frequency function & core words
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
    "hej", "øh", "altså", "sådan", "egentlig", "faktisk", "stadig", "måske", "jo", "vel",
    "nu", "da", "herfra", "derfor", "ellers", "selvom", "inden", "mens", "indtil",
    "dag", "morgen", "aften", "frokost", "uge", "ugen", "klokken", "møde", "mødet", "arbejde",
    "problemer", "problem", "løsning", "holdet", "kigge", "kigger", "tjekke", "tjekker",
    "sende", "sender", "snakke", "snakker", "virker", "fungerer", "mangler", "hurtigt",
    "rigtig", "rigtigt", "sikker", "sikre", "plads", "detaljer", "opgave", "opgaven",
    "levering", "leveringen", "kunder", "kunden", "fredag", "mandag", "tirsdag", "onsdag",
    "torsdag", "lørdag", "søndag", "tak", "gerne", "heller", "engang", "igen", "straks",
    "hurtigst", "muligt", "nemlig", "desuden", "samtidig", "senere", "tidligere",
}

# Cross-lingual homographs (identical spelling in DA & EN) excluded from auto-extracted DTPR terms
# so DTPR cleanly measures unambiguous Danish word preservation vs English translation!
_CROSS_LINGUAL_AMBIGUOUS: Set[str] = {
    "i", "a", "at", "for", "in", "on", "to", "it", "is", "as", "an", "so", "or", "no", "by",
    "her", "men", "over", "under", "var", "have", "set", "sin", "mine", "ham", "far", "god",
    "had", "let", "mod", "os", "plan", "problem", "rest", "tag", "test", "ting", "alt", "bar",
    "bad", "man", "kan", "hen", "op", "ud", "af", "om", "de", "en", "et", "er", "nu", "da",
}

# Unambiguous Danish terms for automatic DTPR extraction (plus ANY word containing æ/ø/å)
_UNAMBIGUOUS_DANISH_WORDS: Set[str] = _DANISH_WORDS - _CROSS_LINGUAL_AMBIGUOUS

# English function/clause starter words + common Danglish tech vocabulary
_ENGLISH_STARTER_WORDS: Set[str] = {
    "the", "a", "an", "this", "that", "these", "those", "we", "they", "you", "it", "its",
    "he", "she", "our", "your", "their", "my", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "can", "could", "will", "would",
    "should", "might", "must", "let", "lets", "let's", "please", "sorry", "actually",
    "basically", "honestly", "obviously", "literally", "anyway", "however", "meanwhile",
    "first", "second", "next", "then", "when", "while", "where", "which", "what", "why",
    "how", "if", "because", "although", "unless", "before", "after", "since", "so", "but",
    "and", "or", "just", "really", "very", "quite", "pretty", "maybe", "probably", "definitely",
    "hey", "hi", "hello", "okay", "ok", "yeah", "yes", "no", "not", "don't", "doesn't",
    "didn't", "won't", "can't", "couldn't", "shouldn't", "we're", "you're", "they're",
    "it's", "that's", "there's", "here's", "i'm", "i've", "i'll", "we've", "we'll",
    "make", "take", "get", "give", "check", "look", "need", "want", "think", "know",
    "run", "push", "pull", "merge", "deploy", "build", "test", "fix", "debug", "ship",
    "update", "review", "create", "delete", "open", "close", "start", "stop", "restart",
}

_ENGLISH_TECH_TERMS: Set[str] = {
    "agent", "ai", "algorithm", "api", "app", "async", "auth", "aws", "backend", "backup",
    "bandwidth", "baseline", "batch", "benchmark", "beta", "binary", "branch", "browser",
    "buffer", "bug", "build", "cache", "callback", "chat", "checkpoint", "ci", "cli", "client",
    "cloud", "cluster", "code", "codebase", "commit", "compiler", "config", "container",
    "context", "core", "cpu", "cron", "cuda", "cursor", "dashboard", "data", "database",
    "debug", "debugging", "default", "demo", "dependency", "deploy", "deployment", "design",
    "dev", "devops", "diff", "docker", "docs", "domain", "download", "draft", "driver",
    "edge", "embedding", "encoder", "endpoint", "engine", "enterprise", "env", "error",
    "eval", "event", "feature", "feedback", "fetch", "file", "filter", "fine-tuning",
    "firewall", "fix", "flag", "flow", "folder", "framework", "frontend", "function",
    "gateway", "git", "github", "gpu", "gradient", "graph", "hardware", "hash", "header",
    "health", "hook", "host", "http", "https", "hub", "image", "import", "index",
    "inference", "infra", "infrastructure", "input", "install", "instance", "integration",
    "interface", "issue", "job", "json", "kernel", "key", "kubernetes", "latency", "launch",
    "layer", "layout", "lead", "library", "license", "link", "linux", "llm", "load", "local",
    "log", "logging", "login", "loop", "lora", "mac", "macos", "main", "manager", "markdown",
    "market", "matrix", "meeting", "memory", "merge", "mesh", "metric", "metrics",
    "microservice", "migration", "milestone", "ml", "mobile", "mock", "model", "module",
    "monitor", "monitoring", "native", "network", "node", "notebook", "notification", "oauth",
    "object", "offline", "onboarding", "online", "open-source", "ops", "optimization",
    "output", "override", "package", "padding", "page", "parameter", "parser", "patch",
    "path", "payload", "performance", "permission", "pipeline", "pitch", "plan", "platform",
    "plugin", "pod", "pointer", "policy", "pool", "port", "post", "pr", "preview", "pricing",
    "process", "prod", "product", "production", "profile", "profiling", "project", "prompt",
    "protocol", "prototype", "provider", "proxy", "pull", "push", "python", "qa", "quantize",
    "query", "queue", "rag", "ram", "rate", "react", "readme", "realtime", "refactor",
    "refresh", "region", "registry", "release", "remote", "render", "repo", "repository",
    "request", "reset", "resource", "response", "rest", "retry", "retro", "review", "roadmap",
    "role", "rollback", "rollout", "root", "route", "router", "runtime", "rust", "saas",
    "sandbox", "scale", "scaling", "schema", "scope", "score", "script", "sdk", "search",
    "secret", "security", "seed", "segment", "server", "service", "session", "setup", "shard",
    "shell", "shift", "ship", "shortcut", "slack", "slice", "slot", "snapshot", "socket",
    "software", "source", "span", "spec", "sprint", "sql", "ssh", "ssl", "stack", "stage",
    "staging", "stakeholder", "standup", "startup", "state", "static", "status", "storage",
    "story", "stream", "streaming", "string", "struct", "style", "subnet", "summary",
    "support", "swift", "switch", "sync", "syntax", "system", "table", "tag", "target",
    "task", "team", "tech", "template", "tenant", "tensor", "terminal", "test", "testing",
    "tests", "thread", "throughput", "ticket", "tier", "timeout", "timestamp", "tls", "token",
    "tokens", "tool", "toolchain", "trace", "track", "traffic", "training", "transaction",
    "transform", "trigger", "tuning", "tunnel", "type", "typescript", "ui", "unit", "update",
    "upgrade", "upload", "uptime", "url", "usage", "user", "utf", "ux", "validation", "value",
    "vector", "vendor", "version", "vibe", "video", "view", "virtual", "vm", "voice", "vpn",
    "vram", "wallet", "warning", "web", "webhook", "websocket", "weight", "weights",
    "whisper", "widget", "window", "workflow", "worker", "workspace", "wrapper", "yaml",
    "zero-shot", "zoom",
}

CURATED_CONTEXT_PROMPTS: Dict[str, List[str]] = {
    "da": [
        "Vi gennemgik planen for næste uge på mødet i morges.",
        "Husk lige at tjekke kalenderen inden vi bekræfter tidspunktet.",
        "Det fungerede faktisk rigtig godt sidst vi prøvede den løsning.",
        "Jeg sender lige et kort referat til holdet efter frokost.",
        "Lad os tage de vigtigste punkter først, så vi når det hele.",
        "Det lyder som en fornuftig tilgang til resten af projektet.",
        "Jeg ringer lige tilbage når jeg har kigget på tallene.",
        "Vi skal lige være helt sikre på at alle detaljer er på plads.",
        "Det giver rigtig god mening at dele opgaven op i mindre skridt.",
        "Tak for opdateringen, jeg kigger på det med det samme.",
    ],
    "danglish_da": [
        "Vi kørte en hurtig benchmark på den nye pipeline i går aftes.",
        "Jeg har lige opdateret vores pull request efter code review.",
        "Lad os synce kort på Slack inden vi laver en ny release.",
        "Det ser ud til at latency faldt markant efter vores caching fix.",
        "Husk at tjekke logs i staging før vi deployer til production.",
        "Vi mangler bare en enkelt unit test før vi kan merge til main.",
        "Kan du kigge på den nye API endpoint i vores backend repo?",
        "Det hele kører stabilt i Docker nu uden memory leaks.",
        "Vi tager det lige op på standup i morgen klokken ni.",
        "Jeg fik debugget problemet med vores webhook timeout.",
    ],
    "danglish_en": [
        "We just finished reviewing the pull request for the new release.",
        "Let's double-check the staging logs before we ship the update.",
        "The backend latency looks much better after we enabled caching.",
        "I pushed a quick fix to the branch and re-ran the test suite.",
        "Can we sync briefly after standup about the deployment plan?",
        "Everything is running smoothly in the container now.",
    ],
    "en": [
        "We discussed the quarterly priorities during this morning's call.",
        "Please send over the updated summary once you have reviewed the notes.",
        "That approach worked really well the last time we tested it.",
        "Let's cover the key action items first so we stay on schedule.",
        "I will follow up with the team right after lunch with the details.",
        "Thanks for the quick update, I am looking into it right now.",
        "We should make sure every detail is confirmed before moving forward.",
        "Breaking the project into smaller milestones makes it easier to track.",
    ],
}

PURE_DA_SUBSOURCE_WEIGHTS: Dict[str, float] = {
    "coral_conversation": 0.42,
    "coral_read_aloud": 0.24,
    "voxpopuli_da": 0.24,
    "nota": 0.10,
}

PURE_EN_SUBSOURCE_WEIGHTS: Dict[str, float] = {
    "voxpopuli_en_accented": 0.35,
    "earnings22": 0.25,
    "voxpopuli_en": 0.20,
    "cv17_en": 0.20,
}


def normalize_text(text: str) -> str:
    """Danish-safe ASR normalization: NFC, lowercase, preserves æ/ø/å and internal apostrophes."""
    s = unicodedata.normalize("NFC", text or "").lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = _PUNCT_SPACE_RE.sub(" ", s)
    s = _NON_WORD_RE.sub(" ", s)
    tokens = [tok.strip("'") for tok in s.split()]
    return " ".join(tok for tok in tokens if tok)


def stable_hash_unit(key: str) -> float:
    """Deterministic uniform float in [0.0, 1.0) derived from SHA-256."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def stable_hash_int(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def canonical_path(p: str) -> str:
    if not p:
        return ""
    return os.path.normpath(os.path.abspath(os.path.expanduser(p)))


def clean_optional_id(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "unknown", "n/a", "na", ""):
        return None
    return s


def canonical_sub_source(source: str, bucket: str) -> str:
    s = (source or "").strip().lower()
    if not s:
        return bucket
    if s == "voxpopuli_en_accented" or (s.startswith("voxpopuli_en_") and len(s) > len("voxpopuli_en_")):
        return "voxpopuli_en_accented"
    return s


def extract_english_terms(text: str, existing_terms: Optional[Sequence[str]] = None) -> List[str]:
    """Return provided English terms if present, else heuristically extract known English terms."""
    if existing_terms:
        cleaned = [str(t).strip() for t in existing_terms if str(t).strip()]
        if cleaned:
            return cleaned
    toks = normalize_text(text).split()
    out: List[str] = []
    for tok in toks:
        if tok in _DANISH_WORDS:
            continue
        if tok in _ENGLISH_TECH_TERMS:
            out.append(tok)
    return out


def extract_danish_terms(
    text: str,
    existing_terms: Optional[Sequence[str]] = None,
    english_terms: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Return manifest `danish_terms` if present, else extract unambiguous Danish tokens
    (words containing æ/ø/å or unambiguously Danish lexicon tokens, excluding English terms
    and cross-lingual homographs) for DTPR (Danish-Term Preservation Rate).
    """
    if existing_terms:
        cleaned = [str(t).strip() for t in existing_terms if str(t).strip()]
        if cleaned:
            return cleaned
    en_tok_set: Set[str] = set()
    for t in (english_terms or []):
        en_tok_set.update(normalize_text(str(t)).split())

    toks = normalize_text(text).split()
    out: List[str] = []
    for tok in toks:
        if tok in en_tok_set or tok in _ENGLISH_TECH_TERMS or tok in _ENGLISH_STARTER_WORDS:
            continue
        if any(ch in tok for ch in ("æ", "ø", "å")):
            out.append(tok)
        elif tok in _UNAMBIGUOUS_DANISH_WORDS:
            out.append(tok)
    return out


def is_english_leading_clause(text: str, english_terms: Sequence[str]) -> bool:
    """Detect whether the utterance opens with an English word/clause."""
    toks = normalize_text(text).split()
    if not toks:
        return False
    term_toks: Set[str] = set()
    for t in english_terms:
        term_toks.update(normalize_text(t).split())
    head = toks[:4]
    en_hits = 0
    da_hits = 0
    for tok in head:
        if any(ch in tok for ch in ("æ", "ø", "å")):
            da_hits += 2
        elif tok in _DANISH_WORDS and tok not in _ENGLISH_STARTER_WORDS:
            da_hits += 1
        elif tok in _ENGLISH_STARTER_WORDS or tok in _ENGLISH_TECH_TERMS or tok in term_toks:
            en_hits += 1
    first_is_en = (
        head[0] not in _DANISH_WORDS
        and not any(ch in head[0] for ch in ("æ", "ø", "å"))
        and (head[0] in _ENGLISH_STARTER_WORDS or head[0] in _ENGLISH_TECH_TERMS or head[0] in term_toks)
    )
    if first_is_en and en_hits >= 2 and da_hits == 0:
        return True
    if len(head) >= 3 and en_hits >= 3 and en_hits > da_hits:
        return True
    return False


def detect_en_to_da(row: Dict[str, Any]) -> bool:
    """Identify English-leading / EN->DA code-switched Danglish clips."""
    if not row.get("is_danglish"):
        return False
    cat = str(row.get("category") or row.get("cat") or "").lower()
    if "en_to_da" in cat or "en_lead" in cat or "english_lead" in cat:
        return True
    if str(row.get("dominant_lang") or "").lower().strip() == "en":
        return True
    if row.get("english_leading") is True:
        return True
    return is_english_leading_clause(row.get("text", ""), row.get("english_terms") or [])


def compute_english_affinity(row: Dict[str, Any]) -> Tuple[float, bool]:
    """
    Score a Danglish clip for primary `<|en|>` conditioning priority.
    Returns (score, is_explicit_or_clause_en_leading).
    """
    explicit_en = False
    for k in ("dominant_lang", "lang_label", "expected_lang", "language"):
        v = str(row.get(k) or "").lower().strip()
        if v == "en":
            explicit_en = True
    if row.get("english_leading") is True:
        explicit_en = True
    cat = str(row.get("category") or row.get("cat") or "").lower()
    if "en_to_da" in cat or "en_lead" in cat or "english_lead" in cat or "heavy_en" in cat:
        explicit_en = True

    text = row.get("text", "")
    en_terms = row.get("english_terms") or []
    clause_en = is_english_leading_clause(text, en_terms)

    toks = normalize_text(text).split()
    n_toks = max(len(toks), 1)
    term_word_count = sum(len(normalize_text(t).split()) for t in en_terms)
    en_word_hits = sum(
        1 for tok in toks
        if tok not in _DANISH_WORDS and (tok in _ENGLISH_STARTER_WORDS or tok in _ENGLISH_TECH_TERMS)
    )
    en_density = min(1.0, max(term_word_count, en_word_hits) / float(n_toks))

    score = 0.0
    if explicit_en:
        score += 100.0
    if clause_en:
        score += 50.0
    score += 20.0 * en_density + min(len(en_terms), 12) * 1.5
    return score, (explicit_en or clause_en)


def danglish_density_score(row: Dict[str, Any]) -> float:
    """Rank real Danglish clips for top-density multi-word upsampling priority."""
    en_terms = row.get("english_terms") or []
    n_terms = len(en_terms)
    has_multiword = any(len(normalize_text(t).split()) >= 2 for t in en_terms)
    conf = str(row.get("confidence") or "high").lower().strip()
    conf_bonus = 20.0 if conf == "high" else (5.0 if conf == "medium" else 0.0)
    raw_dscore = float(row.get("danglish_score") or 0.0)
    dur = float(row.get("duration_s") or 0.0)
    dur_bonus = 2.0 if 3.0 <= dur <= 22.0 else 0.0
    return conf_bonus + (8.0 if has_multiword else 0.0) + n_terms * 3.0 + raw_dscore + dur_bonus


def load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e
            records.append(obj)
    return records


def standardize_row(
    raw: Dict[str, Any],
    *,
    bucket: str,
    split: str,
    min_dur: float,
    max_dur: float,
    verify_audio: bool,
    force_is_danglish: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Normalize heterogeneous bucket manifests into a unified record schema."""
    clip_id = clean_optional_id(raw.get("clip_id") or raw.get("id"))
    audio_path = raw.get("audio_path") or raw.get("path") or raw.get("wav_path")
    text = raw.get("text") if raw.get("text") is not None else raw.get("reference")
    dur_val = raw.get("duration_s")

    if not clip_id or not audio_path or text is None:
        return None
    text_str = str(text).strip()
    if not text_str or not normalize_text(text_str):
        return None
    try:
        dur_s = float(dur_val)
    except (TypeError, ValueError):
        return None
    if not (min_dur <= dur_s <= max_dur):
        return None

    conf = str(raw.get("confidence") or "").lower().strip()
    if conf == "low":
        return None

    audio_str = str(audio_path).strip()
    if verify_audio and not os.path.exists(audio_str):
        return None

    raw_source = str(raw.get("source") or raw.get("podcast_or_dataset") or bucket).strip()
    sub_src = canonical_sub_source(raw_source, bucket)

    if force_is_danglish is not None:
        is_dg = force_is_danglish
    elif bucket == "synth_danglish":
        is_dg = True
    elif bucket in ("pure_da", "pure_en"):
        is_dg = False
    else:
        is_dg = bool(raw.get("is_danglish", False))

    en_terms = extract_english_terms(text_str, raw.get("english_terms")) if is_dg else []
    da_terms = extract_danish_terms(text_str, raw.get("danish_terms"), en_terms) if is_dg else []

    dom_lang = None
    for k in ("dominant_lang", "lang_label", "expected_lang", "language", "lang"):
        v = str(raw.get(k) or "").lower().strip()
        if v in ("da", "en"):
            dom_lang = v
            break
    if dom_lang is None:
        dom_lang = "en" if bucket == "pure_en" else "da"

    speaker_id = clean_optional_id(raw.get("speaker_id") or raw.get("speaker_or_show_id"))
    show_slug = clean_optional_id(raw.get("show_slug") or raw.get("podcast_slug"))
    if speaker_id is None and show_slug is not None:
        speaker_id = show_slug
    episode_id = clean_optional_id(raw.get("episode_id"))

    actual_bucket = bucket
    if bucket == "podcast":
        actual_bucket = "podcast_danglish" if is_dg else "podcast_da"

    cat = clean_optional_id(raw.get("category") or raw.get("cat"))

    rec: Dict[str, Any] = {
        "clip_id": clip_id,
        "sample_id": clip_id,
        "audio_path": audio_str,
        "duration_s": round(dur_s, 4),
        "text": text_str,
        "bucket": actual_bucket,
        "source": raw_source,
        "sub_source": sub_src,
        "split": split,
        "dominant_lang": dom_lang,
        "is_danglish": is_dg,
        "is_silence": bool(raw.get("is_silence", False)),
        "english_terms": en_terms,
        "danish_terms": da_terms,
        "english_leading": bool(raw.get("english_leading", False)),
        "category": cat,
        "confidence": conf or None,
        "danglish_score": float(raw["danglish_score"]) if raw.get("danglish_score") is not None else None,
        "speaker_id": speaker_id,
        "show_slug": show_slug,
        "episode_id": episode_id,
        "start_s": float(raw["start_s"]) if raw.get("start_s") is not None else None,
        "is_upsampled": False,
        "upsample_copy": 1,
        "is_dual_conditioned": False,
        "dual_cond_direction": None,
    }
    rec["is_en_to_da"] = detect_en_to_da(rec)
    if rec["is_en_to_da"]:
        rec["english_leading"] = True
    return rec


def load_podcast_files(
    paths: Sequence[str],
    *,
    split: str,
    min_dur: float,
    max_dur: float,
    verify_audio: bool,
) -> List[Dict[str, Any]]:
    """Load one or more podcast manifests (e.g. accepted.jsonl + accepted_danglish.jsonl) deduplicated by clip_id."""
    by_id: Dict[str, Dict[str, Any]] = {}
    for p_str in paths:
        p = Path(p_str).expanduser()
        is_dg_file = "danglish" in p.name.lower()
        for raw in load_jsonl_records(p):
            rec = standardize_row(
                raw,
                bucket="podcast",
                split=split,
                min_dur=min_dur,
                max_dur=max_dur,
                verify_audio=verify_audio,
                force_is_danglish=True if is_dg_file else None,
            )
            if rec is None:
                continue
            cid = rec["clip_id"]
            if cid not in by_id:
                by_id[cid] = rec
            else:
                existing = by_id[cid]
                if rec["is_danglish"] and not existing["is_danglish"]:
                    existing["is_danglish"] = True
                    existing["bucket"] = "podcast_danglish"
                if len(rec["english_terms"]) > len(existing["english_terms"]):
                    existing["english_terms"] = rec["english_terms"]
                if len(rec["danish_terms"]) > len(existing["danish_terms"]):
                    existing["danish_terms"] = rec["danish_terms"]
                existing["is_en_to_da"] = detect_en_to_da(existing)
    return list(by_id.values())


def sample_group_hours(
    rows: List[Dict[str, Any]],
    target_hours: float,
    rng: random.Random,
    stratify_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Sample clips without replacement up to target_hours, optionally round-robin stratified by stratify_key."""
    if target_hours <= 0.0 or not rows:
        return []
    target_sec = target_hours * 3600.0
    total_sec = sum(r["duration_s"] for r in rows)
    if total_sec <= target_sec + 1e-6:
        return list(rows)

    if stratify_key:
        subgroups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            subgroups[str(r.get(stratify_key) or "default")].append(r)
        ordered_keys = sorted(subgroups.keys())
        for k in ordered_keys:
            subgroups[k].sort(key=lambda x: x["clip_id"])
            rng.shuffle(subgroups[k])
        ordered: List[Dict[str, Any]] = []
        idx = 0
        while True:
            added = False
            for k in ordered_keys:
                if idx < len(subgroups[k]):
                    ordered.append(subgroups[k][idx])
                    added = True
            if not added:
                break
            idx += 1
    else:
        ordered = sorted(rows, key=lambda x: x["clip_id"])
        rng.shuffle(ordered)

    picked: List[Dict[str, Any]] = []
    acc_sec = 0.0
    for r in ordered:
        if acc_sec >= target_sec:
            break
        picked.append(r)
        acc_sec += r["duration_s"]
    return picked


def water_fill_sample_by_hours(
    rows: List[Dict[str, Any]],
    target_hours: float,
    *,
    group_key: str,
    weights: Optional[Dict[str, float]],
    rng: random.Random,
    inner_stratify_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Water-filling sampling across sub-sources, smoothly redistributing surplus headroom."""
    if target_hours <= 0.0 or not rows:
        return []
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(group_key) or "default")].append(r)

    avail_hrs = {g: sum(x["duration_s"] for x in items) / 3600.0 for g, items in groups.items()}
    total_avail = sum(avail_hrs.values())
    if total_avail <= target_hours + 1e-6:
        return list(rows)

    raw_w: Dict[str, float] = {}
    default_w = 1.0 / max(len(groups), 1)
    for g in sorted(groups.keys()):
        raw_w[g] = float(weights.get(g, default_w)) if weights else default_w

    alloc: Dict[str, float] = {g: 0.0 for g in groups}
    remaining = target_hours
    active = set(groups.keys())

    while active and remaining > 1e-6:
        w_sum = sum(raw_w[g] for g in active)
        if w_sum <= 0:
            break
        saturated = []
        for g in sorted(active):
            share = remaining * (raw_w[g] / w_sum)
            headroom = avail_hrs[g] - alloc[g]
            if headroom <= share + 1e-9:
                alloc[g] += headroom
                saturated.append(g)
        if saturated:
            remaining = max(0.0, target_hours - sum(alloc.values()))
            for g in saturated:
                active.remove(g)
        else:
            for g in sorted(active):
                alloc[g] += remaining * (raw_w[g] / w_sum)
            remaining = 0.0

    selected: List[Dict[str, Any]] = []
    for g in sorted(groups.keys()):
        s_key = inner_stratify_key if (inner_stratify_key and g == "voxpopuli_en_accented") else None
        selected.extend(sample_group_hours(groups[g], alloc[g], rng, stratify_key=s_key))
    return selected


def sample_podcast_bucket(
    rows: List[Dict[str, Any]],
    target_hours: float,
    *,
    max_upsample: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """
    Real Multi-Teacher Danglish + Conversational Tech Danish podcast bucket:
      1. Prioritize ALL clean `is_danglish == True` clips first.
      2. If Danglish hours are below the Danglish target (up to 75% of podcast budget when clean DA
         podcast clips exist, or 100% if only Danglish clips exist), upsample top-density multi-word
         Danglish clips up to `max_upsample` (default 2x).
      3. Fill remaining podcast budget with clean conversational tech Danish podcast clips balanced
         across `show_slug`.
    """
    if target_hours <= 0.0 or not rows:
        return []
    dg_rows = [r for r in rows if r["is_danglish"]]
    da_rows = [r for r in rows if not r["is_danglish"]]

    dg_rows.sort(key=lambda r: (-danglish_density_score(r), r["clip_id"]))

    picked: List[Dict[str, Any]] = []
    acc_hrs = 0.0

    for r in dg_rows:
        if acc_hrs >= target_hours:
            break
        picked.append(dict(r))
        acc_hrs += r["duration_s"] / 3600.0

    if max_upsample > 1 and acc_hrs < target_hours and dg_rows:
        dg_upsample_ceiling = target_hours if not da_rows else max(acc_hrs, target_hours * 0.75)
        multi_candidates = [
            r for r in dg_rows
            if len(r.get("english_terms") or []) >= 2
            or any(len(normalize_text(t).split()) >= 2 for t in (r.get("english_terms") or []))
        ]
        if not multi_candidates:
            multi_candidates = dg_rows[: max(1, len(dg_rows) // 2)]

        for copy_idx in range(2, max_upsample + 1):
            for r in multi_candidates:
                if acc_hrs >= dg_upsample_ceiling or acc_hrs >= target_hours:
                    break
                dup = dict(r)
                dup["is_upsampled"] = True
                dup["upsample_copy"] = copy_idx
                picked.append(dup)
                acc_hrs += dup["duration_s"] / 3600.0

    rem_hrs = max(0.0, target_hours - acc_hrs)
    if rem_hrs > 1e-4 and da_rows:
        da_picked = water_fill_sample_by_hours(
            da_rows,
            rem_hrs,
            group_key="show_slug",
            weights=None,
            rng=rng,
        )
        picked.extend(dict(r) for r in da_picked)

    return picked


def _load_wav_16k(audio_path: str) -> np.ndarray:
    wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def _apply_edge_fade(wav: np.ndarray, fade_ms: float = 10.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply smooth raised-cosine (Hann) fade-in and fade-out at splice edges to prevent clicks."""
    n_fade = min(int(round(fade_ms * sr / 1000.0)), len(wav) // 4)
    if n_fade <= 1:
        return wav.copy()
    out = wav.astype(np.float32, copy=True)
    ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_fade, dtype=np.float32)))).astype(np.float32)
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def _generate_colored_noise(n_samples: int, target_rms: float, rng_np: np.random.Generator, profile: str = "pink") -> np.ndarray:
    """Generate realistic zero-DC ambient room-tone / pink-noise / quiet-mic silence at exact target RMS."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
    white = rng_np.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    if profile == "pink":
        # 1/f power spectrum (amplitude ~ 1/sqrt(f))
        shape = np.ones_like(freqs)
        shape[1:] = 1.0 / np.sqrt(np.maximum(freqs[1:], 20.0))
        shape[0] = 0.0
        sig = np.fft.irfft(spec * shape, n=n_samples)
    elif profile == "brown_room":
        # Gentle low-pass room-tone / HVAC rumble
        shape = np.ones_like(freqs)
        shape[1:] = 1.0 / np.maximum(freqs[1:], 35.0)
        shape[0] = 0.0
        sig = np.fft.irfft(spec * shape, n=n_samples)
    else:
        # Quiet thermal mic hiss + ultra-subtle 50 Hz European mains floor
        shape = np.ones_like(freqs)
        shape[0] = 0.0
        sig = np.fft.irfft(spec * shape, n=n_samples)
        t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
        hum_phase = float(rng_np.uniform(0.0, 2.0 * np.pi))
        sig = sig + 0.15 * np.std(sig) * np.sin(2.0 * np.pi * 50.0 * t + hum_phase)

    sig = sig.astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(sig * sig)))
    if cur_rms > 1e-12:
        sig = sig * (float(target_rms) / cur_rms)
    sig = _apply_edge_fade(sig, fade_ms=10.0)
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


def _rms_match_pair(wav_a: np.ndarray, wav_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Match two speech clips to the same RMS (within <0.5 dB, strictly <1.0 dB) with peak safety.
    Returns peak-safe, 10ms edge-faded float32 waveforms.
    """
    rms_a = max(float(np.sqrt(np.mean(wav_a * wav_a))), 1e-4)
    rms_b = max(float(np.sqrt(np.mean(wav_b * wav_b))), 1e-4)
    # Geometric mean clamped to natural speech loudness
    target_rms = float(np.clip(np.sqrt(rms_a * rms_b), 0.025, 0.12))
    gain_a = target_rms / rms_a
    gain_b = target_rms / rms_b

    a = wav_a * gain_a
    b = wav_b * gain_b

    # If either clip exceeds peak ceiling 0.94, scale BOTH equally so their RMS ratio stays 0.0 dB!
    peak_max = max(float(np.max(np.abs(a))) if len(a) else 0.0, float(np.max(np.abs(b))) if len(b) else 0.0)
    if peak_max > 0.94:
        backoff = 0.94 / peak_max
        a = a * backoff
        b = b * backoff

    return _apply_edge_fade(a, fade_ms=10.0), _apply_edge_fade(b, fade_ms=10.0)


def _is_clean_stitch_candidate(r: Dict[str, Any], min_dur: float, max_dur: float) -> bool:
    dur = float(r.get("duration_s") or 0.0)
    if not (min_dur <= dur <= max_dur):
        return False
    t = str(r.get("text") or "").strip()
    if len(t) < 8 or not t.endswith((".", "?")):
        return False
    # Exclude ALL-CAPS transcripts or single-word fragments
    if not any(ch.islower() for ch in t) or len(normalize_text(t).split()) < 3:
        return False
    return True


def build_stitched_real_danglish(
    en_train_pool: List[Dict[str, Any]],
    da_train_pool: List[Dict[str, Any]],
    *,
    target_eff_hours: float,
    out_wav_dir: Path,
    min_dur: float = 3.0,
    max_dur: float = 9.0,
    max_total_dur: float = 22.0,
    pause_min_ms: int = 300,
    pause_max_ms: int = 450,
    dual_cond_ratio: float = 0.50,
    seed: int = 42,
    skip_audio_check: bool = False,
) -> List[Dict[str, Any]]:
    """
    Build real-human-voice sentence-boundary cross-language stitched clips strictly from TRAIN pools:
      - Pairs 1 clean punctuated EN train clip (3-9s, ends with ./?) + 300-450ms natural low-level noise pause
        + 1 clean punctuated DA train clip (3-9s, ends with ./?), RMS-matched within 1 dB, 10ms fade edges, <=22s.
      - Half EN -> DA (primary <|en|>, `dual_cond_ratio` also dual-conditioned under <|da|>)
      - Half DA -> EN (primary <|da|>, `dual_cond_ratio` also dual-conditioned under <|en|>)
      - Saves 16 kHz mono PCM_16 WAVs into `out_wav_dir` when source WAVs exist on disk.
    """
    if target_eff_hours <= 0.0 or not en_train_pool or not da_train_pool:
        return []

    en_cands = [r for r in en_train_pool if _is_clean_stitch_candidate(r, min_dur, max_dur)]
    da_cands = [r for r in da_train_pool if _is_clean_stitch_candidate(r, min_dur, max_dur)]
    if not en_cands or not da_cands:
        return []

    rng = random.Random(seed + 4242)
    rng_np = np.random.default_rng(seed + 4242)
    en_cands.sort(key=lambda x: x["clip_id"])
    da_cands.sort(key=lambda x: x["clip_id"])
    rng.shuffle(en_cands)
    rng.shuffle(da_cands)

    # Account for dual_cond_ratio expansion (e.g., 50% dual-cond -> 1.5x effective hours)
    base_target_sec = (target_eff_hours * 3600.0) / (1.0 + max(0.0, dual_cond_ratio))
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    base_rows: List[Dict[str, Any]] = []
    acc_sec = 0.0
    n_pairs = min(len(en_cands), len(da_cands))
    pair_idx = 0
    en_i = 0
    da_i = 0

    # Allow cycling with shifted pairing if target requires more pairs than min(len(en), len(da)),
    # while never pairing the exact same (en_id, da_id) twice!
    used_pairs: Set[Tuple[str, str]] = set()
    max_attempts = max(n_pairs * 4, 200)
    attempts = 0

    while acc_sec < base_target_sec and attempts < max_attempts:
        attempts += 1
        en_r = en_cands[en_i % len(en_cands)]
        da_r = da_cands[(da_i + (en_i // len(en_cands))) % len(da_cands)]
        en_i += 1
        da_i += 1

        pk = (en_r["clip_id"], da_r["clip_id"])
        if pk in used_pairs:
            continue
        pause_ms = rng.randint(pause_min_ms, pause_max_ms)
        pause_s = pause_ms / 1000.0
        est_total = en_r["duration_s"] + da_r["duration_s"] + pause_s
        if est_total > max_total_dur:
            continue

        both_exist = os.path.exists(en_r["audio_path"]) and os.path.exists(da_r["audio_path"])
        if not both_exist and not skip_audio_check:
            continue

        used_pairs.add(pk)
        direction = "en_to_da" if (pair_idx % 2 == 0) else "da_to_en"
        first_r, second_r = (en_r, da_r) if direction == "en_to_da" else (da_r, en_r)

        clip_id = f"stitch_{direction}_{pair_idx:05d}"
        wav_path = out_wav_dir / f"{clip_id}.wav"

        if both_exist:
            wa = _load_wav_16k(first_r["audio_path"])
            wb = _load_wav_16k(second_r["audio_path"])
            wa_m, wb_m = _rms_match_pair(wa, wb)
            pause_samples = int(round(pause_s * SAMPLE_RATE))
            pause_rms = float(rng_np.uniform(0.0005, 0.0014))
            pause_wav = _generate_colored_noise(pause_samples, pause_rms, rng_np, profile="pink")
            stitched = np.concatenate([wa_m, pause_wav, wb_m]).astype(np.float32)
            actual_dur = len(stitched) / float(SAMPLE_RATE)
            if actual_dur > max_total_dur:
                continue
            sf.write(str(wav_path), np.clip(stitched, -0.98, 0.98), SAMPLE_RATE, subtype="PCM_16")
        else:
            actual_dur = est_total

        en_txt = en_r["text"].strip()
        da_txt = da_r["text"].strip()
        full_txt = f"{en_txt} {da_txt}" if direction == "en_to_da" else f"{da_txt} {en_txt}"

        # Extract meaningful English & Danish terms from their respective segments
        en_seg_toks = [t for t in normalize_text(en_txt).split() if len(t) >= 3 and t not in _DANISH_WORDS]
        en_terms = extract_english_terms(en_txt) or en_seg_toks[:6]
        da_terms = extract_danish_terms(da_txt, None, en_terms)

        spk_a = first_r.get("speaker_id") or "spkA"
        spk_b = second_r.get("speaker_id") or "spkB"
        primary_lang = "en" if direction == "en_to_da" else "da"

        rec: Dict[str, Any] = {
            "clip_id": clip_id,
            "sample_id": clip_id,
            "audio_path": str(wav_path),
            "duration_s": round(actual_dur, 4),
            "text": full_txt,
            "bucket": "stitched_real_danglish",
            "source": "real_voice_stitched",
            "sub_source": f"stitched_{direction}",
            "split": "train",
            "dominant_lang": primary_lang,
            "whisper_lang": primary_lang,
            "is_danglish": True,
            "is_silence": False,
            "is_en_to_da": (direction == "en_to_da"),
            "english_leading": (direction == "en_to_da"),
            "category": f"stitched_{direction}",
            "english_terms": en_terms,
            "danish_terms": da_terms,
            "speaker_id": f"stitch__{spk_a}__{spk_b}",
            "source_clip_ids": [en_r["clip_id"], da_r["clip_id"]],
            "source_speaker_ids": [s for s in (en_r.get("speaker_id"), da_r.get("speaker_id")) if s],
            "show_slug": None,
            "episode_id": None,
            "pause_ms": pause_ms,
            "stitch_direction": direction,
            "is_upsampled": False,
            "upsample_copy": 1,
            "is_dual_conditioned": False,
            "dual_cond_direction": None,
        }
        base_rows.append(rec)
        acc_sec += actual_dur
        pair_idx += 1

    # Symmetric 50% dual-conditioning on BOTH stitched EN->DA (add <|da|>) and stitched DA->EN (add <|en|>)!
    twins: List[Dict[str, Any]] = []
    if dual_cond_ratio > 0.0:
        for direction, alt_lang in (("en_to_da", "da"), ("da_to_en", "en")):
            dir_rows = [r for r in base_rows if r["stitch_direction"] == direction]
            k = int(round(len(dir_rows) * dual_cond_ratio))
            ranked = sorted(dir_rows, key=lambda x: stable_hash_unit(f"stitch_dual:{seed}:{x['clip_id']}"))
            for src in ranked[:k]:
                twin = dict(src)
                twin["whisper_lang"] = alt_lang
                twin["is_dual_conditioned"] = True
                twin["dual_cond_direction"] = direction
                twins.append(twin)

    return base_rows + twins


def build_silence_grounding_rows(
    *,
    target_hours: float,
    out_wav_dir: Path,
    min_dur: float = 3.0,
    max_dur: float = 10.0,
    codictate_prompt_ratio: float = 0.40,
    context_prompt_ratio: float = 0.10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Generate ambient room-tone / pink-noise / quiet-mic silence WAVs (rms 0.0001..0.003, 3-10s)
    labeled `is_silence=True, text=""`, split 50/50 across <|da|> and <|en|>, with 40% carrying
    Codictate's DICTATION_PROMPT to eliminate prompt-echo & silence hallucinations!
    """
    if target_hours <= 0.0:
        return []

    out_wav_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 9091)
    rng_np = np.random.default_rng(seed + 9091)
    profiles = ("pink", "brown_room", "mic_hiss")

    target_sec = target_hours * 3600.0
    acc_sec = 0.0
    rows: List[Dict[str, Any]] = []
    idx = 0

    while acc_sec < target_sec:
        dur_s = round(rng.uniform(min_dur, max_dur), 2)
        n_samples = int(round(dur_s * SAMPLE_RATE))
        # Log-uniform RMS strictly within [0.00015, 0.0028] (guaranteed inside [0.0001, 0.003] after PCM_16!)
        log_rms = rng.uniform(float(np.log(0.00015)), float(np.log(0.0028)))
        target_rms = float(np.exp(log_rms))
        prof = profiles[idx % len(profiles)]
        wav = _generate_colored_noise(n_samples, target_rms, rng_np, profile=prof)

        clip_id = f"silence_tr_{idx:05d}"
        wav_path = out_wav_dir / f"{clip_id}.wav"
        sf.write(str(wav_path), wav, SAMPLE_RATE, subtype="PCM_16")
        actual_rms = float(np.sqrt(np.mean(wav * wav)))

        lang = "da" if (idx % 2 == 0) else "en"
        u = stable_hash_unit(f"sil_prompt:{seed}:{clip_id}")
        if u < codictate_prompt_ratio:
            pmode = "codictate_prompt"
            ptext = DICTATION_PROMPT[lang]
        elif u < codictate_prompt_ratio + context_prompt_ratio:
            pmode = "context_prompt"
            pool = CURATED_CONTEXT_PROMPTS["da" if lang == "da" else "en"]
            ptext = pool[stable_hash_int(f"sil_ctx:{seed}:{clip_id}") % len(pool)]
        else:
            pmode = "none"
            ptext = ""

        rows.append({
            "clip_id": clip_id,
            "sample_id": f"{clip_id}__{lang}__r1",
            "audio_path": str(wav_path),
            "duration_s": round(n_samples / float(SAMPLE_RATE), 4),
            "rms": round(actual_rms, 6),
            "noise_profile": prof,
            "text": "",
            "bucket": "silence_grounding",
            "source": "ambient_silence",
            "sub_source": prof,
            "split": "train",
            "dominant_lang": lang,
            "whisper_lang": lang,
            "is_danglish": False,
            "is_silence": True,
            "is_en_to_da": False,
            "english_leading": (lang == "en"),
            "category": "silence_grounding",
            "english_terms": [],
            "danish_terms": [],
            "prompt_mode": pmode,
            "prompt_text": ptext,
            "speaker_id": None,
            "show_slug": None,
            "episode_id": None,
            "is_upsampled": False,
            "upsample_copy": 1,
            "is_dual_conditioned": False,
            "dual_cond_direction": None,
        })
        acc_sec += n_samples / float(SAMPLE_RATE)
        idx += 1

    return rows


def assign_whisper_langs(
    rows: List[Dict[str, Any]],
    *,
    en_danglish_ratio: float,
    seed: int,
) -> None:
    """Assign primary `whisper_lang` ('da' or 'en') and `english_leading` in-place."""
    danglish_indices: List[int] = []

    for idx, r in enumerate(rows):
        b = r["bucket"]
        if b == "pure_da":
            r["whisper_lang"] = "da"
            r["english_leading"] = False
            r["is_en_to_da"] = False
        elif b == "pure_en":
            r["whisper_lang"] = "en"
            r["english_leading"] = True
            r["is_en_to_da"] = False
        elif b == "podcast_da":
            r["whisper_lang"] = "en" if r.get("dominant_lang") == "en" else "da"
            r["english_leading"] = r["whisper_lang"] == "en"
            r["is_en_to_da"] = False
        else:
            danglish_indices.append(idx)

    if not danglish_indices:
        return

    scored: List[Tuple[float, float, int, bool]] = []
    explicit_count = 0
    for idx in danglish_indices:
        r = rows[idx]
        aff, is_en_lead = compute_english_affinity(r)
        r["english_leading"] = is_en_lead
        r["is_en_to_da"] = detect_en_to_da(r)
        if is_en_lead and (str(r.get("dominant_lang") or "").lower() == "en" or r["is_en_to_da"]):
            explicit_count += 1
        tiebreak = stable_hash_unit(f"lang:{seed}:{r['clip_id']}:r{r.get('upsample_copy', 1)}")
        scored.append((aff, tiebreak, idx, is_en_lead))

    scored.sort(key=lambda t: (-t[0], -t[1]))
    target_n_en = int(round(len(danglish_indices) * en_danglish_ratio))
    max_n_en = max(target_n_en, min(explicit_count, int(round(len(danglish_indices) * max(en_danglish_ratio, 0.25)))))
    n_en = min(len(danglish_indices), max(target_n_en, min(explicit_count, max_n_en)))

    en_selected: Set[int] = {t[2] for t in scored[:n_en]}
    for idx in danglish_indices:
        rows[idx]["whisper_lang"] = "en" if idx in en_selected else "da"


def assign_unique_sample_ids(rows: List[Dict[str, Any]]) -> None:
    """Assign strictly unique `sample_id` per `(clip_id, whisper_lang, rep)` tuple."""
    counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for r in rows:
        key = (r["clip_id"], r["whisper_lang"])
        counts[key] += 1
        rep = counts[key]
        r["rep"] = rep
        r["sample_id"] = f"{r['clip_id']}__{r['whisper_lang']}__r{rep}"


def add_symmetric_dual_conditioning(
    rows: List[Dict[str, Any]],
    *,
    dual_cond_da_to_en: float,
    dual_cond_en_to_da: float,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Symmetric Dual-Language Conditioning (training split ONLY):
      - For primary Danglish clips (`is_danglish == True`, `upsample_copy == 1`):
        * `whisper_lang == "da"` (Danish-leading / inline Danglish):
          `dual_cond_da_to_en` fraction ALSO gets a twin training entry with `whisper_lang="en"`.
        * `whisper_lang == "en"` or `is_en_to_da` / `dominant_lang == "en"`:
          `dual_cond_en_to_da` fraction ALSO gets a twin training entry with `whisper_lang="da"`.
      - Stratified by `bucket` so BOTH real podcast Danglish AND synthetic Danglish achieve exact
        target dual-conditioning rates!
    """
    if dual_cond_da_to_en <= 0.0 and dual_cond_en_to_da <= 0.0:
        return list(rows)

    # Group unique primary Danglish clips by (bucket, direction)
    da_primary_by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    en_primary_by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_primary: Set[str] = set()

    for r in rows:
        if not r.get("is_danglish"):
            continue
        cid = r["clip_id"]
        if cid in seen_primary or r.get("upsample_copy", 1) > 1:
            continue
        seen_primary.add(cid)
        if r["whisper_lang"] == "en":
            en_primary_by_bucket[r["bucket"]].append(r)
        else:
            da_primary_by_bucket[r["bucket"]].append(r)

    twins: List[Dict[str, Any]] = []

    # 1. DA -> EN twins: teach <|en|> to preserve Danish + English verbatim instead of translating!
    if dual_cond_da_to_en > 0.0:
        for b, items in sorted(da_primary_by_bucket.items()):
            # Prioritize high-density multi-word & clause-switch Danglish with deterministic hash tie-break
            ranked = sorted(
                items,
                key=lambda x: (
                    -danglish_density_score(x),
                    stable_hash_unit(f"dual_da2en:{seed}:{x['clip_id']}"),
                ),
            )
            k = int(round(len(ranked) * dual_cond_da_to_en))
            for src in ranked[:k]:
                twin = dict(src)
                twin["whisper_lang"] = "en"
                twin["is_dual_conditioned"] = True
                twin["dual_cond_direction"] = "da_to_en"
                twin["is_upsampled"] = False
                twins.append(twin)

    # 2. EN -> DA twins: teach <|da|> to keep English openings & clauses verbatim in en_to_da clips!
    if dual_cond_en_to_da > 0.0:
        for b, items in sorted(en_primary_by_bucket.items()):
            ranked = sorted(
                items,
                key=lambda x: (
                    0 if x.get("is_en_to_da") else 1,
                    -len(x.get("danish_terms") or []),
                    stable_hash_unit(f"dual_en2da:{seed}:{x['clip_id']}"),
                ),
            )
            k = int(round(len(ranked) * dual_cond_en_to_da))
            for src in ranked[:k]:
                twin = dict(src)
                twin["whisper_lang"] = "da"
                twin["is_dual_conditioned"] = True
                twin["dual_cond_direction"] = "en_to_da"
                twin["is_upsampled"] = False
                twins.append(twin)

    return list(rows) + twins


def trim_context_text(text: str, max_chars: int = 160) -> str:
    """Trim context prompt cleanly to <= max_chars without cutting mid-word."""
    s = " ".join((text or "").strip().split())
    if len(s) <= max_chars:
        return s
    parts = re.split(r"(?<=[.!?])\s+", s)
    if len(parts) > 1 and 20 <= len(parts[-1]) <= max_chars:
        return parts[-1]
    cut = s[:max_chars].rsplit(" ", 1)[0].strip()
    return cut if cut else s[:max_chars]


def build_within_split_context_map(rows: List[Dict[str, Any]]) -> Dict[str, str]:
    """Build `clip_id -> previous clip text` strictly within the SAME split & same episode/show."""
    by_episode: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        ep = r.get("episode_id")
        show = r.get("show_slug") or r.get("speaker_id")
        if ep and show:
            by_episode[(show, ep)].append(r)

    prev_map: Dict[str, str] = {}
    for _, ep_rows in by_episode.items():
        unique_clips: Dict[str, Dict[str, Any]] = {}
        for r in ep_rows:
            unique_clips.setdefault(r["clip_id"], r)
        ordered = sorted(
            unique_clips.values(),
            key=lambda x: (x["start_s"] if x.get("start_s") is not None else float("inf"), x["clip_id"]),
        )
        for i in range(1, len(ordered)):
            prev_txt = ordered[i - 1]["text"]
            cur_txt = ordered[i]["text"]
            if normalize_text(prev_txt) != normalize_text(cur_txt):
                prev_map[ordered[i]["clip_id"]] = trim_context_text(prev_txt)
    return prev_map


def assign_prompts(
    rows: List[Dict[str, Any]],
    *,
    seed: int,
    codictate_ratio: float,
    context_ratio: float,
) -> None:
    """
    Deterministically assign `prompt_mode` & `prompt_text` per unique `sample_id`:
      - [0, codictate_ratio)                  -> codictate_prompt (`DICTATION_PROMPT[whisper_lang]`)
      - [codictate_ratio, codictate+context)  -> context_prompt (in-split prev clip or curated sentence)
      - [codictate+context, 1.0)              -> none ("")
    """
    prev_map = build_within_split_context_map(rows)

    for r in rows:
        if r.get("is_silence") and r.get("prompt_mode") is not None:
            continue
        u = stable_hash_unit(f"prompt:{seed}:{r['sample_id']}")
        lang = r["whisper_lang"]
        if u < codictate_ratio:
            r["prompt_mode"] = "codictate_prompt"
            r["prompt_text"] = DICTATION_PROMPT[lang]
        elif u < codictate_ratio + context_ratio:
            r["prompt_mode"] = "context_prompt"
            prev = prev_map.get(r["clip_id"])
            if prev:
                r["prompt_text"] = prev
            else:
                if r["is_danglish"]:
                    pool = CURATED_CONTEXT_PROMPTS["danglish_en" if lang == "en" else "danglish_da"]
                elif lang == "en":
                    pool = CURATED_CONTEXT_PROMPTS["en"]
                else:
                    pool = CURATED_CONTEXT_PROMPTS["da"]
                pick_idx = stable_hash_int(f"ctxpool:{seed}:{r['sample_id']}") % len(pool)
                r["prompt_text"] = pool[pick_idx]
        else:
            r["prompt_mode"] = "none"
            r["prompt_text"] = ""


def build_val_eval_subset(
    val_rows: List[Dict[str, Any]],
    *,
    n_real_dg: int,
    n_synth_dg: int,
    n_da: int,
    n_en: int,
    min_en_to_da_synth: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Build a compact, balanced validation eval subset (default 180 clips):
      - 60 real Danglish (prioritizing any en_to_da real Danglish clips first, stratified across shows)
      - 30 synth Danglish (guaranteeing dedicated `en_to_da` clips when present in `val_synth.jsonl`!)
      - 45 pure DA (stratified across sub_source)
      - 45 pure/accented EN (stratified across sub_source)
    Preserves `category`, `english_terms`, `danish_terms`, `is_en_to_da`, `english_leading`.
    """
    rng = random.Random(seed + 7919)

    def pick_stratified(cands: List[Dict[str, Any]], k: int, key: str) -> List[Dict[str, Any]]:
        if k <= 0 or not cands:
            return []
        if len(cands) <= k:
            return list(cands)
        by_g: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in cands:
            by_g[str(c.get(key) or "default")].append(c)
        gkeys = sorted(by_g.keys())
        for gk in gkeys:
            by_g[gk].sort(key=lambda x: x["clip_id"])
            rng.shuffle(by_g[gk])
        out: List[Dict[str, Any]] = []
        idx = 0
        while len(out) < k:
            progressed = False
            for gk in gkeys:
                if idx < len(by_g[gk]) and len(out) < k:
                    out.append(by_g[gk][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        return out

    real_dg = [r for r in val_rows if r["bucket"] == "podcast_danglish"]
    real_da = [r for r in val_rows if r["bucket"] == "podcast_da"]
    synth_dg = [r for r in val_rows if r["bucket"] == "synth_danglish"]
    pure_da = [r for r in val_rows if r["bucket"] == "pure_da"]
    pure_en = [r for r in val_rows if r["bucket"] == "pure_en"]

    # Real Danglish: include any en_to_da clips first (up to n_real_dg // 3), then stratify the rest
    real_en2da = [r for r in real_dg if r.get("is_en_to_da")]
    real_other = [r for r in real_dg if not r.get("is_en_to_da")]
    picked_real_en2da = pick_stratified(real_en2da, min(len(real_en2da), max(1, n_real_dg // 3)), "show_slug")
    picked_real_dg = picked_real_en2da + pick_stratified(real_other, max(0, n_real_dg - len(picked_real_en2da)), "show_slug")
    if len(picked_real_dg) < n_real_dg and real_da:
        picked_real_dg.extend(pick_stratified(real_da, n_real_dg - len(picked_real_dg), "show_slug"))

    # Synthetic Danglish: guarantee dedicated `en_to_da` clips (up to min_en_to_da_synth, capped at n_synth_dg // 2)
    synth_en2da = [r for r in synth_dg if r.get("is_en_to_da")]
    synth_other = [r for r in synth_dg if not r.get("is_en_to_da")]
    en2da_quota = min(len(synth_en2da), min(min_en_to_da_synth, max(1, n_synth_dg // 2))) if n_synth_dg > 0 else 0
    picked_synth_en2da = pick_stratified(synth_en2da, en2da_quota, "category")
    picked_synth_rest = pick_stratified(synth_other, max(0, n_synth_dg - len(picked_synth_en2da)), "category")
    picked_synth = picked_synth_en2da + picked_synth_rest
    if len(picked_synth) < n_synth_dg:
        already = {r["clip_id"] for r in picked_synth}
        leftover = [r for r in synth_dg if r["clip_id"] not in already]
        picked_synth.extend(pick_stratified(leftover, n_synth_dg - len(picked_synth), "category"))

    picked_da = pick_stratified(pure_da, n_da, "sub_source")
    picked_en = pick_stratified(pure_en, n_en, "sub_source")

    subset = picked_real_dg + picked_synth + picked_da + picked_en
    return [dict(r, expected_lang=r["whisper_lang"]) for r in subset]


def extract_entity_ids(row: Dict[str, Any]) -> Set[str]:
    """Collect all speaker/show identifiers on a row for strict leakage checking."""
    ids: Set[str] = set()
    for k in ("speaker_id", "show_slug", "speaker_or_show_id", "podcast_slug"):
        val = clean_optional_id(row.get(k))
        if val is not None:
            ids.add(val)
    return ids


def audit_zero_leakage(
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    eval_manifests: Dict[str, List[Dict[str, Any]]],
    *,
    max_synth_ratio: float,
) -> Dict[str, Any]:
    """
    Hard Zero-Leakage & Hygiene Audit. Raises AssertionError immediately on ANY violation:
      1. clip_id overlap
      2. canonical audio_path overlap
      3. speaker_id / show_slug / speaker_or_show_id overlap
      4. exact normalized text overlap
      5. train context_prompt leaking val/eval text
      6. forbidden CoRal syvai shards (00689/00690/00691)
      7. unique sample_id across all train rows
      8. effective synthetic Danglish hours (including dual-cond!) <= max_synth_ratio
    """
    tr_clip_ids = {r["clip_id"] for r in train_rows}
    tr_sample_ids = [r["sample_id"] for r in train_rows]
    tr_audio_paths = {canonical_path(r["audio_path"]) for r in train_rows}
    tr_entities: Set[str] = set()
    tr_texts: Set[str] = set()
    tr_ctx_prompts: Set[str] = set()
    forbidden_hits: List[str] = []

    for r in train_rows:
        tr_entities.update(extract_entity_ids(r))
        for scid in (r.get("source_clip_ids") or []):
            tr_clip_ids.add(str(scid))
        for sspk in (r.get("source_speaker_ids") or []):
            cid_s = clean_optional_id(sspk)
            if cid_s:
                tr_entities.add(cid_s)
        nt = normalize_text(r["text"])
        if nt:
            tr_texts.add(nt)
        if r.get("prompt_mode") == "context_prompt" and r.get("prompt_text"):
            tr_ctx_prompts.add(normalize_text(r["prompt_text"]))
        spk_s = str(r.get("speaker_id") or "")
        ap_s = str(r.get("audio_path") or "")
        src_s = str(r.get("source") or "").lower()
        if "coral" in src_s or "coral" in ap_s.lower() or "coral" in r["clip_id"].lower():
            if any(f"shard_{sh}" in spk_s or f"/{sh}/" in ap_s or f"_{sh}_" in r["clip_id"] for sh in FORBIDDEN_SHARDS):
                forbidden_hits.append(r["clip_id"])

    failures: List[str] = []
    report: Dict[str, Any] = {
        "forbidden_shard_hits": len(forbidden_hits),
        "unique_sample_ids": len(set(tr_sample_ids)) == len(tr_sample_ids),
        "checked_splits": {},
    }

    if len(set(tr_sample_ids)) != len(tr_sample_ids):
        dups = [k for k, v in Counter(tr_sample_ids).items() if v > 1]
        failures.append(f"Duplicate sample_id in train_final ({len(dups)}): {dups[:5]}")

    if forbidden_hits:
        failures.append(f"Forbidden CoRal syvai shards in train ({len(forbidden_hits)}): {forbidden_hits[:5]}")

    # Enforce hard synthetic cap on EFFECTIVE training hours (including all upsampling & dual-cond!)
    total_eff_hrs = sum(r["duration_s"] for r in train_rows) / 3600.0
    synth_eff_hrs = sum(r["duration_s"] for r in train_rows if r["bucket"] == "synth_danglish") / 3600.0
    synth_eff_ratio = (synth_eff_hrs / total_eff_hrs) if total_eff_hrs > 0 else 0.0
    report["synth_effective_ratio"] = round(synth_eff_ratio, 6)
    report["max_synth_ratio"] = max_synth_ratio
    if synth_eff_ratio > max_synth_ratio + 1e-6:
        failures.append(
            f"Effective synthetic Danglish cap violated: {synth_eff_ratio * 100:.2f}% > {max_synth_ratio * 100:.2f}% "
            f"({synth_eff_hrs:.3f}h / {total_eff_hrs:.3f}h)"
        )

    targets_to_check: Dict[str, List[Dict[str, Any]]] = {"val_final": val_rows}
    targets_to_check.update(eval_manifests)

    for split_name, rows in targets_to_check.items():
        ev_clip_ids: Set[str] = set()
        ev_audio_paths: Set[str] = set()
        ev_entities: Set[str] = set()
        ev_texts: Set[str] = set()
        for r in rows:
            cid = clean_optional_id(r.get("clip_id") or r.get("id"))
            if cid:
                ev_clip_ids.add(cid)
            ap = r.get("audio_path") or r.get("path") or r.get("wav_path")
            if ap:
                ev_audio_paths.add(canonical_path(str(ap)))
            ev_entities.update(extract_entity_ids(r))
            txt = r.get("text") if r.get("text") is not None else r.get("reference")
            if txt is not None:
                nt = normalize_text(str(txt))
                if nt:
                    ev_texts.add(nt)

        ov_clip = sorted(tr_clip_ids & ev_clip_ids)
        ov_audio = sorted(tr_audio_paths & ev_audio_paths)
        ov_ent = sorted(tr_entities & ev_entities)
        ov_text = sorted(tr_texts & ev_texts)
        ov_prompt = sorted(tr_ctx_prompts & ev_texts)

        report["checked_splits"][split_name] = {
            "n_rows": len(rows),
            "clip_id_overlap": len(ov_clip),
            "audio_path_overlap": len(ov_audio),
            "speaker_or_show_overlap": len(ov_ent),
            "normalized_text_overlap": len(ov_text),
            "context_prompt_text_overlap": len(ov_prompt),
        }

        if ov_clip:
            failures.append(f"[{split_name}] clip_id LEAK ({len(ov_clip)}): {ov_clip[:5]}")
        if ov_audio:
            failures.append(f"[{split_name}] audio_path LEAK ({len(ov_audio)}): {ov_audio[:5]}")
        if ov_ent:
            failures.append(f"[{split_name}] speaker/show LEAK ({len(ov_ent)}): {ov_ent[:5]}")
        if ov_text:
            failures.append(f"[{split_name}] exact normalized text LEAK ({len(ov_text)}): {ov_text[:5]}")
        if ov_prompt:
            failures.append(f"[{split_name}] context_prompt text LEAK ({len(ov_prompt)}): {ov_prompt[:5]}")

    if failures:
        msg = "ZERO-LEAKAGE AUDIT FAILED:\n  - " + "\n  - ".join(failures)
        raise AssertionError(msg)

    report["status"] = "PASS"
    return report


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_hrs = sum(r["duration_s"] for r in rows) / 3600.0
    by_bucket_cnt = Counter()
    by_bucket_hrs: Dict[str, float] = defaultdict(float)
    by_subsrc_hrs: Dict[str, float] = defaultdict(float)
    by_lang_cnt = Counter()
    by_dg_lang_cnt = Counter()
    by_prompt_cnt = Counter()
    by_dual_dir = Counter()
    upsampled_cnt = 0
    en_to_da_cnt = 0

    for r in rows:
        hrs = r["duration_s"] / 3600.0
        by_bucket_cnt[r["bucket"]] += 1
        by_bucket_hrs[r["bucket"]] += hrs
        by_subsrc_hrs[f"{r['bucket']}:{r['sub_source']}"] += hrs
        by_lang_cnt[r["whisper_lang"]] += 1
        if r["is_danglish"]:
            by_dg_lang_cnt[r["whisper_lang"]] += 1
        by_prompt_cnt[r["prompt_mode"]] += 1
        if r.get("is_upsampled"):
            upsampled_cnt += 1
        if r.get("is_dual_conditioned"):
            by_dual_dir[str(r.get("dual_cond_direction") or "unknown")] += 1
        if r.get("is_en_to_da"):
            en_to_da_cnt += 1

    n = max(len(rows), 1)
    n_dg = sum(by_dg_lang_cnt.values())
    return {
        "n_rows": len(rows),
        "unique_clips": len({r["clip_id"] for r in rows}),
        "upsampled_rows": upsampled_cnt,
        "dual_conditioned_rows": sum(by_dual_dir.values()),
        "dual_conditioned_by_direction": dict(by_dual_dir),
        "en_to_da_rows": en_to_da_cnt,
        "total_hours": round(total_hrs, 4),
        "buckets": {
            b: {
                "count": by_bucket_cnt[b],
                "hours": round(by_bucket_hrs[b], 4),
                "hour_pct": round((by_bucket_hrs[b] / total_hrs * 100.0) if total_hrs else 0.0, 2),
            }
            for b in sorted(by_bucket_cnt)
        },
        "sub_sources_hours": {k: round(v, 4) for k, v in sorted(by_subsrc_hrs.items())},
        "whisper_lang_counts": dict(by_lang_cnt),
        "danglish_whisper_lang_counts": dict(by_dg_lang_cnt),
        "danglish_en_pct": round((by_dg_lang_cnt["en"] / n_dg * 100.0) if n_dg else 0.0, 2),
        "prompt_mode_counts": dict(by_prompt_cnt),
        "prompt_mode_pct": {k: round(v / n * 100.0, 2) for k, v in sorted(by_prompt_cnt.items())},
    }


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    p = argparse.ArgumentParser(
        description="Assemble balanced, Codictate-aligned, bidirectional, zero-leakage Danglish Whisper datasets."
    )
    p.add_argument(
        "--podcast-train",
        nargs="*",
        default=[],
        help="Real podcast train JSONL(s), e.g. accepted.jsonl accepted_danglish.jsonl",
    )
    p.add_argument("--podcast-val", nargs="*", default=[], help="Real podcast val JSONL(s)")
    p.add_argument(
        "--danish-train",
        type=str,
        default=str(root / "data/hf_danish/train_da_punct.jsonl"),
        help="Pure Danish train JSONL (pass '' to skip)",
    )
    p.add_argument(
        "--danish-val",
        type=str,
        default=str(root / "data/hf_danish/val_da_punct.jsonl"),
        help="Pure Danish val JSONL (pass '' to skip)",
    )
    p.add_argument(
        "--english-train",
        type=str,
        default=str(root / "data/hf_english/train_en_punct.jsonl"),
        help="Pure/Accented English train JSONL (pass '' to skip)",
    )
    p.add_argument(
        "--english-val",
        type=str,
        default=str(root / "data/hf_english/val_en_punct.jsonl"),
        help="Pure/Accented English val JSONL (pass '' to skip)",
    )
    p.add_argument("--synth-train", type=str, default="", help="Verified synthetic Danglish train JSONL")
    p.add_argument("--synth-val", type=str, default="", help="Verified synthetic Danglish val JSONL")
    p.add_argument(
        "--eval-manifests",
        nargs="*",
        default=None,
        help="Held-out eval_*.jsonl manifests to audit for ZERO leakage (default: auto-discover data/eval/eval_*.jsonl)",
    )

    p.add_argument("--out-dir", type=str, default=str(root / "data/merged"), help="Output directory")
    p.add_argument("--target-hours", type=float, default=60.0, help="Target total effective training hours (default: 60.0)")
    p.add_argument("--ratio-podcast", type=float, default=0.32, help="Target fraction for real podcast bucket")
    p.add_argument("--ratio-danish", type=float, default=0.30, help="Target fraction for pure Danish bucket")
    p.add_argument("--ratio-english", type=float, default=0.25, help="Target fraction for pure/accented English bucket")
    p.add_argument("--ratio-synth", type=float, default=0.13, help="Target fraction for synthetic Danglish bucket")
    p.add_argument(
        "--max-synth-ratio",
        type=float,
        default=0.15,
        help="Hard cap on synthetic Danglish fraction of final EFFECTIVE training hours (default: 0.15)",
    )
    p.add_argument(
        "--max-danglish-upsample",
        type=int,
        default=2,
        help="Maximum copies of top-density multi-word real Danglish clips (default: 2)",
    )

    # Conditioning & symmetric dual-language parameters
    p.add_argument(
        "--en-danglish-ratio",
        type=float,
        default=0.15,
        help="Primary fraction of Danglish clips assigned whisper_lang='en' before dual-conditioning (default: 0.15)",
    )
    p.add_argument(
        "--dual-cond-da-to-en",
        type=float,
        default=0.30,
        help="Fraction of DA-leading/inline Danglish clips that ALSO get a second training entry with whisper_lang='en' (default: 0.30)",
    )
    p.add_argument(
        "--dual-cond-en-to-da",
        type=float,
        default=0.50,
        help="Fraction of en_to_da / dominant_lang=='en' Danglish clips that ALSO get a second training entry with whisper_lang='da' (default: 0.50)",
    )
    # Real-voice cross-language sentence stitching & silence grounding
    p.add_argument(
        "--stitch-ratio",
        type=float,
        default=0.06,
        help="Target fraction of effective training hours for real-human EN->DA / DA->EN sentence-stitched clips (default: 0.06)",
    )
    p.add_argument("--stitch-min-dur", type=float, default=3.0, help="Min duration (s) of each clip for stitching")
    p.add_argument("--stitch-max-dur", type=float, default=9.0, help="Max duration (s) of each clip for stitching")
    p.add_argument("--stitch-max-total-dur", type=float, default=22.0, help="Max total stitched clip duration (s)")
    p.add_argument("--stitch-pause-min-ms", type=int, default=300, help="Min natural noise pause (ms) between stitched clips")
    p.add_argument("--stitch-pause-max-ms", type=int, default=450, help="Max natural noise pause (ms) between stitched clips")
    p.add_argument("--stitch-dual-cond-ratio", type=float, default=0.50, help="Fraction of stitched clips dual-conditioned under opposite lang")
    p.add_argument(
        "--silence-ratio",
        type=float,
        default=0.02,
        help="Target fraction of effective training hours for ambient silence grounding clips (default: 0.02)",
    )
    p.add_argument("--silence-min-dur", type=float, default=3.0)
    p.add_argument("--silence-max-dur", type=float, default=10.0)
    p.add_argument("--silence-prompt-ratio", type=float, default=0.40, help="Fraction of silence clips carrying Codictate prompt (default: 0.40)")
    p.add_argument("--codictate-prompt-ratio", type=float, default=0.30, help="Fraction getting Codictate prompt")
    p.add_argument("--context-prompt-ratio", type=float, default=0.10, help="Fraction getting context prompt")

    p.add_argument("--val-eval-real-danglish", type=int, default=60)
    p.add_argument("--val-eval-synth-danglish", type=int, default=30)
    p.add_argument("--val-eval-min-en-to-da", type=int, default=10, help="Dedicated en_to_da clips in synth val_eval_subset")
    p.add_argument("--val-eval-pure-da", type=int, default=45)
    p.add_argument("--val-eval-pure-en", type=int, default=45)

    p.add_argument("--min-duration-s", type=float, default=1.0)
    p.add_argument("--max-duration-s", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--skip-audio-check",
        action="store_true",
        help="Skip os.path.exists(audio_path) check (useful for dry-run/unit tests)",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_audio = not args.skip_audio_check

    if args.codictate_prompt_ratio + args.context_prompt_ratio > 1.0 + 1e-9:
        raise ValueError("codictate_prompt_ratio + context_prompt_ratio must be <= 1.0")
    if not (0.0 < args.max_synth_ratio < 1.0):
        raise ValueError("--max-synth-ratio must be in (0, 1)")
    if not (0.0 <= args.dual_cond_da_to_en <= 1.0) or not (0.0 <= args.dual_cond_en_to_da <= 1.0):
        raise ValueError("--dual-cond-da-to-en and --dual-cond-en-to-da must be in [0, 1]")

    podcast_train_pool = (
        load_podcast_files(
            args.podcast_train, split="train",
            min_dur=args.min_duration_s, max_dur=args.max_duration_s, verify_audio=verify_audio,
        )
        if args.podcast_train
        else []
    )
    podcast_val_pool = (
        load_podcast_files(
            args.podcast_val, split="val",
            min_dur=args.min_duration_s, max_dur=args.max_duration_s, verify_audio=verify_audio,
        )
        if args.podcast_val
        else []
    )

    def load_bucket(path_str: str, bucket: str, split: str) -> List[Dict[str, Any]]:
        if not path_str or not path_str.strip():
            return []
        p = Path(path_str).expanduser()
        out: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for raw in load_jsonl_records(p):
            rec = standardize_row(
                raw,
                bucket=bucket,
                split=split,
                min_dur=args.min_duration_s,
                max_dur=args.max_duration_s,
                verify_audio=verify_audio,
            )
            if rec is not None and rec["clip_id"] not in seen:
                seen.add(rec["clip_id"])
                out.append(rec)
        return out

    da_train_pool = load_bucket(args.danish_train, "pure_da", "train")
    da_val_pool = load_bucket(args.danish_val, "pure_da", "val")
    en_train_pool = load_bucket(args.english_train, "pure_en", "train")
    en_val_pool = load_bucket(args.english_val, "pure_en", "val")
    synth_train_pool = load_bucket(args.synth_train, "synth_danglish", "train")
    synth_val_pool = load_bucket(args.synth_val, "synth_danglish", "val")

    active_ratios: Dict[str, float] = {}
    if podcast_train_pool:
        active_ratios["podcast"] = args.ratio_podcast
    if da_train_pool:
        active_ratios["danish"] = args.ratio_danish
    if en_train_pool:
        active_ratios["english"] = args.ratio_english
    if synth_train_pool:
        active_ratios["synth"] = min(args.ratio_synth, args.max_synth_ratio)

    if not active_ratios:
        raise RuntimeError("No training data loaded from any bucket!")

    ratio_sum = sum(active_ratios.values())
    norm_ratios = {k: v / ratio_sum for k, v in active_ratios.items()}
    if "synth" in norm_ratios and norm_ratios["synth"] > args.max_synth_ratio:
        excess = norm_ratios["synth"] - args.max_synth_ratio
        norm_ratios["synth"] = args.max_synth_ratio
        non_synth_keys = [k for k in norm_ratios if k != "synth"]
        if non_synth_keys:
            ns_sum = sum(norm_ratios[k] for k in non_synth_keys)
            for k in non_synth_keys:
                norm_ratios[k] += excess * (norm_ratios[k] / ns_sum)

    # Allocate stitch_ratio (real human EN<->DA) and silence_ratio cleanly inside target_hours
    actual_stitch_ratio = args.stitch_ratio if (args.stitch_ratio > 0.0 and en_train_pool and da_train_pool) else 0.0
    actual_silence_ratio = args.silence_ratio if args.silence_ratio > 0.0 else 0.0
    core_budget_frac = max(0.10, 1.0 - actual_stitch_ratio - actual_silence_ratio)
    core_target_hours = args.target_hours * core_budget_frac
    stitch_target_hrs = args.target_hours * actual_stitch_ratio
    silence_target_hrs = args.target_hours * actual_silence_ratio

    target_hrs = {k: core_target_hours * norm_ratios.get(k, 0.0) for k in ("podcast", "danish", "english", "synth")}
    target_hrs["stitched"] = stitch_target_hrs
    target_hrs["silence"] = silence_target_hrs

    # Sample the 3 non-synthetic buckets, budgeting slightly for real podcast dual-conditioning expansion
    est_dg_exp = 1.0 + (1.0 - args.en_danglish_ratio) * args.dual_cond_da_to_en + args.en_danglish_ratio * args.dual_cond_en_to_da
    pod_dg_pool_hrs = sum(r["duration_s"] for r in podcast_train_pool if r["is_danglish"]) / 3600.0
    pod_dual_overhead_hrs = min(pod_dg_pool_hrs, target_hrs["podcast"]) * max(0.0, est_dg_exp - 1.0)
    pod_base_target = max(min(pod_dg_pool_hrs, target_hrs["podcast"]), target_hrs["podcast"] - pod_dual_overhead_hrs)

    train_podcast = sample_podcast_bucket(
        podcast_train_pool,
        pod_base_target,
        max_upsample=args.max_danglish_upsample,
        rng=rng,
    )
    train_da = water_fill_sample_by_hours(
        da_train_pool,
        target_hrs["danish"],
        group_key="sub_source",
        weights=PURE_DA_SUBSOURCE_WEIGHTS,
        rng=rng,
    )
    train_en = water_fill_sample_by_hours(
        en_train_pool,
        target_hrs["english"],
        group_key="sub_source",
        weights=PURE_EN_SUBSOURCE_WEIGHTS,
        rng=rng,
        inner_stratify_key="source",
    )

    # Assign primary whisper_lang and expand non-synthetic (real podcast Danglish) with dual-conditioning FIRST
    non_synth_rows = train_podcast + train_da + train_en
    assign_whisper_langs(non_synth_rows, en_danglish_ratio=args.en_danglish_ratio, seed=args.seed)
    non_synth_rows = add_symmetric_dual_conditioning(
        non_synth_rows,
        dual_cond_da_to_en=args.dual_cond_da_to_en,
        dual_cond_en_to_da=args.dual_cond_en_to_da,
        seed=args.seed,
    )
    stitched_rows = build_stitched_real_danglish(
        en_train_pool,
        da_train_pool,
        target_eff_hours=stitch_target_hrs,
        out_wav_dir=out_dir / "stitched_wavs",
        min_dur=args.stitch_min_dur,
        max_dur=args.stitch_max_dur,
        max_total_dur=args.stitch_max_total_dur,
        pause_min_ms=args.stitch_pause_min_ms,
        pause_max_ms=args.stitch_pause_max_ms,
        dual_cond_ratio=args.stitch_dual_cond_ratio,
        seed=args.seed,
        skip_audio_check=args.skip_audio_check,
    )
    silence_rows = build_silence_grounding_rows(
        target_hours=silence_target_hrs,
        out_wav_dir=out_dir / "silence_wavs",
        min_dur=args.silence_min_dur,
        max_dur=args.silence_max_dur,
        codictate_prompt_ratio=args.silence_prompt_ratio,
        context_prompt_ratio=args.context_prompt_ratio,
        seed=args.seed,
    )
    non_synth_rows = non_synth_rows + stitched_rows + silence_rows
    non_synth_eff_hrs = sum(r["duration_s"] for r in non_synth_rows) / 3600.0

    # Sample & dual-condition synthetic bucket while STRICTLY enforcing <= max_synth_ratio on EFFECTIVE hours!
    train_synth: List[Dict[str, Any]] = []
    if synth_train_pool and non_synth_eff_hrs > 0.0:
        max_allowed_synth_eff_hrs = (args.max_synth_ratio / (1.0 - args.max_synth_ratio)) * non_synth_eff_hrs
        synth_eff_budget = min(target_hrs["synth"], max_allowed_synth_eff_hrs)
        # Account for dual-conditioning expansion when choosing base synthetic hours
        base_synth_target = synth_eff_budget / max(est_dg_exp, 1.0)
        base_synth = water_fill_sample_by_hours(
            synth_train_pool,
            base_synth_target,
            group_key="category",
            weights=None,
            rng=rng,
        )
        assign_whisper_langs(base_synth, en_danglish_ratio=args.en_danglish_ratio, seed=args.seed + 17)
        train_synth = add_symmetric_dual_conditioning(
            base_synth,
            dual_cond_da_to_en=args.dual_cond_da_to_en,
            dual_cond_en_to_da=args.dual_cond_en_to_da,
            seed=args.seed + 17,
        )
        # Hard mathematical enforcement on EFFECTIVE hours (trimming lowest-priority non-en2da entries first)
        while train_synth:
            cur_synth_eff = sum(r["duration_s"] for r in train_synth) / 3600.0
            if cur_synth_eff / (non_synth_eff_hrs + cur_synth_eff) <= args.max_synth_ratio:
                break
            # Prefer trimming non-en_to_da rows from the end so bidirectional en_to_da clips stay intact
            drop_idx = next(
                (i for i in range(len(train_synth) - 1, -1, -1) if not train_synth[i].get("is_en_to_da")),
                len(train_synth) - 1,
            )
            train_synth.pop(drop_idx)

    train_rows = non_synth_rows + train_synth
    val_rows = podcast_val_pool + da_val_pool + en_val_pool + synth_val_pool

    # Val rows keep 1 row per clip (no training dual-cond copies; eval runs BOTH <|da|> and <|en|> inference!)
    assign_whisper_langs(val_rows, en_danglish_ratio=args.en_danglish_ratio, seed=args.seed + 1)

    # Strictly unique sample_id per (clip_id, whisper_lang, rep) BEFORE deterministic prompt assignment
    assign_unique_sample_ids(train_rows)
    assign_unique_sample_ids(val_rows)

    assign_prompts(
        train_rows,
        seed=args.seed,
        codictate_ratio=args.codictate_prompt_ratio,
        context_ratio=args.context_prompt_ratio,
    )
    assign_prompts(
        val_rows,
        seed=args.seed + 1,
        codictate_ratio=args.codictate_prompt_ratio,
        context_ratio=args.context_prompt_ratio,
    )

    train_rows.sort(key=lambda r: stable_hash_int(f"order:{args.seed}:{r['sample_id']}"))
    val_rows.sort(key=lambda r: (r["bucket"], r["clip_id"]))

    val_eval_rows = build_val_eval_subset(
        val_rows,
        n_real_dg=args.val_eval_real_danglish,
        n_synth_dg=args.val_eval_synth_danglish,
        n_da=args.val_eval_pure_da,
        n_en=args.val_eval_pure_en,
        min_en_to_da_synth=args.val_eval_min_en_to_da,
        seed=args.seed,
    )

    root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    if args.eval_manifests is None:
        eval_paths = sorted(glob.glob(str(root / "data/eval/eval_*.jsonl")))
    else:
        eval_paths = []
        for spec in args.eval_manifests:
            expanded = sorted(glob.glob(os.path.expanduser(spec)))
            if expanded:
                eval_paths.extend(expanded)
            else:
                eval_paths.append(os.path.expanduser(spec))

    eval_manifests: Dict[str, List[Dict[str, Any]]] = {}
    for ep in eval_paths:
        p = Path(ep)
        eval_manifests[p.name] = load_jsonl_records(p)

    audit_report = audit_zero_leakage(
        train_rows,
        val_rows,
        eval_manifests,
        max_synth_ratio=args.max_synth_ratio,
    )

    train_out = out_dir / "train_final.jsonl"
    val_out = out_dir / "val_final.jsonl"
    val_eval_out = out_dir / "val_eval_subset.jsonl"
    summary_out = out_dir / "dataset_summary.json"

    write_jsonl(train_out, train_rows)
    write_jsonl(val_out, val_rows)
    write_jsonl(val_eval_out, val_eval_rows)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "target_hours": args.target_hours,
        "target_bucket_hours": {k: round(v, 3) for k, v in target_hrs.items()},
        "dual_conditioning": {
            "dual_cond_da_to_en": args.dual_cond_da_to_en,
            "dual_cond_en_to_da": args.dual_cond_en_to_da,
        },
        "outputs": {
            "train_final": str(train_out),
            "val_final": str(val_out),
            "val_eval_subset": str(val_eval_out),
        },
        "train": summarize_rows(train_rows),
        "val": summarize_rows(val_rows),
        "val_eval_subset": summarize_rows(val_eval_rows),
        "leakage_audit": audit_report,
    }
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ts = summary["train"]
    print(f"\n=== DATASET ASSEMBLY COMPLETE -> {out_dir} ===", flush=True)
    print(
        f"  train_final.jsonl     : {ts['n_rows']} rows ({ts['unique_clips']} unique, "
        f"{ts['upsampled_rows']} upsampled, {ts['dual_conditioned_rows']} dual-cond {ts['dual_conditioned_by_direction']}) "
        f"| {ts['total_hours']:.2f}h effective",
        flush=True,
    )
    for b, st in ts["buckets"].items():
        print(f"    - {b:18s}: {st['count']:6d} rows | {st['hours']:6.2f}h ({st['hour_pct']:5.1f}%)", flush=True)
    print(f"  Danglish <|en|> share : {ts['danglish_en_pct']:.1f}% ({ts['danglish_whisper_lang_counts']})", flush=True)
    print(f"  Prompt distribution   : {ts['prompt_mode_pct']}", flush=True)
    print(f"  val_final.jsonl       : {summary['val']['n_rows']} rows | {summary['val']['total_hours']:.2f}h", flush=True)
    print(
        f"  val_eval_subset.jsonl : {summary['val_eval_subset']['n_rows']} rows "
        f"(en_to_da={summary['val_eval_subset']['en_to_da_rows']}) | {summary['val_eval_subset']['buckets']}",
        flush=True,
    )
    print(
        f"  Zero-leakage audit    : {audit_report['status']} "
        f"(checked {len(audit_report['checked_splits'])} splits | synth_eff={audit_report['synth_effective_ratio']*100:.2f}% <= {args.max_synth_ratio*100:.1f}%)",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    main()
