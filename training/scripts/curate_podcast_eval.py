#!/usr/bin/env python3
"""
Curate Gold-Standard Held-Out Real Podcast Danglish Benchmark (`eval_real_podcast_danglish.jsonl`).

Selects high-confidence, high-Danglish-density clips balanced evenly across all 4 unseen test shows
(default: 30 per show x 4 shows = 120 clips across `ai_bros`, `noget_for_noget`, `produktland`, `prompt_dr`),
populating both `english_terms` and `danish_terms`, `expected_lang`, `dominant_lang`, and inter-teacher
agreement metadata for `eval_hf_gpu.py` and `eval_codictate_mac.py`.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

_PUNCT_SPACE_RE = re.compile(r"[-–—/]+")
_NON_WORD_RE = re.compile(r"[^\w\s']", re.UNICODE)
_DANISH_CHARS_RE = re.compile(r"[æøå]")

# Common Danish function & content words (used to verify authentic Danish matrix language & extract danish_terms)
_DANISH_ANCHORS: Set[str] = {
    "jeg", "du", "han", "hun", "den", "det", "vi", "de", "mig", "dig", "ham", "hende",
    "os", "jer", "dem", "min", "mit", "mine", "din", "dit", "dine", "sin", "sit", "sine",
    "vores", "jeres", "deres", "en", "et", "denne", "dette", "disse", "her", "der", "hvor",
    "hvad", "hvem", "hvilken", "hvilket", "hvilke", "hvorfor", "hvordan", "hvornår", "når",
    "hvis", "fordi", "men", "og", "eller", "så", "at", "om", "som", "til", "fra", "på", "af",
    "med", "ved", "over", "under", "efter", "før", "mellem", "gennem", "mod", "hos", "uden",
    "ikke", "også", "bare", "lige", "kun", "altid", "aldrig", "ofte", "meget", "mere", "mest",
    "lidt", "mange", "flere", "alle", "alt", "noget", "nogen", "nogle", "ingen", "hele", "helt",
    "selv", "samme", "andre", "anden", "andet", "ny", "nyt", "nye", "sidste", "første", "næste",
    "god", "godt", "gode", "stor", "stort", "store", "lille", "små", "er", "var", "være", "været",
    "bliver", "blev", "blive", "blevet", "har", "havde", "have", "haft", "kan", "kunne", "skal",
    "skulle", "vil", "ville", "må", "måtte", "gør", "gjorde", "gøre", "gjort", "får", "fik", "få",
    "fået", "går", "gik", "gå", "gået", "kommer", "kom", "komme", "kommet", "ser", "se", "set",
    "siger", "sagde", "sige", "sagt", "tager", "tog", "tage", "taget", "giver", "gav", "give",
    "givet", "finder", "fandt", "finde", "fundet", "laver", "lavede", "lave", "lavet", "bruger",
    "brugte", "bruge", "tænker", "tænkte", "tænke", "mener", "mente", "mene", "forstår", "altså",
    "egentlig", "faktisk", "rigtig", "virkelig", "måske", "stadig", "allerede", "endnu", "sådan",
    "ligesom", "virksomhed", "virksomheder", "dansk", "danske", "danmark", "mennesker", "arbejde",
    "arbejder", "møde", "mødet", "kunder", "kunderne", "løsning", "løsninger", "udvikling",
    "spændende", "forskellige", "mulighed", "muligheder", "eksempel", "problemer", "fremtiden",
}

# Pure function stopwords we exclude from `danish_terms` (we want meaningful Danish content/compound words)
_DANISH_FUNC_ONLY: Set[str] = {
    "jeg", "du", "han", "hun", "den", "det", "vi", "i", "de", "mig", "dig", "os", "dem",
    "en", "et", "her", "der", "men", "og", "eller", "så", "at", "om", "som", "til", "fra",
    "på", "af", "med", "for", "ved", "er", "var", "har", "kan", "skal", "vil", "må", "jo",
    "ja", "nej", "øh", "mm", "uh", "ah", "altså", "bare", "lige", "kun", "ikke", "også",
}


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "").lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = _PUNCT_SPACE_RE.sub(" ", s)
    s = _NON_WORD_RE.sub(" ", s)
    return " ".join(tok.strip("'") for tok in s.split() if tok.strip("'"))


def filter_verified_english_terms(text: str, raw_terms: List[str]) -> List[str]:
    """Keep only English terms that actually appear in the final reconciled transcript."""
    norm_text = f" {normalize_text(text)} "
    compact_text = norm_text.replace(" ", "")
    out: List[str] = []
    seen: Set[str] = set()
    for t in raw_terms:
        nt = normalize_text(t)
        if not nt or len(nt) < 2 or nt in seen:
            continue
        if nt in _DANISH_FUNC_ONLY:
            continue
        if f" {nt} " in norm_text or (len(nt) >= 4 and nt.replace(" ", "") in compact_text):
            seen.add(nt)
            out.append(t.strip())
    return out


def extract_danish_terms(text: str, english_terms: List[str], max_terms: int = 10) -> List[str]:
    """Extract distinctive Danish content/compound words from the transcript (excluding English terms)."""
    en_word_set: Set[str] = set()
    for t in english_terms:
        en_word_set.update(normalize_text(t).split())

    norm_words = normalize_text(text).split()
    scored: List[tuple] = []
    seen: Set[str] = set()
    for w in norm_words:
        if len(w) < 4 or w in seen or w in _DANISH_FUNC_ONLY or w in en_word_set:
            continue
        has_da_char = bool(_DANISH_CHARS_RE.search(w))
        is_da_anchor = w in _DANISH_ANCHORS
        has_da_suffix = w.endswith((
            "hed", "heder", "ning", "ninger", "else", "elser", "erne", "ene", "skab",
            "mæssig", "lighed", "ende", "ede", "agtig", "tionen", "tetet",
        ))
        if has_da_char or is_da_anchor or has_da_suffix:
            seen.add(w)
            # Prioritize words with æ/ø/å and longer Danish compounds
            prio = (2 if has_da_char else 0) + (1 if has_da_suffix else 0) + min(len(w), 14) / 14.0
            scored.append((prio, w))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [w for _, w in scored[:max_terms]]


def quality_rank(rec: Dict[str, Any]) -> tuple:
    """Rank candidate clips for the Gold-Standard Real Podcast Danglish eval set."""
    fusion = rec["fusion"]
    metrics = rec.get("metrics") or {}
    dscore = rec.get("danglish") or {}

    text = fusion["text"]
    en_terms = filter_verified_english_terms(text, fusion.get("english_terms") or [])
    da_terms = extract_danish_terms(text, en_terms)
    dur_s = float(rec.get("duration_s") or 0.0)
    words = normalize_text(text).split()

    # Prefer high confidence, low edda-vs-hviske WER (clean audio!), >=2 verified English terms,
    # authentic Danish content (>=2 danish_terms), ideal duration (4s..24s), and rich Danglish density.
    conf_tier = 2 if fusion.get("confidence") == "high" else 1
    wer_eh = metrics.get("wer_edda_hviske")
    wer_eh_val = float(wer_eh) if wer_eh is not None else 0.5
    max_wer = float(metrics.get("max_pairwise_wer") or 0.5)

    clean_audio = 1 if (wer_eh_val <= 0.30 and max_wer <= 0.45) else 0
    dur_ok = 1 if (4.0 <= dur_s <= 24.0 and 8 <= len(words) <= 75) else 0
    has_both = 1 if (len(en_terms) >= 1 and len(da_terms) >= 2) else 0
    multi_en = min(len(en_terms), 6)
    dg_score = float(dscore.get("danglish_score") or 0.0)

    # Composite tie-breaker: higher Danglish density + cleaner audio (lower edda-hviske WER)
    composite = 0.55 * dg_score + 0.12 * multi_en - 0.35 * min(wer_eh_val, 0.8)
    return (conf_tier, has_both, dur_ok, clean_audio, multi_en >= 2, round(composite, 5))


def main() -> None:
    p = argparse.ArgumentParser(description="Curate balanced Gold-Standard Real Podcast Danglish eval JSONL.")
    p.add_argument("--fused-all", required=True, help="Path to fused_all.jsonl from fuse_and_filter_danglish.py")
    p.add_argument("--out", required=True, help="Output eval JSONL path (e.g. eval_real_podcast_danglish.jsonl)")
    p.add_argument("--per-show", type=int, default=30, help="Target clips per show (default: 30)")
    p.add_argument(
        "--shows",
        default="ai_bros,noget_for_noget,produktland,prompt_dr",
        help="Comma-separated show slugs to balance across",
    )
    args = p.parse_args()

    shows = [s.strip() for s in args.shows.split(",") if s.strip()]
    fused_path = Path(args.fused_all).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    by_show: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with fused_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fusion = rec.get("fusion") or {}
            if fusion.get("decision") not in ("accepted_llm", "accepted_fast"):
                continue
            if not fusion.get("is_danglish"):
                continue
            slug = rec.get("show_slug") or rec.get("speaker_or_show_id") or "unknown"
            if slug not in shows:
                continue
            en_terms = filter_verified_english_terms(fusion["text"], fusion.get("english_terms") or [])
            if not en_terms:
                continue
            by_show[slug].append(rec)

    selected_rows: List[Dict[str, Any]] = []
    show_stats: Dict[str, Dict[str, Any]] = {}

    for slug in shows:
        cands = by_show.get(slug, [])
        cands.sort(key=quality_rank, reverse=True)
        # Encourage episode diversity (soft round-robin across episodes when multiple episodes exist)
        by_ep: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in cands:
            by_ep[str(c.get("episode_id") or "ep0")].append(c)
        picked: List[Dict[str, Any]] = []
        ep_keys = sorted(by_ep.keys())
        while len(picked) < args.per_show and any(by_ep[k] for k in ep_keys):
            for k in ep_keys:
                if by_ep[k] and len(picked) < args.per_show:
                    picked.append(by_ep[k].pop(0))

        high_conf = 0
        total_en = 0
        total_dur = 0.0
        for rec in picked:
            fusion = rec["fusion"]
            metrics = rec.get("metrics") or {}
            dscore = rec.get("danglish") or {}
            en_terms = filter_verified_english_terms(fusion["text"], fusion.get("english_terms") or [])
            da_terms = extract_danish_terms(fusion["text"], en_terms)
            if fusion.get("confidence") == "high":
                high_conf += 1
            total_en += len(en_terms)
            total_dur += float(rec.get("duration_s") or 0.0)

            selected_rows.append({
                "clip_id": rec["clip_id"],
                "audio_path": rec["audio_path"],
                "duration_s": rec.get("duration_s"),
                "text": fusion["text"],
                "bucket": "podcast_danglish",
                "show_slug": slug,
                "show_name": rec.get("show_name") or slug,
                "episode_id": rec.get("episode_id"),
                "dominant_lang": fusion.get("dominant_lang", "da"),
                "expected_lang": fusion.get("dominant_lang", "da"),
                "is_danglish": True,
                "english_terms": en_terms,
                "danish_terms": da_terms,
                "confidence": fusion.get("confidence"),
                "danglish_score": dscore.get("danglish_score"),
                "wer_edda_hviske": metrics.get("wer_edda_hviske"),
                "wer_edda_whisper": metrics.get("wer_edda_whisper"),
                "max_pairwise_wer": metrics.get("max_pairwise_wer"),
            })

        show_stats[slug] = {
            "candidates": len(cands),
            "selected": len(picked),
            "high_confidence": high_conf,
            "avg_en_terms": round(total_en / max(len(picked), 1), 2),
            "total_minutes": round(total_dur / 60.0, 2),
        }

    with out_path.open("w", encoding="utf-8") as fout:
        for row in selected_rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(fused_path),
        "output": str(out_path),
        "total_clips": len(selected_rows),
        "total_minutes": round(sum(float(r.get("duration_s") or 0.0) for r in selected_rows) / 60.0, 2),
        "total_english_terms": sum(len(r["english_terms"]) for r in selected_rows),
        "shows": show_stats,
        "dominant_lang_dist": dict(Counter(r["dominant_lang"] for r in selected_rows)),
    }
    summ_path = out_path.with_suffix(".summary.json")
    summ_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
