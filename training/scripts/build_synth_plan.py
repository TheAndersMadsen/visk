#!/usr/bin/env python3
"""
Build deterministic, zero-speaker-leakage Step 2 synthesis plans for:
  - md-dgx GPU: Chatterbox Multilingual V3 (~55%, ~2,090 clips)
  - CPU box: edge-tts MultilingualNeural (~45%, ~1,710 clips)

Strict speaker split (ZERO overlap between train and val/eval):
  - TRAIN ONLY:
      Chatterbox refs: ref_01 .. ref_22
      edge-tts voices: en-US-AndrewMultilingualNeural, en-US-AvaMultilingualNeural,
                       en-US-EmmaMultilingualNeural, pt-BR-ThalitaMultilingualNeural
  - VAL + EVAL ONLY:
      Chatterbox refs: ref_23, ref_24, ref_25
      edge-tts voices: en-US-BrianMultilingualNeural, en-AU-WilliamMultilingualNeural
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_synth_texts as g1

SEED = 20261219
random.seed(SEED)

ROOT = Path.home() / "danglish-asr"
SYNTH_DIR = ROOT / "data" / "synthetic"
REFS_DIR = ROOT / "data" / "hf_danish" / "tts_speaker_refs"

TRAIN_CB_REFS = [f"ref_{i:02d}" for i in range(1, 23)]
EVAL_CB_REFS = ["ref_23", "ref_24", "ref_25"]

TRAIN_EDGE_VOICES = [
    "en-US-AndrewMultilingualNeural",
    "en-US-AvaMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
    "pt-BR-ThalitaMultilingualNeural",
]
EVAL_EDGE_VOICES = [
    "en-US-BrianMultilingualNeural",
    "en-AU-WilliamMultilingualNeural",
]

DA_PIVOTS = {
    "men", "og", "fordi", "så", "når", "hvis", "selvom", "inden", "før", "efter",
    "uden", "ellers", "som", "der", "hvordan", "hvorfor", "hvornår", "hvor",
    "bare", "lige", "altså", "egentlig", "faktisk", "desværre", "heldigvis",
    "samtidig", "derfor", "alligevel", "medmindre",
}

def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

def has_strong_da_signal(s: str) -> bool:
    if g1.DANISH_CHAR_RE.search(s):
        return True
    ws = g1.WORD_RE.findall(s)
    da_excl = sum(g1.classify_token(w) == "DA" for w in ws)
    return da_excl >= 4

def compute_edge_segments(text: str, category: str, subtype: str = None) -> list[str]:
    """Split multi-sentence or bilingual clause-switched utterances cleanly so edge-tts
    auto-detects each segment's exact language (never reading Danish with English G2P!)."""
    sents = g1.split_sentences(text)
    if category in ("cat3a_da_to_en", "cat3b_en_to_da") or subtype == "sent_boundary":
        if len(sents) >= 2:
            return sents
    if category == "en_to_da" and subtype in ("mid_sentence", "triple_switch"):
        # Try splitting cleanly at the comma right before the Danish switch!
        if "," in text:
            # Find the comma where left is English and right starts Danish
            parts = [p.strip() for p in text.split(",")]
            for i in range(1, len(parts)):
                left = ", ".join(parts[:i]) + ","
                right = ", ".join(parts[i:])
                rw = g1.WORD_RE.findall(right)
                lw = g1.WORD_RE.findall(left)
                if len(lw) >= 4 and len(rw) >= 4:
                    if not g1.DANISH_CHAR_RE.search(left) and has_strong_da_signal(right):
                        # If triple_switch and right ends in English clause, keep right if strong DA or split further
                        return [left, right]
    if category == "cat2_clause_switch":
        # If multi-sentence, synthesize per sentence
        if len(sents) >= 2:
            return sents
    return [text]

def choose_engine(rec: dict, rng: random.Random) -> str:
    cat = rec["category"]
    sub = rec.get("subtype")
    text = rec["text"]

    # Target Chatterbox probability by category (overall ~55% Chatterbox / ~45% edge-tts)
    if cat == "cat2_clause_switch":
        # Chatterbox nails mid-sentence DA->EN->DA without English-G2P garbling!
        # Only send to edge-tts if multi-sentence or strong Danish signal (~25%)
        p_cb = 0.75
    elif cat in ("cat3a_da_to_en", "cat3b_en_to_da"):
        # Sentence-boundary bidirectional: edge-tts nails S1 EN + S2 DA!
        p_cb = 0.40
    elif cat == "en_to_da":
        if sub == "sent_boundary":
            p_cb = 0.35
        else:
            # Check if cleanly splittable with strong Danish tail for edge-tts
            segs = compute_edge_segments(text, cat, sub)
            if len(segs) >= 2 and has_strong_da_signal(segs[-1]):
                p_cb = 0.45
            else:
                # Without a clean comma + strong Danish tail, Chatterbox (da) avoids garbling!
                p_cb = 0.85
    else:
        # cat1_tech, cat4_work, cat5_casual, cat6_edge_cases
        p_cb = 0.56

    return "chatterbox" if rng.random() < p_cb else "edge_tts"

def main():
    rng = random.Random(SEED)
    splits = [
        ("train", SYNTH_DIR / "train_texts.jsonl"),
        ("val", SYNTH_DIR / "val_texts.jsonl"),
        ("eval", SYNTH_DIR / "test_hard_danglish_texts.jsonl"),
    ]

    cb_plan = []
    edge_plan = []
    cb_counters = {"train": 0, "eval": 0}
    edge_counters = {"train": 0, "eval": 0}

    for split_name, path in splits:
        items = load_jsonl(path)
        is_train = (split_name == "train")
        cb_refs = TRAIN_CB_REFS if is_train else EVAL_CB_REFS
        edge_voices = TRAIN_EDGE_VOICES if is_train else EVAL_EDGE_VOICES
        ckey = "train" if is_train else "eval"

        for it in items:
            engine = choose_engine(it, rng)
            clip_id = it["id"]
            lang = it.get("dominant_lang") or it.get("lang_label") or "da"
            wav_rel = f"wavs/{split_name}/{clip_id}.wav"

            entry = {
                "clip_id": clip_id,
                "split": split_name,
                "text": it["text"],
                "category": it["category"],
                "subtype": it.get("subtype"),
                "language": lang,
                "dominant_lang": lang,
                "bucket": it.get("bucket") or ("en_to_da" if lang == "en" else "da_with_en"),
                "wav_rel": wav_rel,
                "audio_path": str(SYNTH_DIR / wav_rel),
            }
            if "english_terms" in it:
                entry["english_terms"] = it["english_terms"]
            if "danish_terms" in it:
                entry["danish_terms"] = it["danish_terms"]

            if engine == "chatterbox":
                ref_id = cb_refs[cb_counters[ckey] % len(cb_refs)]
                cb_counters[ckey] += 1
                entry["tts_engine"] = "chatterbox_mtl_v3"
                entry["source"] = "synth_danglish_chatterbox"
                entry["speaker_id"] = f"chatterbox_{ref_id}"
                entry["speaker_ref"] = str(REFS_DIR / f"{ref_id}.wav")
                entry["chatterbox_lang"] = "da"  # Verified via Whisper QA: always 'da' preserves Danish phonetics!
                entry["exaggeration"] = round(rng.uniform(0.42, 0.58), 2)
                entry["temperature"] = round(rng.uniform(0.70, 0.82), 2)
                cb_plan.append(entry)
            else:
                voice = edge_voices[edge_counters[ckey] % len(edge_voices)]
                edge_counters[ckey] += 1
                rate_pct = rng.randint(-8, 12)
                pitch_hz = rng.randint(-3, 3)
                entry["tts_engine"] = "edge_tts"
                entry["source"] = "synth_danglish_edge_tts"
                entry["speaker_id"] = f"edge_{voice}"
                entry["voice"] = voice
                entry["rate"] = f"{rate_pct:+d}%"
                entry["pitch"] = f"{pitch_hz:+d}Hz"
                entry["segments"] = compute_edge_segments(it["text"], it["category"], it.get("subtype"))
                edge_plan.append(entry)

    # Verify ZERO speaker leakage between train and val/eval!
    train_spks = {x["speaker_id"] for x in (cb_plan + edge_plan) if x["split"] == "train"}
    eval_spks = {x["speaker_id"] for x in (cb_plan + edge_plan) if x["split"] != "train"}
    overlap = train_spks & eval_spks
    assert not overlap, f"SPEAKER LEAKAGE DETECTED: {overlap}"

    # Sort Chatterbox plan by speaker_ref so prepare_conditionals() is called ONCE per speaker!
    cb_plan.sort(key=lambda x: (x["speaker_ref"], x["clip_id"]))

    def write_jsonl(p: Path, rows: list[dict]):
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(SYNTH_DIR / "plan_chatterbox.jsonl", cb_plan)
    write_jsonl(SYNTH_DIR / "plan_edge_tts.jsonl", edge_plan)

    tot = len(cb_plan) + len(edge_plan)
    print(f"=== SYNTHESIS PLAN READY ({tot} TOTAL CLIPS) ===")
    print(f"  Chatterbox V3 (md-dgx GPU): {len(cb_plan)} ({100*len(cb_plan)/tot:.1f}%)")
    print(f"  edge-tts      (CPU box):  {len(edge_plan)} ({100*len(edge_plan)/tot:.1f}%)")
    print(f"  Train speakers ({len(train_spks)}): {sorted(train_spks)}")
    print(f"  Val+Eval speakers ({len(eval_spks)}): {sorted(eval_spks)}")
    print(f"  Overlap: {overlap} (VERIFIED ZERO!)")
    for sp in ("train", "val", "eval"):
        c_cb = sum(1 for x in cb_plan if x["split"] == sp)
        c_ed = sum(1 for x in edge_plan if x["split"] == sp)
        print(f"  Split {sp:5s}: total={c_cb+c_ed:4d} | chatterbox={c_cb:4d} | edge_tts={c_ed:4d}")
    print("\n  Category engine split:")
    all_rows = cb_plan + edge_plan
    for cat in sorted({x["category"] for x in all_rows}):
        c_cb = sum(1 for x in cb_plan if x["category"] == cat)
        c_ed = sum(1 for x in edge_plan if x["category"] == cat)
        print(f"    {cat:20s}: cb={c_cb:4d} ({100*c_cb/(c_cb+c_ed):4.1f}%) | edge={c_ed:4d} ({100*c_ed/(c_cb+c_ed):4.1f}%)")

if __name__ == "__main__":
    main()
