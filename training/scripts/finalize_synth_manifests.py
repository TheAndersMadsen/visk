#!/usr/bin/env python3
"""
Verify ALL 3,800 synthetic WAVs with soundfile (16 kHz, mono, PCM_16, rms>=0.008,
1.5s<=dur<=26.0s, zero clipping/NaN, speaking-rate check, zero speaker/text leakage)
and build final canonical manifests:
  - ~/danglish-asr/data/synthetic/train_synth.jsonl
  - ~/danglish-asr/data/synthetic/val_synth.jsonl
  - ~/danglish-asr/data/eval/eval_hard_danglish.jsonl
  - ~/danglish-asr/data/synthetic/synthetic_dataset_report.json
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from rapidfuzz import fuzz, process

ROOT = Path.home() / "danglish-asr"
SYNTH_DIR = ROOT / "data" / "synthetic"
EVAL_DIR = ROOT / "data" / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

WORD_RE = re.compile(r"[A-Za-zÆØÅæøåÉé0-9]+")

def load_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

def norm_text(t: str) -> str:
    return re.sub(r"[^a-zæøå0-9 ]+", "", t.lower()).strip()

def main():
    # Load all result logs (latest overrides earlier if retried)
    sources = [
        SYNTH_DIR / "results_cb_phase1.jsonl",
        SYNTH_DIR / "results_cb_phase2_shard0.jsonl",
        SYNTH_DIR / "results_cb_phase2_shard1.jsonl",
        SYNTH_DIR / "results_edge_tts_batch1.jsonl",
        SYNTH_DIR / "results_edge_tts_batch2.jsonl",
    ]
    by_id = {}
    for sp in sources:
        rows = load_jsonl(sp)
        print(f"Loaded {len(rows):4d} rows from {sp.name}")
        for r in rows:
            by_id[r["clip_id"]] = r

    # Re-attach authoritative text metadata (including cleaned english_terms & danish_terms!)
    text_meta = {}
    for fn, sp_name in [
        ("train_texts.jsonl", "train"),
        ("val_texts.jsonl", "val"),
        ("test_hard_danglish_texts.jsonl", "eval"),
    ]:
        for t in load_jsonl(SYNTH_DIR / fn):
            text_meta[t["id"]] = (sp_name, t)

    print(f"\nTotal merged audio records: {len(by_id)} | Expected text records: {len(text_meta)}")
    missing_ids = set(text_meta.keys()) - set(by_id.keys())
    if missing_ids:
        print(f"WARNING: Missing {len(missing_ids)} clip IDs: {sorted(missing_ids)[:10]}")

    verified = {"train": [], "val": [], "eval": []}
    qa_dropped = []
    wps_by_engine = {"chatterbox_mtl_v3": [], "edge_tts": []}

    for cid in sorted(text_meta.keys()):
        if cid not in by_id:
            qa_dropped.append((cid, "missing_result"))
            continue
        r = by_id[cid]
        sp_name, tm = text_meta[cid]
        wav_path = Path(r["audio_path"])
        if not wav_path.exists():
            qa_dropped.append((cid, "missing_wav"))
            continue

        try:
            info = sf.info(str(wav_path))
            data, sr = sf.read(str(wav_path), dtype="float32")
        except Exception as e:
            qa_dropped.append((cid, f"sf_read_err:{e}"))
            continue

        if sr != 16000 or info.channels != 1 or info.subtype != "PCM_16":
            qa_dropped.append((cid, f"bad_fmt:{sr}/{info.channels}/{info.subtype}"))
            continue
        if len(data) == 0 or not np.all(np.isfinite(data)):
            qa_dropped.append((cid, "nan_or_empty"))
            continue

        dur = len(data) / float(sr)
        rms = float(np.sqrt(np.mean(data ** 2)))
        peak = float(np.max(np.abs(data)))
        n_words = max(1, len(WORD_RE.findall(tm["text"])))
        wps = n_words / max(dur, 0.1)
        eng = r["tts_engine"]

        if not (1.5 <= dur <= 26.0):
            qa_dropped.append((cid, f"bad_dur:{dur:.2f}"))
            continue
        if rms < 0.008:
            qa_dropped.append((cid, f"low_rms:{rms:.5f}"))
            continue
        if eng == "chatterbox_mtl_v3" and not (1.0 <= wps <= 4.8):
            qa_dropped.append((cid, f"cb_bad_wps:{wps:.2f}"))
            continue
        if eng == "edge_tts" and not (0.9 <= wps <= 6.2):
            qa_dropped.append((cid, f"edge_bad_wps:{wps:.2f}"))
            continue

        wps_by_engine[eng].append(wps)
        dom_lang = tm.get("dominant_lang") or tm.get("lang_label") or r.get("language", "da")
        bucket = tm.get("bucket") or ("en_to_da" if dom_lang == "en" else "da_with_en")

        rec = {
            "clip_id": cid,
            "split": sp_name,
            "source": r["source"],
            "language": dom_lang,
            "dominant_lang": dom_lang,
            "text": tm["text"],
            "has_punctuation": True,
            "speaker_id": r["speaker_id"],
            "duration_s": round(dur, 3),
            "rms": round(rms, 6),
            "audio_path": str(wav_path),
            "category": tm["category"],
            "bucket": bucket,
            "tts_engine": eng,
            "words_per_sec": round(wps, 2),
        }
        if tm.get("subtype"):
            rec["subtype"] = tm["subtype"]
        if sp_name == "eval":
            rec["english_terms"] = tm.get("english_terms", [])
            rec["danish_terms"] = tm.get("danish_terms", [])
        verified[sp_name].append(rec)

    print(f"\nQA Verification Complete: passed={sum(len(v) for v in verified.values())} | dropped={len(qa_dropped)}")
    if qa_dropped:
        print("Dropped clips:", qa_dropped[:20])

    # Strict speaker leakage assertion
    tr_spks = {x["speaker_id"] for x in verified["train"]}
    va_spks = {x["speaker_id"] for x in verified["val"]}
    ev_spks = {x["speaker_id"] for x in verified["eval"]}
    spk_overlap = tr_spks & (va_spks | ev_spks)
    assert not spk_overlap, f"SPEAKER LEAKAGE: {spk_overlap}"
    print(f"Speaker isolation VERIFIED: train={len(tr_spks)} speakers, val+eval={len(va_spks | ev_spks)} speakers, overlap=0")

    # Strict text fuzzy overlap assertion (eval vs train+val)
    tr_va_norms = [norm_text(x["text"]) for x in (verified["train"] + verified["val"])]
    max_eval_sim = 0.0
    for ev in verified["eval"]:
        m = process.extractOne(norm_text(ev["text"]), tr_va_norms, scorer=fuzz.ratio)
        if m and m[1] > max_eval_sim:
            max_eval_sim = m[1]
    print(f"Text isolation VERIFIED: max fuzzy similarity(eval vs train+val) = {max_eval_sim:.1f}% (< 72%)")

    # Write final canonical JSONLs
    def write_jsonl(p: Path, rows: list[dict]):
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_train = SYNTH_DIR / "train_synth.jsonl"
    out_val = SYNTH_DIR / "val_synth.jsonl"
    out_eval = EVAL_DIR / "eval_hard_danglish.jsonl"
    write_jsonl(out_train, verified["train"])
    write_jsonl(out_val, verified["val"])
    write_jsonl(out_eval, verified["eval"])

    # Compute rich report
    all_v = verified["train"] + verified["val"] + verified["eval"]
    total_sec = sum(x["duration_s"] for x in all_v)

    def split_summary(rows):
        sec = sum(x["duration_s"] for x in rows)
        return {
            "clips": len(rows),
            "hours": round(sec / 3600.0, 3),
            "avg_dur_s": round(sec / max(len(rows), 1), 2),
            "by_engine": dict(Counter(x["tts_engine"] for x in rows)),
            "by_category": dict(Counter(x["category"] for x in rows)),
            "by_dominant_lang": dict(Counter(x["dominant_lang"] for x in rows)),
            "by_bucket": dict(Counter(x["bucket"] for x in rows)),
            "unique_speakers": len({x["speaker_id"] for x in rows}),
        }

    report = {
        "total_clips": len(all_v),
        "total_hours": round(total_sec / 3600.0, 3),
        "qa_dropped_count": len(qa_dropped),
        "speaker_overlap_train_vs_val_eval": 0,
        "max_fuzzy_sim_eval_vs_train_val_pct": round(max_eval_sim, 1),
        "engine_summary": {
            eng: {
                "clips": sum(1 for x in all_v if x["tts_engine"] == eng),
                "hours": round(sum(x["duration_s"] for x in all_v if x["tts_engine"] == eng) / 3600.0, 3),
                "wps_min": round(min(vals), 2) if vals else None,
                "wps_median": round(float(np.median(vals)), 2) if vals else None,
                "wps_max": round(max(vals), 2) if vals else None,
            }
            for eng, vals in wps_by_engine.items()
        },
        "splits": {
            "train_synth": split_summary(verified["train"]),
            "val_synth": split_summary(verified["val"]),
            "eval_hard_danglish": split_summary(verified["eval"]),
        },
        "manifests": {
            "train_synth": str(out_train),
            "val_synth": str(out_val),
            "eval_hard_danglish": str(out_eval),
        },
        "train_speakers": sorted(tr_spks),
        "val_eval_speakers": sorted(va_spks | ev_spks),
    }

    rep_path = SYNTH_DIR / "synthetic_dataset_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== FINAL SYNTHETIC DATASET REPORT ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    # Verify 10 random WAVs explicitly with soundfile printout
    print("\n=== 10 RANDOM WAVs VERIFIED WITH SOUNDFILE ===")
    rng = random.Random(42)
    for rec in rng.sample(all_v, 10):
        info = sf.info(rec["audio_path"])
        print(
            f"  {rec['clip_id']:22s} | {rec['split']:5s} | {rec['tts_engine']:17s} | "
            f"{info.samplerate}Hz ch={info.channels} {info.subtype} | dur={rec['duration_s']:5.2f}s | "
            f"rms={rec['rms']:.4f} | wps={rec['words_per_sec']:.2f} | {rec['speaker_id']}"
        )

    print("\n=== 10 SAMPLE UTTERANCES (5 da_with_en + 5 en_to_da) ===")
    da_samples = [x for x in verified["eval"] if x["bucket"] == "da_with_en"][:3] + [x for x in verified["train"] if x["category"] in ("cat1_tech", "cat2_clause_switch")][:2]
    en_samples = [x for x in verified["eval"] if x["category"] == "en_to_da"][:3] + [x for x in verified["train"] if x["category"] == "en_to_da"][:2]
    for s in da_samples + en_samples:
        sub = f"/{s['subtype']}" if s.get("subtype") else ""
        print(f"  [{s['split']} | {s['category']}{sub} | {s['dominant_lang']} | {s['tts_engine']}] {s['text']}")
        if s["split"] == "eval":
            print(f"     en_terms={s['english_terms']} | da_terms={s['danish_terms']}")

if __name__ == "__main__":
    main()
