#!/usr/bin/env python3
"""
Independent audit of all Pure Danish, Pure/Accented English, and Eval manifests & WAV files.
Verifies:
  1. Exact JSONL schema & non-empty fields.
  2. Every WAV exists, is 16 kHz mono PCM_16, 2.0s <= dur <= 26.0s, rms >= 0.008, clip <= 0.05.
  3. Zero leakage:
     - Zero clip_id overlap across any splits/manifests
     - Zero audio_path overlap across any splits/manifests
     - Zero speaker_id overlap between train vs val, train vs eval, val vs eval
     - Zero exact normalized text overlap between train vs eval (and reports any accidental overlap)
     - Zero forbidden syvai shards (00689, 00690, 00691)
     - TTS speaker refs strictly drawn from train_da only (zero overlap with val/eval)
  4. Summary tables: exact clip counts, hours, per-source breakdown, casing & punctuation stats.
"""
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

DATA_ROOT = os.path.expanduser("~/danglish-asr/data")
REQUIRED_KEYS = {
    "clip_id", "split", "source", "language", "text",
    "has_punctuation", "speaker_id", "duration_s", "rms", "audio_path",
}
MANIFESTS = [
    os.path.join(DATA_ROOT, "hf_danish", "train_da.jsonl"),
    os.path.join(DATA_ROOT, "hf_danish", "val_da.jsonl"),
    os.path.join(DATA_ROOT, "eval", "eval_coral_conv.jsonl"),
    os.path.join(DATA_ROOT, "eval", "eval_fleurs_da.jsonl"),
    os.path.join(DATA_ROOT, "eval", "eval_cv17_da.jsonl"),
    os.path.join(DATA_ROOT, "hf_english", "train_en.jsonl"),
    os.path.join(DATA_ROOT, "hf_english", "val_en.jsonl"),
    os.path.join(DATA_ROOT, "eval", "eval_voxpopuli_en_accented.jsonl"),
    os.path.join(DATA_ROOT, "eval", "eval_edacc_en.jsonl"),
    os.path.join(DATA_ROOT, "eval", "eval_fleurs_en.jsonl"),
]


def verify_wav(path: str) -> tuple[bool, str]:
    if not os.path.exists(path):
        return False, f"MISSING: {path}"
    try:
        info = sf.info(path)
        if info.samplerate != 16000 or info.channels != 1 or info.subtype != "PCM_16":
            return False, f"BAD_FORMAT ({info.samplerate}Hz, {info.channels}ch, {info.subtype}): {path}"
        x, sr = sf.read(path, dtype="float32", always_2d=False)
        dur = len(x) / float(sr)
        rms = float(np.sqrt(np.mean(x * x))) if len(x) > 0 else 0.0
        clip = float(np.mean(np.abs(x) >= 0.99)) if len(x) > 0 else 1.0
        if not (2.0 <= dur <= 26.0):
            return False, f"BAD_DUR ({dur:.3f}s): {path}"
        if rms < 0.008:
            return False, f"LOW_RMS ({rms:.5f}): {path}"
        if clip > 0.05:
            return False, f"HIGH_CLIP ({clip:.4f}): {path}"
        return True, ""
    except Exception as e:
        return False, f"READ_ERR ({e}): {path}"


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def main():
    all_by_manifest = {}
    all_paths = []
    schema_errors = 0

    print("=== 1. MANIFEST & PER-SOURCE SUMMARY ===")
    for mp in MANIFESTS:
        recs = load_jsonl(mp)
        all_by_manifest[mp] = recs
        if not recs:
            print(f"[MISSING/EMPTY] {mp}")
            continue
        for r in recs:
            if set(r.keys()) != REQUIRED_KEYS:
                schema_errors += 1
            if not r["text"] or not r["clip_id"] or not r["speaker_id"]:
                schema_errors += 1
            all_paths.append(r["audio_path"])

        hrs = sum(r["duration_s"] for r in recs) / 3600.0
        n = len(recs)
        hp = sum(1 for r in recs if r["has_punctuation"]) / n * 100.0
        sc = sum(1 for r in recs if r["text"][0].isupper()) / n * 100.0
        au = sum(1 for r in recs if r["text"] == r["text"].upper() and any(c.isalpha() for c in r["text"])) / n * 100.0
        ep = sum(1 for r in recs if re.search(r"[.!?]$", r["text"])) / n * 100.0
        nspks = len(set(r["speaker_id"] for r in recs))
        print(f"\n{os.path.relpath(mp, DATA_ROOT)}: {n} clips | {hrs:.2f}h | {nspks} speakers | punct={hp:.1f}% | ends_punct={ep:.1f}% | starts_cap={sc:.1f}% | all_upper={au:.1f}%")

        by_src = defaultdict(list)
        for r in recs:
            src_key = "voxpopuli_en_accented" if r["source"].startswith("voxpopuli_en_") else r["source"]
            by_src[src_key].append(r)
        for sk, srs in sorted(by_src.items()):
            shrs = sum(x["duration_s"] for x in srs) / 3600.0
            shp = sum(1 for x in srs if x["has_punctuation"]) / len(srs) * 100.0
            sep = sum(1 for x in srs if re.search(r"[.!?]$", x["text"])) / len(srs) * 100.0
            snspks = len(set(x["speaker_id"] for x in srs))
            print(f"  - {sk:24s}: {len(srs):5d} clips | {shrs:5.2f}h | {snspks:4d} spks | has_punct={shp:5.1f}% | ends_punct={sep:5.1f}%")

    print(f"\nSchema errors: {schema_errors}")

    print("\n=== 2. FULL WAV AUDIO VERIFICATION (ALL CLIPS) ===")
    uniq_paths = sorted(set(all_paths))
    bad = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for ok, msg in ex.map(verify_wav, uniq_paths, chunksize=64):
            if not ok:
                bad.append(msg)
    print(f"Verified {len(uniq_paths)} unique WAVs -> {len(bad)} failures")
    for b in bad[:15]:
        print("  FAIL:", b)

    print("\n=== 3. ZERO-LEAKAGE AUDIT ===")
    by_split_clips = defaultdict(set)
    by_split_paths = defaultdict(set)
    by_split_spks = defaultdict(set)
    by_split_texts = defaultdict(set)
    forbidden_hits = 0

    for mp, recs in all_by_manifest.items():
        for r in recs:
            sp = r["split"]
            by_split_clips[sp].add(r["clip_id"])
            by_split_paths[sp].add(r["audio_path"])
            by_split_spks[sp].add(r["speaker_id"])
            by_split_texts[sp].add(r["text"].strip().lower())
            if r["language"] == "da" and any(f"shard_{s:05d}" in r["speaker_id"] or f"/{s:05d}/" in r["audio_path"] for s in (689, 690, 691)):
                forbidden_hits += 1

    for a, b in [("train", "val"), ("train", "eval"), ("val", "eval")]:
        c_ov = by_split_clips[a] & by_split_clips[b]
        p_ov = by_split_paths[a] & by_split_paths[b]
        s_ov = by_split_spks[a] & by_split_spks[b]
        t_ov = by_split_texts[a] & by_split_texts[b]
        print(f"  {a} vs {b}: clip_id_overlap={len(c_ov)}, audio_path_overlap={len(p_ov)}, speaker_id_overlap={len(s_ov)}, exact_text_overlap={len(t_ov)}")
        if s_ov:
            print("    SPEAKER LEAK:", list(s_ov)[:10])
        if t_ov:
            print("    TEXT OVERLAP SAMPLE:", list(t_ov)[:5])
    print(f"  Forbidden syvai shard (00689/00690/00691) hits: {forbidden_hits}")

    # Check TTS speaker refs
    ref_manifest = os.path.join(DATA_ROOT, "hf_danish", "tts_speaker_refs", "speaker_refs.jsonl")
    refs = load_jsonl(ref_manifest)
    if refs:
        ref_bad = 0
        for rr in refs:
            ok, msg = verify_wav(rr["audio_path"])
            if not ok or not (6.0 <= rr["duration_s"] <= 10.0):
                ref_bad += 1
                print("  REF FAIL:", msg, rr["duration_s"])
        ref_src_ids = {rr["source_clip_id"] for rr in refs}
        in_train = len(ref_src_ids & by_split_clips["train"])
        in_val_eval = len(ref_src_ids & (by_split_clips["val"] | by_split_clips["eval"]))
        f0s = [rr["median_f0_hz"] for rr in refs]
        print(f"\n=== 4. TTS SPEAKER REFS AUDIT ===")
        print(f"  Count: {len(refs)} WAVs | bad={ref_bad} | in_train_da={in_train}/{len(refs)} | in_val_or_eval={in_val_eval}")
        print(f"  Duration range: {min(rr['duration_s'] for rr in refs):.2f}s .. {max(rr['duration_s'] for rr in refs):.2f}s")
        print(f"  RMS range:      {min(rr['rms'] for rr in refs):.4f} .. {max(rr['rms'] for rr in refs):.4f}")
        print(f"  Pitch F0 range: {min(f0s):.1f}Hz .. {max(f0s):.1f}Hz (low<165Hz: {sum(1 for f in f0s if f<165)}, high>=165Hz: {sum(1 for f in f0s if f>=165)})")
        print(f"  Sources:        {dict(Counter(rr['source'] for rr in refs))}")
        print(f"  Unique shards:  {len(set(rr['speaker_id'] for rr in refs))}")


if __name__ == "__main__":
    main()
