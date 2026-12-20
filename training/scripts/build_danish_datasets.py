#!/usr/bin/env python3
"""
Build Pure Danish training, validation, held-out eval benchmarks, and 25 TTS speaker refs on md-dgx.
All audio normalized to 16 kHz mono 16-bit PCM WAV with strict quality gates and zero-leakage splits.
"""
import csv
import json
import os
import random
import re
import shutil
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.expanduser("~/danglish-asr/scripts"))
from audio_utils import (
    clean_text,
    ends_with_punctuation,
    frame_snr_db,
    make_manifest_record,
    normalize_and_verify_audio,
    read_parquet_audio_rows,
)

TOKEN = os.environ.get("HF_TOKEN")
DATA_ROOT = os.path.expanduser("~/danglish-asr/data")
CACHE_DIR = os.path.join(DATA_ROOT, "_hf_cache")
DA_ROOT = os.path.join(DATA_ROOT, "hf_danish")
EVAL_ROOT = os.path.join(DATA_ROOT, "eval")
FORBIDDEN_SHARDS = {689, 690, 691}  # cv17 & fleurs inside syvai unified - NEVER TOUCH!

NOTA_BAD_RE = re.compile(
    r"(\b\d{1,2}[:.]\d{2}\b|\*|DR\s*P\d|DR\s*\d|TV\s*2|Punktbog|Lydbog\s*\d|E-bog|"
    r"Indlæst af|Spilletid:|Radio/TV|programflade|lør-søn|man-fre|man-søn|man-tors|"
    r"søn-fre|tir-ons|tirs-tors|Afs\.\s*\d|\(\d+:\d+\)|Denne oversigt over radio|"
    r"oversigt over radio|Information om TV|produceret i \d{4} af Nota|"
    r"produceret af Nota|ophavsretslovens|Ansv\.\s*redaktør|Fås på punkt|"
    r"^[A-ZÆØÅ][a-zæøå-]+,\s+[A-ZÆØÅ][a-zæøå]+\.?:\s)",
    re.IGNORECASE,
)

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(DA_ROOT, exist_ok=True)
os.makedirs(EVAL_ROOT, exist_ok=True)


def dl(repo: str, filename: str) -> str:
    return hf_hub_download(
        repo_id=repo,
        filename=filename,
        repo_type="dataset",
        token=TOKEN,
        cache_dir=CACHE_DIR,
    )


def _process_one(job: tuple) -> dict | None:
    (
        clip_id, split, source, language, text, speaker_id,
        audio_bytes, out_wav, min_dur, max_dur, norm_low_gain,
    ) = job
    meta = normalize_and_verify_audio(
        audio_bytes=audio_bytes,
        out_wav_path=out_wav,
        min_dur=min_dur,
        max_dur=max_dur,
        min_rms=0.008,
        max_clip_ratio=0.05,
        normalize_low_gain=norm_low_gain,
    )
    if meta is None:
        return None
    return make_manifest_record(
        clip_id=clip_id,
        split=split,
        source=source,
        language=language,
        text=text,
        speaker_id=speaker_id,
        audio_meta=meta,
    )


def run_jobs_parallel(jobs: list[tuple], max_workers: int = 12) -> list[dict]:
    records = []
    if not jobs:
        return records
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_process_one, j) for j in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is not None:
                records.append(rec)
    records.sort(key=lambda r: r["clip_id"])
    return records


def extract_syvai_shard(
    ver_idx: int,
    expected_uni_idx: int,
    target_source: str,
    split: str,
    out_dir: str,
    target_hours: float | None,
    target_clips: int | None,
    seed: int,
    row_min: int = 0,
    row_max: int = 10_000_000,
    require_verified_only: bool = False,
    max_cer: float = 0.05,
    min_words: int = 3,
    min_dur: float = 2.0,
    max_dur: float = 26.0,
    require_clean_punct_sent: bool = False,
    nota_filter: bool = False,
    seen_texts: set | None = None,
    manifest_source_name: str | None = None,
    normalize_low_gain: bool = False,
    cand_buffer_mult: float = 1.4,
    workers: int = 12,
) -> list[dict]:
    assert expected_uni_idx not in FORBIDDEN_SHARDS, f"FORBIDDEN SHARD {expected_uni_idx}!"
    ver_file = f"data/train-{ver_idx:05d}.parquet"
    uni_file = f"data/train-{expected_uni_idx:05d}.parquet"

    vp = dl("syvai/danish-asr-verified", ver_file)
    vdf = pq.read_table(
        vp,
        columns=[
            "key", "src_file", "src_row", "text", "verified",
            "cer_teacher_vs_ref", "source", "duration_s",
        ],
    ).to_pandas()

    vdf = vdf[vdf["src_file"] == uni_file]
    if len(vdf) == 0:
        raise RuntimeError(f"Shard mapping mismatch: {ver_file} does not reference {uni_file}")

    vdf = vdf[vdf["source"] == target_source]
    vdf = vdf[(vdf["src_row"] >= row_min) & (vdf["src_row"] < row_max)]
    vdf = vdf[(vdf["duration_s"] >= min_dur) & (vdf["duration_s"] <= max_dur)]
    if require_verified_only:
        vdf = vdf[vdf["verified"] == True]
    else:
        vdf = vdf[(vdf["verified"] == True) | (vdf["cer_teacher_vs_ref"] <= max_cer)]

    candidates = []
    for _, r in vdf.iterrows():
        t = clean_text(r["text"])
        if not t or len(t.split()) < min_words:
            continue
        if nota_filter and NOTA_BAD_RE.search(t):
            continue
        if require_clean_punct_sent:
            if not (t[0].isupper() and ends_with_punctuation(t)):
                continue
        if seen_texts is not None:
            norm = t.lower()
            if norm in seen_texts:
                continue
            seen_texts.add(norm)
        candidates.append((int(r["src_row"]), str(r["key"]), t, float(r["duration_s"])))

    if not candidates:
        return []

    rng = random.Random(seed)
    rng.shuffle(candidates)

    selected = []
    est_sec = 0.0
    for c in candidates:
        selected.append(c)
        est_sec += c[3]
        if target_clips is not None and len(selected) >= int(target_clips * cand_buffer_mult) + 25:
            break
        if target_hours is not None and est_sec >= target_hours * 3600.0 * cand_buffer_mult:
            break

    up = dl("syvai/danish-asr-unified", uni_file)
    meta_df = pq.read_table(up, columns=["text", "source"]).to_pandas()
    wanted_rows = {c[0] for c in selected}
    audio_map = read_parquet_audio_rows(up, wanted_rows)

    msrc = manifest_source_name or target_source
    spk_id = f"{msrc}_shard_{expected_uni_idx:05d}"
    jobs = []
    for src_row, key, vtext, _est_dur in selected:
        if src_row not in audio_map:
            continue
        if meta_df.at[src_row, "source"] != target_source:
            continue
        clip_id = f"{msrc}_{expected_uni_idx:05d}_{src_row:05d}"
        out_wav = os.path.join(out_dir, f"{expected_uni_idx:05d}", f"{clip_id}.wav")
        final_text = clean_text(meta_df.at[src_row, "text"]) or vtext
        jobs.append((
            clip_id, split, msrc, "da", final_text, spk_id,
            audio_map[src_row], out_wav, min_dur, max_dur, normalize_low_gain,
        ))

    recs = run_jobs_parallel(jobs, max_workers=workers)
    rng2 = random.Random(seed + 999)
    rng2.shuffle(recs)
    kept = []
    kept_sec = 0.0
    for r in recs:
        kept.append(r)
        kept_sec += r["duration_s"]
        if target_clips is not None and len(kept) >= target_clips:
            break
        if target_hours is not None and kept_sec >= target_hours * 3600.0:
            break
    kept_paths = {r["audio_path"] for r in kept}
    for r in recs:
        if r["audio_path"] not in kept_paths and os.path.exists(r["audio_path"]):
            try:
                os.remove(r["audio_path"])
            except OSError:
                pass
    kept.sort(key=lambda r: r["clip_id"])
    return kept


def build_fleurs_da_eval(target_clips: int = 200, workers: int = 12) -> list[dict]:
    """
    Scan ALL google/fleurs da_dk test clips with strict native rms >= 0.008 (NO gain boost),
    then pick 1 clip per unique sentence_id (alternating Male/Female) up to target_clips.
    """
    print("\n=== Building FLEURS da_dk test eval (strict native rms>=0.008) ===")
    tsv_path = dl("google/fleurs", "data/da_dk/test.tsv")
    tar_path = dl("google/fleurs", "data/da_dk/audio/test.tar.gz")

    rows = list(csv.reader(open(tsv_path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    meta_by_fname = {}
    for r in rows:
        if len(r) < 7:
            continue
        sent_id, fname, raw_text, _norm, _chars, _nsamp, gender = r[:7]
        raw_text = clean_text(raw_text)
        if raw_text:
            meta_by_fname[fname] = (sent_id, raw_text, gender)

    out_dir = os.path.join(EVAL_ROOT, "fleurs_da")
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    sent_by_clip = {}
    gender_by_clip = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            base = os.path.basename(member.name)
            if base not in meta_by_fname:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            sid, raw_text, gender = meta_by_fname[base]
            clip_id = f"fleurs_da_{sid}_{os.path.splitext(base)[0]}"
            out_wav = os.path.join(out_dir, f"{clip_id}.wav")
            spk_id = f"fleurs_da_{gender.lower()}_{os.path.splitext(base)[0][-6:]}"
            sent_by_clip[clip_id] = sid
            gender_by_clip[clip_id] = gender
            jobs.append((clip_id, "eval", "fleurs_da", "da", raw_text, spk_id, fobj.read(), out_wav, 2.0, 26.0, False))

    recs = run_jobs_parallel(jobs, max_workers=workers)
    # Pick 1 clip per unique sentence_id first (prefer alternating gender)
    by_sent = defaultdict(list)
    for r in recs:
        by_sent[sent_by_clip[r["clip_id"]]].append(r)

    rng = random.Random(42)
    sids = sorted(by_sent.keys())
    rng.shuffle(sids)
    kept = []
    used_ids = set()
    for i, sid in enumerate(sids):
        if len(kept) >= target_clips:
            break
        opts = by_sent[sid]
        pref_g = "FEMALE" if i % 2 == 0 else "MALE"
        pref = [o for o in opts if gender_by_clip[o["clip_id"]] == pref_g]
        pick = rng.choice(pref) if pref else rng.choice(opts)
        kept.append(pick)
        used_ids.add(pick["clip_id"])

    if len(kept) < target_clips:
        rem = [r for r in recs if r["clip_id"] not in used_ids]
        rng.shuffle(rem)
        kept.extend(rem[:target_clips - len(kept)])

    kept_paths = {r["audio_path"] for r in kept}
    for r in recs:
        if r["audio_path"] not in kept_paths and os.path.exists(r["audio_path"]):
            os.remove(r["audio_path"])
    kept.sort(key=lambda r: r["clip_id"])
    hrs = sum(r["duration_s"] for r in kept) / 3600.0
    nsents = len(set(sent_by_clip[r["clip_id"]] for r in kept))
    print(f"  FLEURS da_dk eval: {len(kept)} clips ({nsents} unique sentences), {hrs:.2f}h")
    return kept


def build_cv17_da_eval(target_clips: int = 200, workers: int = 12) -> list[dict]:
    print("\n=== Building Common Voice 17.0 da test eval ===")
    api = HfApi(token=TOKEN)
    files = sorted([
        f for f in api.list_repo_files("fixie-ai/common_voice_17_0", repo_type="dataset")
        if f.startswith("da/test/") and f.endswith(".parquet")
    ])

    by_client = defaultdict(list)
    for fidx, f in enumerate(files):
        p = dl("fixie-ai/common_voice_17_0", f)
        df = pq.read_table(p, columns=["client_id", "sentence", "up_votes", "down_votes", "segment"]).to_pandas()
        good_idx = []
        for i, r in df.iterrows():
            if r["segment"] == "Benchmark" or r["down_votes"] > 0:
                continue
            sent = clean_text(r["sentence"])
            if len(sent.split()) < 4:
                continue
            if not (sent[0].isupper() and ends_with_punctuation(sent)):
                continue
            good_idx.append((i, str(r["client_id"]), sent))
        if not good_idx:
            continue
        aud_map = read_parquet_audio_rows(p, {x[0] for x in good_idx})
        for row_i, cid, sent in good_idx:
            if row_i in aud_map:
                by_client[cid].append((fidx, row_i, cid, sent, aud_map[row_i]))

    rng = random.Random(42)
    clients = sorted(by_client.keys())
    rng.shuffle(clients)
    for cid in clients:
        rng.shuffle(by_client[cid])

    selected = []
    idx_per_client = {cid: 0 for cid in clients}
    while len(selected) < int(target_clips * 1.4) + 30:
        added = False
        for cid in clients:
            i = idx_per_client[cid]
            if i < len(by_client[cid]):
                selected.append(by_client[cid][i])
                idx_per_client[cid] += 1
                added = True
                if len(selected) >= int(target_clips * 1.4) + 30:
                    break
        if not added:
            break

    out_dir = os.path.join(EVAL_ROOT, "cv17_da")
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for fidx, row_i, cid, sent, b in selected:
        clip_id = f"cv17_da_test_{fidx:02d}_{row_i:05d}"
        out_wav = os.path.join(out_dir, f"{clip_id}.wav")
        spk_id = f"cv17_da_{cid[:16]}"
        jobs.append((clip_id, "eval", "cv17_da", "da", sent, spk_id, b, out_wav, 2.0, 26.0, False))

    recs = run_jobs_parallel(jobs, max_workers=workers)
    by_spk = defaultdict(list)
    for r in recs:
        by_spk[r["speaker_id"]].append(r)
    spks = sorted(by_spk.keys())
    rng.shuffle(spks)
    kept = []
    pos = {s: 0 for s in spks}
    while len(kept) < target_clips:
        added = False
        for s in spks:
            if pos[s] < len(by_spk[s]):
                kept.append(by_spk[s][pos[s]])
                pos[s] += 1
                added = True
                if len(kept) >= target_clips:
                    break
        if not added:
            break

    kept_paths = {r["audio_path"] for r in kept}
    for r in recs:
        if r["audio_path"] not in kept_paths and os.path.exists(r["audio_path"]):
            os.remove(r["audio_path"])
    kept.sort(key=lambda r: r["clip_id"])
    hrs = sum(r["duration_s"] for r in kept) / 3600.0
    nspk = len(set(r["speaker_id"] for r in kept))
    print(f"  CV17 da test eval: {len(kept)} clips, {nspk} speakers, {hrs:.2f}h")
    return kept


def extract_tts_speaker_refs(train_da_records: list[dict], n_refs: int = 25) -> list[dict]:
    """
    Select 25 diverse, crystal-clear 6-10s Danish speaker reference WAVs strictly from TRAIN split ONLY.
    Requires high SNR (>= 18 dB), strong RMS (>= 0.035), zero clipping, balances male/female F0,
    and maximizes MFCC speaker diversity across distinct shards!
    """
    print("\n=== Extracting 25 diverse crisp Danish TTS speaker refs (TRAIN ONLY) ===")
    ref_dir = os.path.join(DA_ROOT, "tts_speaker_refs")
    os.makedirs(ref_dir, exist_ok=True)

    cands = [
        r for r in train_da_records
        if r["split"] == "train"
        and r["source"] in ("coral_conversation", "coral_read_aloud")
        and 6.0 <= r["duration_s"] <= 10.0
        and r["rms"] >= 0.035
        and len(r["text"].split()) >= 10
    ]
    print(f"  Initial candidate pool (6-10s, rms>=0.035, >=10 words): {len(cands)}")

    by_shard = defaultdict(list)
    for r in cands:
        by_shard[r["speaker_id"]].append(r)

    pool = []
    for spk, items in sorted(by_shard.items()):
        items_sorted = sorted(items, key=lambda r: (-min(r["rms"], 0.12), abs(r["duration_s"] - 8.0)))
        limit = 30 if "coral_read_aloud" in spk else 6
        pool.extend(items_sorted[:limit])

    print(f"  Analyzing acoustic embeddings (SNR + MFCC + F0) for {len(pool)} candidates...")
    analyzed = []
    for r in pool:
        try:
            x, sr = sf.read(r["audio_path"], dtype="float32")
            peak = float(np.max(np.abs(x)))
            if peak >= 0.96:
                continue
            snr = frame_snr_db(x, sr)
            if snr < 18.0:
                continue
            silence_ratio = float(np.mean(np.abs(x) < 0.005))
            if silence_ratio > 0.28:
                continue
            mfcc = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=20)
            emb = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            f0 = librosa.yin(x, fmin=70, fmax=320, sr=sr)
            voiced = f0[(f0 > 75) & (f0 < 310)]
            if len(voiced) < 10:
                continue
            med_f0 = float(np.median(voiced))
            analyzed.append((r, emb, med_f0, silence_ratio, snr))
        except Exception:
            continue

    print(f"  Valid high-SNR (>=18dB) analyzed candidates: {len(analyzed)}")
    low_pitch = [a for a in analyzed if a[2] < 165.0]
    high_pitch = [a for a in analyzed if a[2] >= 165.0]
    print(f"  Pitch split: low/male-like (<165Hz)={len(low_pitch)}, high/female-like (>=165Hz)={len(high_pitch)}")

    def farthest_point_select(group, k, already_selected, used_conv_shards):
        chosen = []
        avail = list(group)
        while len(chosen) < k and avail:
            best_i = None
            best_score = -1.0
            for i, (r, emb, med_f0, sil, snr) in enumerate(avail):
                is_conv = r["source"] == "coral_conversation"
                if is_conv and r["speaker_id"] in used_conv_shards:
                    continue
                if not already_selected and not chosen:
                    score = snr
                else:
                    refs = [x[1] for x in already_selected] + [x[1] for x in chosen]
                    score = min(1.0 - float(np.dot(emb, ref_emb)) for ref_emb in refs)
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i is None:
                for i, (r, emb, med_f0, sil, snr) in enumerate(avail):
                    refs = [x[1] for x in already_selected] + [x[1] for x in chosen]
                    score = min(1.0 - float(np.dot(emb, ref_emb)) for ref_emb in refs) if refs else snr
                    if score > best_score:
                        best_score = score
                        best_i = i
            if best_i is None:
                break
            item = avail.pop(best_i)
            chosen.append(item)
            if item[0]["source"] == "coral_conversation":
                used_conv_shards.add(item[0]["speaker_id"])
        return chosen

    used_conv_shards = set()
    sel_low = farthest_point_select(low_pitch, 13, [], used_conv_shards)
    sel_high = farthest_point_select(high_pitch, n_refs - len(sel_low), sel_low, used_conv_shards)
    selected = sel_low + sel_high
    if len(selected) < n_refs:
        rem = [a for a in analyzed if a[0]["clip_id"] not in {x[0]["clip_id"] for x in selected}]
        selected.extend(farthest_point_select(rem, n_refs - len(selected), selected, used_conv_shards))

    # Clear old refs if re-running
    for f in os.listdir(ref_dir):
        if f.startswith("ref_") and f.endswith(".wav"):
            os.remove(os.path.join(ref_dir, f))

    ref_records = []
    for idx, (r, _emb, med_f0, sil, snr) in enumerate(selected[:n_refs], start=1):
        dst = os.path.join(ref_dir, f"ref_{idx:02d}.wav")
        shutil.copy2(r["audio_path"], dst)
        ref_records.append({
            "ref_id": f"ref_{idx:02d}",
            "source_clip_id": r["clip_id"],
            "source": r["source"],
            "speaker_id": r["speaker_id"],
            "duration_s": r["duration_s"],
            "rms": r["rms"],
            "snr_db": round(snr, 1),
            "median_f0_hz": round(med_f0, 1),
            "silence_ratio": round(sil, 3),
            "text": r["text"],
            "audio_path": os.path.abspath(dst),
        })

    ref_manifest = os.path.join(ref_dir, "speaker_refs.jsonl")
    with open(ref_manifest, "w", encoding="utf-8") as f:
        for rr in ref_records:
            f.write(json.dumps(rr, ensure_ascii=False) + "\n")
    print(f"  Saved {len(ref_records)} crisp TTS speaker refs to {ref_dir} ({ref_manifest})")
    return ref_records


def write_jsonl(path: str, records: list[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    hrs = sum(r["duration_s"] for r in records) / 3600.0
    punct_pct = 100.0 * sum(1 for r in records if r["has_punctuation"]) / max(len(records), 1)
    print(f"[WROTE] {path}: {len(records)} clips, {hrs:.2f}h, has_punctuation={punct_pct:.1f}%")


def main():
    workers = 12
    train_da = []
    val_da = []

    # 1. coral_conversation TRAIN: unified 00623..00649 (verified 00615..00641) -> target ~14.0 hours across 27 shards
    # Uses normalize_low_gain=True (SNR>=12dB gate + float32 gain to 0.06 RMS before PCM16) for low-preamp studio recordings!
    print("\n=== 1. coral_conversation TRAIN (shards 00623..00649, target ~14.0h) ===")
    coral_conv_train = []
    out_cc_train = os.path.join(DA_ROOT, "coral_conversation", "train")
    per_shard_hrs = 14.3 / 27.0
    for uni_idx in range(623, 650):
        ver_idx = uni_idx - 8
        row_max = 4700 if uni_idx == 649 else 10_000_000
        recs = extract_syvai_shard(
            ver_idx=ver_idx,
            expected_uni_idx=uni_idx,
            target_source="coral_conversation",
            split="train",
            out_dir=out_cc_train,
            target_hours=per_shard_hrs,
            target_clips=None,
            seed=1000 + uni_idx,
            row_min=0,
            row_max=row_max,
            require_verified_only=False,
            max_cer=0.05,
            min_words=3,
            min_dur=2.0,
            max_dur=26.0,
            normalize_low_gain=True,
            cand_buffer_mult=2.2,
            workers=workers,
        )
        coral_conv_train.extend(recs)
        sh_hrs = sum(r["duration_s"] for r in recs) / 3600.0
        cum_hrs = sum(r["duration_s"] for r in coral_conv_train) / 3600.0
        print(f"  shard {uni_idx:05d}: +{len(recs)} clips ({sh_hrs:.2f}h) | cum={len(coral_conv_train)} ({cum_hrs:.2f}h)")
    train_da.extend(coral_conv_train)

    # 2. coral_conversation VAL: unified 00650 (verified 00642) -> ~1.0h (~550 clips)
    print("\n=== 2. coral_conversation VAL (shard 00650, target ~1.0h) ===")
    coral_conv_val = extract_syvai_shard(
        ver_idx=642,
        expected_uni_idx=650,
        target_source="coral_conversation",
        split="val",
        out_dir=os.path.join(DA_ROOT, "coral_conversation", "val"),
        target_hours=1.05,
        target_clips=None,
        seed=2650,
        row_min=200,
        row_max=4800,
        require_verified_only=False,
        max_cer=0.05,
        min_words=3,
        min_dur=2.0,
        max_dur=26.0,
        normalize_low_gain=True,
        cand_buffer_mult=2.2,
        workers=workers,
    )
    val_da.extend(coral_conv_val)
    print(f"  coral_conv val: +{len(coral_conv_val)} clips ({sum(r['duration_s'] for r in coral_conv_val)/3600:.2f}h)")

    # 3. coral_conversation EVAL: unified 00651..00653 (verified 00643..00645) -> 200 clips
    print("\n=== 3. coral_conversation EVAL (shards 00651..00653, target 200 clips) ===")
    eval_coral_conv = []
    for uni_idx, n_tgt, rmin in [(651, 70, 300), (652, 70, 0), (653, 60, 0)]:
        recs = extract_syvai_shard(
            ver_idx=uni_idx - 8,
            expected_uni_idx=uni_idx,
            target_source="coral_conversation",
            split="eval",
            out_dir=os.path.join(EVAL_ROOT, "coral_conv"),
            target_hours=None,
            target_clips=n_tgt,
            seed=3000 + uni_idx,
            row_min=rmin,
            require_verified_only=False,
            max_cer=0.05,
            min_words=3,
            min_dur=2.0,
            max_dur=26.0,
            normalize_low_gain=True,
            cand_buffer_mult=2.5,
            workers=workers,
        )
        eval_coral_conv.extend(recs)
        print(f"  coral_conv eval shard {uni_idx:05d}: +{len(recs)} clips")
    eval_coral_conv = eval_coral_conv[:200]
    write_jsonl(os.path.join(EVAL_ROOT, "eval_coral_conv.jsonl"), eval_coral_conv)

    # 4. coral_read_aloud TRAIN: unified 00564..00565 (verified 00556..00557) -> ~5.0h (verified == True)
    print("\n=== 4. coral_read_aloud TRAIN (shards 00564..00565, target ~5.0h) ===")
    for uni_idx in [564, 565]:
        recs = extract_syvai_shard(
            ver_idx=uni_idx - 8,
            expected_uni_idx=uni_idx,
            target_source="coral_read_aloud",
            split="train",
            out_dir=os.path.join(DA_ROOT, "coral_read_aloud", "train"),
            target_hours=2.55,
            target_clips=None,
            seed=4000 + uni_idx,
            require_verified_only=True,
            min_words=4,
            min_dur=2.0,
            max_dur=26.0,
            normalize_low_gain=False,
            cand_buffer_mult=1.5,
            workers=workers,
        )
        train_da.extend(recs)
        sh_hrs = sum(r["duration_s"] for r in recs) / 3600.0
        print(f"  coral_read_aloud {uni_idx:05d}: +{len(recs)} clips ({sh_hrs:.2f}h)")

    # 5. nota CLEAN PROSE TRAIN: unified 00354..00361 (verified 00348..00355)
    print("\n=== 5. nota CLEAN PUNCTUATED PROSE TRAIN (shards 00354..00361) ===")
    seen_nota = set()
    for uni_idx in range(354, 362):
        recs = extract_syvai_shard(
            ver_idx=uni_idx - 6,
            expected_uni_idx=uni_idx,
            target_source="nota",
            split="train",
            out_dir=os.path.join(DA_ROOT, "nota", "train"),
            target_hours=None,
            target_clips=None,
            seed=5000 + uni_idx,
            require_verified_only=True,
            min_words=6,
            min_dur=2.5,
            max_dur=25.0,
            require_clean_punct_sent=True,
            nota_filter=True,
            seen_texts=seen_nota,
            normalize_low_gain=False,
            workers=workers,
        )
        train_da.extend(recs)
        sh_hrs = sum(r["duration_s"] for r in recs) / 3600.0
        print(f"  nota {uni_idx:05d}: +{len(recs)} clean prose clips ({sh_hrs:.2f}h)")

    # 6. voxpopuli Danish CRISP PUNCTUATED TRAIN (00344..00346) + VAL (00353)
    print("\n=== 6. voxpopuli_da CRISP PUNCTUATED TRAIN (00344..00346) & VAL (00353) ===")
    for uni_idx in [344, 345, 346]:
        recs = extract_syvai_shard(
            ver_idx=uni_idx - 6,
            expected_uni_idx=uni_idx,
            target_source="voxpopuli",
            split="train",
            out_dir=os.path.join(DA_ROOT, "voxpopuli_da", "train"),
            target_hours=1.55,
            target_clips=None,
            seed=6000 + uni_idx,
            require_verified_only=False,
            max_cer=0.03,
            min_words=5,
            min_dur=2.5,
            max_dur=25.0,
            require_clean_punct_sent=True,
            manifest_source_name="voxpopuli_da",
            normalize_low_gain=False,
            cand_buffer_mult=1.5,
            workers=workers,
        )
        train_da.extend(recs)
        sh_hrs = sum(r["duration_s"] for r in recs) / 3600.0
        print(f"  voxpopuli_da train {uni_idx:05d}: +{len(recs)} clips ({sh_hrs:.2f}h)")

    vp_da_val = extract_syvai_shard(
        ver_idx=347,
        expected_uni_idx=353,
        target_source="voxpopuli",
        split="val",
        out_dir=os.path.join(DA_ROOT, "voxpopuli_da", "val"),
        target_hours=0.5,
        target_clips=100,
        seed=6353,
        require_verified_only=False,
        max_cer=0.03,
        min_words=5,
        min_dur=2.5,
        max_dur=25.0,
        require_clean_punct_sent=True,
        manifest_source_name="voxpopuli_da",
        normalize_low_gain=False,
        cand_buffer_mult=1.5,
        workers=workers,
    )
    val_da.extend(vp_da_val)

    write_jsonl(os.path.join(DA_ROOT, "train_da.jsonl"), train_da)
    write_jsonl(os.path.join(DA_ROOT, "val_da.jsonl"), val_da)

    # 7. Extract 25 diverse crisp Danish TTS speaker refs strictly from train_da!
    extract_tts_speaker_refs(train_da, n_refs=25)

    # 8. Official Held-Out Danish Eval Benchmarks: FLEURS da_dk + Common Voice 17 da
    eval_fleurs_da = build_fleurs_da_eval(target_clips=200, workers=workers)
    write_jsonl(os.path.join(EVAL_ROOT, "eval_fleurs_da.jsonl"), eval_fleurs_da)

    eval_cv17_da = build_cv17_da_eval(target_clips=200, workers=workers)
    write_jsonl(os.path.join(EVAL_ROOT, "eval_cv17_da.jsonl"), eval_cv17_da)

    print("\n=== DANISH PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
