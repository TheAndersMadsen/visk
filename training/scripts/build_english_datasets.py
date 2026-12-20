#!/usr/bin/env python3
"""
Build Pure & Accented English training, validation, and held-out eval benchmarks on md-dgx.
Prioritizes naturally cased & punctuated English (VoxPopuli, Earnings22, Common Voice 17, FLEURS)
and avoids training on ALL-CAPS unpunctuated corpora (AMI, EDACC) per Whisper dictation casing rules.
All audio normalized to 16 kHz mono 16-bit PCM WAV with strict quality gates and zero-leakage splits.
"""
import csv
import json
import os
import random
import re
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.expanduser("~/danglish-asr/scripts"))
from audio_utils import (
    clean_text,
    ends_with_punctuation,
    make_manifest_record,
    normalize_and_verify_audio,
    read_parquet_audio_rows,
)

TOKEN = os.environ.get("HF_TOKEN")
DATA_ROOT = os.path.expanduser("~/danglish-asr/data")
CACHE_DIR = os.path.join(DATA_ROOT, "_hf_cache")
EN_ROOT = os.path.join(DATA_ROOT, "hf_english")
EVAL_ROOT = os.path.join(DATA_ROOT, "eval")

EDACC_BAD_RE = re.compile(
    r"(IGNORE_TIME_SEGMENT|<[^>]+>|PARTICIPANT\s+NUMBER|DASH\s+P\s+(ONE|TWO)|"
    r"^\s*C\s+[A-Z]+\s+DASH\s+P\b|\bUNINTELLIGIBLE\b|\bINAUDIBLE\b)",
    re.IGNORECASE,
)

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(EN_ROOT, exist_ok=True)
os.makedirs(EVAL_ROOT, exist_ok=True)

api = HfApi(token=TOKEN)


def dl(repo: str, filename: str) -> str:
    return hf_hub_download(
        repo_id=repo,
        filename=filename,
        repo_type="dataset",
        token=TOKEN,
        cache_dir=CACHE_DIR,
    )


def _process_one(job: tuple) -> dict | None:
    clip_id, split, source, language, text, speaker_id, audio_bytes, out_wav, min_dur, max_dur = job
    meta = normalize_and_verify_audio(
        audio_bytes=audio_bytes,
        out_wav_path=out_wav,
        min_dur=min_dur,
        max_dur=max_dur,
        min_rms=0.008,
        max_clip_ratio=0.05,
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


def run_jobs_parallel(jobs: list[tuple], max_workers: int = 8) -> list[dict]:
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


def build_voxpopuli_en_accented(workers: int = 8):
    """
    Strictly speaker_id-disjoint partition of facebook/voxpopuli en_accented (test split, 8387 rows, 364 speakers):
      - 15% speakers -> eval_voxpopuli_en_accented (150 clean clips)
      - 10% speakers -> val_en (~300 clean clips)
      - 75% speakers -> train_en (~9.0h, ~3600-4200 clean clips)
    """
    print("\n=== 1. facebook/voxpopuli en_accented (strict speaker_id split) ===")
    shard_names = [
        "en_accented/test-00000-of-00002.parquet",
        "en_accented/test-00001-of-00002.parquet",
    ]
    meta_rows = []
    paths = []
    for sidx, sname in enumerate(shard_names):
        p = dl("facebook/voxpopuli", sname)
        paths.append(p)
        df = pq.read_table(
            p, columns=["audio_id", "raw_text", "speaker_id", "accent", "is_gold_transcript"]
        ).to_pandas()
        for ridx, r in df.iterrows():
            spk = str(r["speaker_id"]).strip()
            txt = clean_text(r["raw_text"])
            if not spk or spk.lower() == "none" or len(txt.split()) < 4:
                continue
            meta_rows.append((sidx, ridx, str(r["audio_id"]), txt, spk, str(r["accent"])))

    spk_accents = defaultdict(lambda: defaultdict(int))
    for _sidx, _ridx, _aid, _txt, spk, acc in meta_rows:
        spk_accents[spk][acc] += 1

    accent_to_spks = defaultdict(list)
    for spk, acc_counts in spk_accents.items():
        primary_acc = max(acc_counts.items(), key=lambda kv: kv[1])[0]
        accent_to_spks[primary_acc].append(spk)

    rng = random.Random(42)
    eval_spks, val_spks, train_spks = set(), set(), set()
    for acc, spks in sorted(accent_to_spks.items()):
        spks = sorted(spks)
        rng.shuffle(spks)
        n = len(spks)
        n_eval = max(1, round(n * 0.15)) if n >= 4 else (1 if n >= 3 else 0)
        n_val = max(1, round(n * 0.10)) if n >= 5 else (1 if n >= 4 else 0)
        eval_spks.update(spks[:n_eval])
        val_spks.update(spks[n_eval:n_eval + n_val])
        train_spks.update(spks[n_eval + n_val:])

    assert eval_spks.isdisjoint(val_spks)
    assert eval_spks.isdisjoint(train_spks)
    assert val_spks.isdisjoint(train_spks)
    print(f"  Speaker split: train={len(train_spks)}, val={len(val_spks)}, eval={len(eval_spks)} (total={len(train_spks)+len(val_spks)+len(eval_spks)})")

    split_buckets = {"train": [], "val": [], "eval": []}
    for row in meta_rows:
        spk = row[4]
        if spk in eval_spks:
            split_buckets["eval"].append(row)
        elif spk in val_spks:
            split_buckets["val"].append(row)
        elif spk in train_spks:
            split_buckets["train"].append(row)

    def pick_rr(items, max_n, seed):
        by_s = defaultdict(list)
        for x in items:
            by_s[x[4]].append(x)
        r = random.Random(seed)
        spks = sorted(by_s.keys())
        r.shuffle(spks)
        for s in spks:
            r.shuffle(by_s[s])
        out = []
        pos = {s: 0 for s in spks}
        while len(out) < max_n:
            progressed = False
            for s in spks:
                if pos[s] < len(by_s[s]):
                    out.append(by_s[s][pos[s]])
                    pos[s] += 1
                    progressed = True
                    if len(out) >= max_n:
                        break
            if not progressed:
                break
        return out

    eval_cands = pick_rr(split_buckets["eval"], 260, seed=101)
    val_cands = pick_rr(split_buckets["val"], 450, seed=102)
    train_cands = list(split_buckets["train"])
    rng_tr = random.Random(103)
    rng_tr.shuffle(train_cands)
    train_cands = train_cands[:4800]

    needed_by_shard = defaultdict(list)
    for split_name, cands in [("eval", eval_cands), ("val", val_cands), ("train", train_cands)]:
        for item in cands:
            needed_by_shard[item[0]].append((split_name, item))

    jobs_by_split = {"train": [], "val": [], "eval": []}
    for sidx, tagged in needed_by_shard.items():
        wanted = {x[1][1] for x in tagged}
        aud_map = read_parquet_audio_rows(paths[sidx], wanted)
        for split_name, (_sidx, ridx, aid, txt, spk, acc) in tagged:
            if ridx not in aud_map:
                continue
            safe_aid = re.sub(r"[^A-Za-z0-9_-]", "_", aid)
            clip_id = f"vp_en_acc_{sidx}_{ridx:05d}_{safe_aid[:24]}"
            if split_name == "eval":
                out_wav = os.path.join(EVAL_ROOT, "voxpopuli_en_accented", f"{clip_id}.wav")
            else:
                out_wav = os.path.join(EN_ROOT, "voxpopuli_en_accented", split_name, f"{clip_id}.wav")
            spk_id = f"vp_{spk}"
            jobs_by_split[split_name].append(
                (clip_id, split_name, f"voxpopuli_{acc}", "en", txt, spk_id, aud_map[ridx], out_wav, 2.0, 26.0)
            )

    def trim_rr_or_hours(recs, target_clips=None, target_hours=None, seed=42):
        r = random.Random(seed)
        if target_clips is not None:
            by_s = defaultdict(list)
            for x in recs:
                by_s[x["speaker_id"]].append(x)
            spks = sorted(by_s.keys())
            r.shuffle(spks)
            for s in spks:
                r.shuffle(by_s[s])
            kept = []
            pos = {s: 0 for s in spks}
            while len(kept) < target_clips:
                prog = False
                for s in spks:
                    if pos[s] < len(by_s[s]):
                        kept.append(by_s[s][pos[s]])
                        pos[s] += 1
                        prog = True
                        if len(kept) >= target_clips:
                            break
                if not prog:
                    break
        else:
            recs2 = list(recs)
            r.shuffle(recs2)
            kept = []
            sec = 0.0
            for x in recs2:
                kept.append(x)
                sec += x["duration_s"]
                if target_hours is not None and sec >= target_hours * 3600.0:
                    break
        kept_paths = {x["audio_path"] for x in kept}
        for x in recs:
            if x["audio_path"] not in kept_paths and os.path.exists(x["audio_path"]):
                try:
                    os.remove(x["audio_path"])
                except OSError:
                    pass
        kept.sort(key=lambda x: x["clip_id"])
        return kept

    eval_recs = trim_rr_or_hours(run_jobs_parallel(jobs_by_split["eval"], workers), target_clips=150, seed=201)
    val_recs = trim_rr_or_hours(run_jobs_parallel(jobs_by_split["val"], workers), target_clips=300, seed=202)
    train_recs = trim_rr_or_hours(run_jobs_parallel(jobs_by_split["train"], workers), target_hours=9.0, seed=203)

    tr_h = sum(r["duration_s"] for r in train_recs) / 3600.0
    va_h = sum(r["duration_s"] for r in val_recs) / 3600.0
    ev_h = sum(r["duration_s"] for r in eval_recs) / 3600.0
    print(f"  en_accented train: {len(train_recs)} clips ({tr_h:.2f}h), {len(set(r['speaker_id'] for r in train_recs))} spks")
    print(f"  en_accented val:   {len(val_recs)} clips ({va_h:.2f}h), {len(set(r['speaker_id'] for r in val_recs))} spks")
    print(f"  en_accented eval:  {len(eval_recs)} clips ({ev_h:.2f}h), {len(set(r['speaker_id'] for r in eval_recs))} spks")
    return train_recs, val_recs, eval_recs, (eval_spks | val_spks)


def build_voxpopuli_en_train(reserved_raw_spks: set, target_hours: float = 4.5, workers: int = 8) -> list[dict]:
    """
    Punctuated European Parliament English (facebook/voxpopuli en train).
    STRICT ZERO-LEAKAGE: excludes ALL speaker_ids present in en_accented val/eval AND excludes 'None' speakers!
    """
    print("\n=== 2. facebook/voxpopuli en TRAIN (punctuated, speaker-disjoint from en_accented val/eval) ===")
    shard_names = [
        "en/train-00000-of-00030.parquet",
        "en/train-00001-of-00030.parquet",
    ]
    all_recs = []
    per_shard_hrs = target_hours / len(shard_names)
    for sidx, sname in enumerate(shard_names):
        p = dl("facebook/voxpopuli", sname)
        df = pq.read_table(p, columns=["audio_id", "raw_text", "speaker_id", "is_gold_transcript"]).to_pandas()
        cands = []
        for ridx, r in df.iterrows():
            spk = str(r["speaker_id"]).strip()
            if not spk or spk.lower() == "none" or spk in reserved_raw_spks:
                continue
            if not bool(r["is_gold_transcript"]):
                continue
            txt = clean_text(r["raw_text"])
            if len(txt.split()) < 5:
                continue
            if not (txt[0].isupper() and ends_with_punctuation(txt)):
                continue
            cands.append((ridx, str(r["audio_id"]), txt, spk))
        rng = random.Random(300 + sidx)
        rng.shuffle(cands)
        cands = cands[:1300]
        aud_map = read_parquet_audio_rows(p, {c[0] for c in cands})
        jobs = []
        for ridx, aid, txt, spk in cands:
            if ridx not in aud_map:
                continue
            clip_id = f"vp_en_tr_{sidx:02d}_{ridx:05d}"
            out_wav = os.path.join(EN_ROOT, "voxpopuli_en", "train", f"{sidx:02d}", f"{clip_id}.wav")
            jobs.append((clip_id, "train", "voxpopuli_en", "en", txt, f"vp_{spk}", aud_map[ridx], out_wav, 2.5, 25.0))
        recs = run_jobs_parallel(jobs, workers)
        rng2 = random.Random(400 + sidx)
        rng2.shuffle(recs)
        kept = []
        sec = 0.0
        for rec in recs:
            kept.append(rec)
            sec += rec["duration_s"]
            if sec >= per_shard_hrs * 3600.0:
                break
        kept_paths = {x["audio_path"] for x in kept}
        for rec in recs:
            if rec["audio_path"] not in kept_paths and os.path.exists(rec["audio_path"]):
                os.remove(rec["audio_path"])
        all_recs.extend(kept)
        print(f"  vp_en shard {sidx}: +{len(kept)} clips ({sec/3600:.2f}h)")
    all_recs.sort(key=lambda r: r["clip_id"])
    return all_recs


def build_earnings22(train_hours: float = 5.0, val_clips: int = 200, workers: int = 8):
    """
    Spontaneous conversational business/tech English with 99.7% natural mixed casing & punctuation.
    Strict file_id-disjoint split between train (shards 0..2) and val (shard 10).
    """
    print("\n=== 3. distil-whisper/earnings22 (spontaneous cased/punctuated meetings, file_id-disjoint) ===")
    all_files = sorted([
        f for f in api.list_repo_files("distil-whisper/earnings22", repo_type="dataset")
        if f.startswith("chunked/") and f.endswith(".parquet")
    ])
    train_shards = all_files[:3]
    val_shard = all_files[10]

    def extract_e22_shard(sname, split_name, out_subdir, target_h=None, target_n=None, forbidden_fids=None, seed=500):
        p = dl("distil-whisper/earnings22", sname)
        df = pq.read_table(p, columns=["file_id", "segment_id", "transcription", "start_ts", "end_ts"]).to_pandas()
        cands = []
        for ridx, r in df.iterrows():
            fid = str(r["file_id"]).strip()
            if forbidden_fids and fid in forbidden_fids:
                continue
            dur = float(r["end_ts"]) - float(r["start_ts"])
            if not (2.5 <= dur <= 25.0):
                continue
            txt = clean_text(r["transcription"])
            if not txt or "<" in txt or ">" in txt or len(txt.split()) < 5:
                continue
            if not (txt[0].isupper() and ends_with_punctuation(txt)):
                continue
            cands.append((ridx, fid, str(r["segment_id"]), txt, dur))
        rng = random.Random(seed)
        rng.shuffle(cands)
        selected = []
        est = 0.0
        for c in cands:
            selected.append(c)
            est += c[4]
            if target_n is not None and len(selected) >= int(target_n * 1.3) + 20:
                break
            if target_h is not None and est >= target_h * 3600.0 * 1.25:
                break
        aud_map = read_parquet_audio_rows(p, {c[0] for c in selected})
        jobs = []
        for ridx, fid, seg_id, txt, _dur in selected:
            if ridx not in aud_map:
                continue
            clip_id = f"e22_{fid}_{seg_id}_{ridx:05d}"
            out_wav = os.path.join(EN_ROOT, "earnings22", out_subdir, f"{clip_id}.wav")
            jobs.append((clip_id, split_name, "earnings22", "en", txt, f"e22_file_{fid}", aud_map[ridx], out_wav, 2.5, 25.0))
        recs = run_jobs_parallel(jobs, workers)
        rng2 = random.Random(seed + 77)
        rng2.shuffle(recs)
        kept = []
        sec = 0.0
        for rec in recs:
            kept.append(rec)
            sec += rec["duration_s"]
            if target_n is not None and len(kept) >= target_n:
                break
            if target_h is not None and sec >= target_h * 3600.0:
                break
        kept_paths = {x["audio_path"] for x in kept}
        for rec in recs:
            if rec["audio_path"] not in kept_paths and os.path.exists(rec["audio_path"]):
                os.remove(rec["audio_path"])
        kept.sort(key=lambda r: r["clip_id"])
        used_fids = {r["speaker_id"].replace("e22_file_", "") for r in kept}
        return kept, used_fids

    train_recs = []
    train_fids = set()
    per_h = train_hours / len(train_shards)
    for i, sname in enumerate(train_shards):
        recs, fids = extract_e22_shard(sname, "train", f"train_{i:02d}", target_h=per_h, seed=510 + i)
        train_recs.extend(recs)
        train_fids.update(fids)
        sh_h = sum(r["duration_s"] for r in recs) / 3600.0
        print(f"  earnings22 train shard {i}: +{len(recs)} clips ({sh_h:.2f}h), fids={sorted(fids)}")

    val_recs, val_fids = extract_e22_shard(
        val_shard, "val", "val", target_n=val_clips, forbidden_fids=train_fids, seed=599
    )
    assert train_fids.isdisjoint(val_fids), f"Leakage in earnings22 file_ids! {train_fids & val_fids}"
    va_h = sum(r["duration_s"] for r in val_recs) / 3600.0
    print(f"  earnings22 val: +{len(val_recs)} clips ({va_h:.2f}h), fids={sorted(val_fids)}")
    return train_recs, val_recs


def build_cv17_en(train_hours: float = 4.0, val_clips: int = 200, workers: int = 8):
    """
    Common Voice 17.0 English (99.5% punctuated, diverse global + European accents).
    Strict client_id-disjoint between train and val!
    """
    print("\n=== 4. fixie-ai/common_voice_17_0 en (cased/punctuated, client_id-disjoint) ===")
    p_tr = dl("fixie-ai/common_voice_17_0", "en/train-00000-of-00090.parquet")
    df_tr = pq.read_table(p_tr, columns=["client_id", "sentence", "down_votes", "accent", "segment"]).to_pandas()

    by_client = defaultdict(list)
    for ridx, r in df_tr.iterrows():
        if r["segment"] == "Benchmark" or r["down_votes"] > 0:
            continue
        txt = clean_text(r["sentence"])
        if len(txt.split()) < 4 or not (txt[0].isupper() and ends_with_punctuation(txt)):
            continue
        by_client[str(r["client_id"])].append((ridx, str(r["client_id"]), txt, str(r["accent"] or "")))

    rng = random.Random(601)
    clients = sorted(by_client.keys())
    rng.shuffle(clients)
    for c in clients:
        rng.shuffle(by_client[c])
    sel_tr = []
    for k in range(5):
        for c in clients:
            if k < len(by_client[c]):
                sel_tr.append(by_client[c][k])
                if len(sel_tr) >= 3600:
                    break
        if len(sel_tr) >= 3600:
            break

    aud_tr = read_parquet_audio_rows(p_tr, {x[0] for x in sel_tr})
    jobs_tr = []
    for ridx, cid, txt, _acc in sel_tr:
        if ridx not in aud_tr:
            continue
        clip_id = f"cv17_en_tr0_{ridx:05d}"
        out_wav = os.path.join(EN_ROOT, "cv17_en", "train", f"{clip_id}.wav")
        jobs_tr.append((clip_id, "train", "cv17_en", "en", txt, f"cv17_en_{cid[:16]}", aud_tr[ridx], out_wav, 2.0, 26.0))

    recs_tr = run_jobs_parallel(jobs_tr, workers)
    rng2 = random.Random(602)
    rng2.shuffle(recs_tr)
    kept_tr = []
    sec = 0.0
    for rec in recs_tr:
        kept_tr.append(rec)
        sec += rec["duration_s"]
        if sec >= train_hours * 3600.0:
            break
    kept_paths = {x["audio_path"] for x in kept_tr}
    for rec in recs_tr:
        if rec["audio_path"] not in kept_paths and os.path.exists(rec["audio_path"]):
            os.remove(rec["audio_path"])
    kept_tr.sort(key=lambda r: r["clip_id"])
    train_spks = {r["speaker_id"] for r in kept_tr}
    print(f"  cv17_en train: {len(kept_tr)} clips ({sec/3600:.2f}h), {len(train_spks)} unique speakers")

    p_val = dl("fixie-ai/common_voice_17_0", "en/validation-00000-of-00019.parquet")
    df_val = pq.read_table(p_val, columns=["client_id", "sentence", "down_votes", "segment"]).to_pandas()
    by_vc = defaultdict(list)
    for ridx, r in df_val.iterrows():
        if r["segment"] == "Benchmark" or r["down_votes"] > 0:
            continue
        spk_id = f"cv17_en_{str(r['client_id'])[:16]}"
        if spk_id in train_spks:
            continue
        txt = clean_text(r["sentence"])
        if len(txt.split()) < 4 or not (txt[0].isupper() and ends_with_punctuation(txt)):
            continue
        by_vc[spk_id].append((ridx, spk_id, txt))

    v_spks = sorted(by_vc.keys())
    rng.shuffle(v_spks)
    sel_val = []
    for k in range(3):
        for s in v_spks:
            if k < len(by_vc[s]):
                sel_val.append(by_vc[s][k])
                if len(sel_val) >= int(val_clips * 1.4) + 20:
                    break
        if len(sel_val) >= int(val_clips * 1.4) + 20:
            break

    aud_val = read_parquet_audio_rows(p_val, {x[0] for x in sel_val})
    jobs_val = []
    for ridx, spk_id, txt in sel_val:
        if ridx not in aud_val:
            continue
        clip_id = f"cv17_en_val0_{ridx:05d}"
        out_wav = os.path.join(EN_ROOT, "cv17_en", "val", f"{clip_id}.wav")
        jobs_val.append((clip_id, "val", "cv17_en", "en", txt, spk_id, aud_val[ridx], out_wav, 2.0, 26.0))

    recs_val = run_jobs_parallel(jobs_val, workers)
    rng2.shuffle(recs_val)
    kept_val = recs_val[:val_clips]
    kv_paths = {x["audio_path"] for x in kept_val}
    for rec in recs_val[val_clips:]:
        if rec["audio_path"] not in kv_paths and os.path.exists(rec["audio_path"]):
            os.remove(rec["audio_path"])
    kept_val.sort(key=lambda r: r["clip_id"])
    va_h = sum(r["duration_s"] for r in kept_val) / 3600.0
    print(f"  cv17_en val: {len(kept_val)} clips ({va_h:.2f}h), {len(set(r['speaker_id'] for r in kept_val))} unique speakers")
    return kept_tr, kept_val


def build_edacc_eval(target_clips: int = 150, workers: int = 8) -> list[dict]:
    """
    Held-out spontaneous L2/international English eval benchmark from edinburghcstr/edacc TEST split ONLY.
    (Note: EDACC transcripts are ALL-CAPS unpunctuated; excluded from training, retained for eval!)
    """
    print("\n=== 5. edinburghcstr/edacc TEST eval (150 clean speaker-diverse clips) ===")
    test_files = sorted([
        f for f in api.list_repo_files("edinburghcstr/edacc", repo_type="dataset")
        if f.startswith("data/test-") and f.endswith(".parquet")
    ])[:5]

    by_spk = defaultdict(list)
    for fidx, fname in enumerate(test_files):
        p = dl("edinburghcstr/edacc", fname)
        df = pq.read_table(p, columns=["speaker", "text", "accent", "l1"]).to_pandas()
        good = []
        for ridx, r in df.iterrows():
            txt = clean_text(r["text"])
            if not txt or len(txt.split()) < 5 or EDACC_BAD_RE.search(txt):
                continue
            good.append((ridx, str(r["speaker"]), txt, str(r["l1"] or r["accent"] or "")))
        if not good:
            continue
        per_s = defaultdict(list)
        for item in good:
            per_s[item[1]].append(item)
        rng = random.Random(700 + fidx)
        keep_good = []
        for spk, items in sorted(per_s.items()):
            rng.shuffle(items)
            keep_good.extend(items[:15])
        aud_map = read_parquet_audio_rows(p, {x[0] for x in keep_good})
        for ridx, spk, txt, l1 in keep_good:
            if ridx in aud_map:
                by_spk[spk].append((fidx, ridx, spk, txt, aud_map[ridx]))

    rng = random.Random(777)
    spks = sorted(by_spk.keys())
    rng.shuffle(spks)
    for s in spks:
        rng.shuffle(by_spk[s])

    selected = []
    pos = {s: 0 for s in spks}
    while len(selected) < int(target_clips * 1.5) + 30:
        prog = False
        for s in spks:
            if pos[s] < len(by_spk[s]):
                selected.append(by_spk[s][pos[s]])
                pos[s] += 1
                prog = True
                if len(selected) >= int(target_clips * 1.5) + 30:
                    break
        if not prog:
            break

    out_dir = os.path.join(EVAL_ROOT, "edacc_en")
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for fidx, ridx, spk, txt, b in selected:
        safe_spk = re.sub(r"[^A-Za-z0-9_-]", "_", spk)
        clip_id = f"edacc_test_{fidx:02d}_{ridx:05d}_{safe_spk}"
        out_wav = os.path.join(out_dir, f"{clip_id}.wav")
        jobs.append((clip_id, "eval", "edacc_en", "en", txt, f"edacc_{spk}", b, out_wav, 2.0, 26.0))

    recs = run_jobs_parallel(jobs, workers)
    v_by_s = defaultdict(list)
    for r in recs:
        v_by_s[r["speaker_id"]].append(r)
    vspks = sorted(v_by_s.keys())
    rng.shuffle(vspks)
    kept = []
    pos2 = {s: 0 for s in vspks}
    while len(kept) < target_clips:
        prog = False
        for s in vspks:
            if pos2[s] < len(v_by_s[s]):
                kept.append(v_by_s[s][pos2[s]])
                pos2[s] += 1
                prog = True
                if len(kept) >= target_clips:
                    break
        if not prog:
            break
    kept_paths = {x["audio_path"] for x in kept}
    for r in recs:
        if r["audio_path"] not in kept_paths and os.path.exists(r["audio_path"]):
            os.remove(r["audio_path"])
    kept.sort(key=lambda r: r["clip_id"])
    hrs = sum(r["duration_s"] for r in kept) / 3600.0
    print(f"  EDACC test eval: {len(kept)} clips, {len(set(r['speaker_id'] for r in kept))} speakers, {hrs:.2f}h")
    return kept


def build_fleurs_en_eval(target_clips: int = 150, workers: int = 8) -> list[dict]:
    print("\n=== 6. google/fleurs en_us test eval (150 clean clips) ===")
    tsv_path = dl("google/fleurs", "data/en_us/test.tsv")
    tar_path = dl("google/fleurs", "data/en_us/audio/test.tar.gz")

    rows = list(csv.reader(open(tsv_path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    by_sent = defaultdict(list)
    for r in rows:
        if len(r) < 7:
            continue
        sent_id, fname, raw_text, _norm, _chars, _nsamp, gender = r[:7]
        raw_text = clean_text(raw_text)
        if not raw_text:
            continue
        by_sent[sent_id].append((fname, raw_text, gender))

    meta_by_fname = {}
    for sid, opts in by_sent.items():
        for fname, raw_text, gender in opts:
            meta_by_fname[fname] = (sid, raw_text, gender)

    out_dir = os.path.join(EVAL_ROOT, "fleurs_en")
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
            clip_id = f"fleurs_en_{sid}_{os.path.splitext(base)[0]}"
            out_wav = os.path.join(out_dir, f"{clip_id}.wav")
            spk_id = f"fleurs_en_{gender.lower()}_{os.path.splitext(base)[0][-6:]}"
            sent_by_clip[clip_id] = sid
            gender_by_clip[clip_id] = gender
            jobs.append((clip_id, "eval", "fleurs_en", "en", raw_text, spk_id, fobj.read(), out_wav, 2.0, 26.0))

    recs = run_jobs_parallel(jobs, workers)
    by_s = defaultdict(list)
    for r in recs:
        by_s[sent_by_clip[r["clip_id"]]].append(r)
    rng2 = random.Random(42)
    sids = sorted(by_s.keys())
    rng2.shuffle(sids)
    kept = []
    used = set()
    for i, sid in enumerate(sids):
        if len(kept) >= target_clips:
            break
        opts = by_s[sid]
        pref_g = "FEMALE" if i % 2 == 0 else "MALE"
        pref = [o for o in opts if gender_by_clip[o["clip_id"]] == pref_g]
        pick = rng2.choice(pref) if pref else rng2.choice(opts)
        kept.append(pick)
        used.add(pick["clip_id"])
    if len(kept) < target_clips:
        rem = [r for r in recs if r["clip_id"] not in used]
        rng2.shuffle(rem)
        kept.extend(rem[:target_clips - len(kept)])
    kept_paths = {x["audio_path"] for x in kept}
    for r in recs:
        if r["audio_path"] not in kept_paths and os.path.exists(r["audio_path"]):
            os.remove(r["audio_path"])
    kept.sort(key=lambda r: r["clip_id"])
    hrs = sum(r["duration_s"] for r in kept) / 3600.0
    print(f"  FLEURS en_us eval: {len(kept)} clips, {hrs:.2f}h")
    return kept


def main():
    workers = 8
    train_en = []
    val_en = []

    vp_acc_tr, vp_acc_val, vp_acc_eval, reserved_vp_spks = build_voxpopuli_en_accented(workers=workers)
    train_en.extend(vp_acc_tr)
    val_en.extend(vp_acc_val)
    write_jsonl(os.path.join(EVAL_ROOT, "eval_voxpopuli_en_accented.jsonl"), vp_acc_eval)

    vp_en_tr = build_voxpopuli_en_train(reserved_vp_spks, target_hours=4.5, workers=workers)
    train_en.extend(vp_en_tr)

    e22_tr, e22_val = build_earnings22(train_hours=5.0, val_clips=200, workers=workers)
    train_en.extend(e22_tr)
    val_en.extend(e22_val)

    cv_tr, cv_val = build_cv17_en(train_hours=4.0, val_clips=200, workers=workers)
    train_en.extend(cv_tr)
    val_en.extend(cv_val)

    write_jsonl(os.path.join(EN_ROOT, "train_en.jsonl"), train_en)
    write_jsonl(os.path.join(EN_ROOT, "val_en.jsonl"), val_en)

    eval_edacc = build_edacc_eval(target_clips=150, workers=workers)
    write_jsonl(os.path.join(EVAL_ROOT, "eval_edacc_en.jsonl"), eval_edacc)

    eval_fleurs_en = build_fleurs_en_eval(target_clips=150, workers=workers)
    write_jsonl(os.path.join(EVAL_ROOT, "eval_fleurs_en.jsonl"), eval_fleurs_en)

    print("\n=== ENGLISH PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
