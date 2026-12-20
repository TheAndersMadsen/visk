#!/usr/bin/env python3
"""
Round-3 supervised Danish set from the open syvai corpora already on disk
(syvai/danish-asr-unified audio + syvai/danish-asr-verified text and teacher checks).

Human-transcribed Danish (CoRal-v3 conversation / read-aloud, FTSpeech, NST). The corpus
references are unpunctuated and keep hesitation fillers, so every label is rebuilt in our
output style: fillers removed, punctuation and sentence casing restored with syvai/danish-pnc
(word identity verified per sentence; falls back to the unpunctuated text).

  tier "verified": an independent corpus teacher reproduced the human reference word for word.
  tier "human":    teacher and reference differ, but the reference is plausible for the audio
                   (teacher WER <= --max-wer). These are the harder utterances.

Guards: only training shards (conversation 623-649; 650-653 stay held out for our own dev/eval
sets), never the shards that hold Common Voice / FLEURS (>= 689), and no utterance whose text
equals a public leaderboard test reference.

CPU only. Resumable (existing WAVs are reused). Run with the leaderboard overlay venv.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pyarrow.parquet as pq

ROOT = Path.home() / "danglish-asr"
sys.path.insert(0, str(ROOT / "scripts"))
from audio_utils import normalize_and_verify_audio, read_parquet_audio_rows  # noqa: E402
from danish_asr_leaderboard.normalizer import normalise  # noqa: E402

CACHE = ROOT / "data/_hf_cache"
OUT_AUDIO = ROOT / "data/r3/danish"
SOURCES = ("coral_conversation", "coral_read_aloud", "ftspeech", "nst_da")
CONV_TRAIN_SHARDS = range(623, 650)
FORBIDDEN_FROM = 689
FILLER_RE = re.compile(r"\b(?:eh+m*|øh+m*|h+m+|m+h+)\b[,.]?", re.I)
WS_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"(?<!\d)[.,?!;:](?!\d)")
# Sentence punctuation inside a reference is removed before restoration; the capital that
# followed it would otherwise survive mid-sentence ("ting, Der er"). Lower-case it when it is
# an ordinary function word (proper nouns keep their capital).
_COMMON = ("det der den de jeg du han hun vi i man og men så ja nej jo nå altså at en et er var har havde kan "
           "skal vil må hvis når da fordi for som om på med til fra af ikke også bare lige her nu hvad hvor "
           "hvordan hvorfor hvem eller okay tak min mit din dit sådan måske").split()
SENT_CAP_RE = re.compile(r"[.?!]\s+(" + "|".join(w.capitalize() for w in _COMMON) + r")\b")


def drop_inner_punct(text: str) -> str:
    text = SENT_CAP_RE.sub(lambda m: " " + m.group(1).lower(), text)
    return PUNCT_RE.sub(" ", text)


def strip_fillers(text: str) -> str:
    t = WS_RE.sub(" ", FILLER_RE.sub(" ", text or "")).strip()
    return t[:1].upper() + t[1:] if t else t


def test_reference_set() -> set[str]:
    p = ROOT / "research/lb_published_outputs/outputs/danish-foundation-models__edda-v0__2-duo.parquet"
    refs = pq.read_table(p, columns=["reference"]).to_pandas()["reference"]
    out = set()
    for r in refs:
        n = normalise(r or "")
        if len(n.split()) >= 5:
            out.add(n)
    return out


def extract_shard(job):
    uni_path, rows, source, shard, low_gain, min_snr = job
    audio = read_parquet_audio_rows(uni_path, {r["src_row"] for r in rows})
    out = []
    for r in rows:
        b = audio.get(r["src_row"])
        if b is None:
            continue
        clip_id = f"{source}_{shard:05d}_{r['src_row']:05d}"
        wav = OUT_AUDIO / source / f"{shard:05d}" / f"{clip_id}.wav"
        meta = normalize_and_verify_audio(
            audio_bytes=b, out_wav_path=str(wav), min_dur=0.8, max_dur=28.0,
            min_rms=0.004, max_clip_ratio=0.05, normalize_low_gain=low_gain, min_snr_db_for_gain=min_snr)
        if meta is None:
            continue
        out.append({"clip_id": clip_id, "audio_path": meta["audio_path"], "duration_s": meta["duration_s"],
                    "text": r["label"], "source": source, "label_tier": r["tier"], "shard": shard,
                    "src_row": r["src_row"], "raw_ref": r["ref"], "language": "da"})
    return source, shard, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-wer", type=float, default=0.6, help="human tier: max teacher-vs-reference WER")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "data/r3/danish_supervised.jsonl"))
    ap.add_argument("--limit-shards", type=int, default=0)
    ap.add_argument("--min-snr-db", type=float, default=6.0,
                    help="frame-energy spread below which low-gain conversation clips are skipped. The estimate "
                         "(P90/P15 of frame RMS) is low for short clips without pauses, so 12 dB dropped a third "
                         "of the clean conversation clips; 6 dB only removes the really noisy ones.")
    args = ap.parse_args()

    t0 = time.time()
    uni = {os.path.basename(p): p for p in glob.glob(str(CACHE / "datasets--syvai--danish-asr-unified/snapshots/*/data/*.parquet"))}
    ver = sorted(glob.glob(str(CACHE / "datasets--syvai--danish-asr-verified/snapshots/*/data/*.parquet")))
    test_refs = test_reference_set()
    print(f"unified shards on disk: {len(uni)} | verified shards: {len(ver)} | test refs guarded: {len(test_refs)}", flush=True)

    by_shard: dict[tuple[str, int], list[dict]] = defaultdict(list)
    stats = Counter()
    need_punct: list[dict] = []
    for v in ver:
        df = pq.read_table(v, columns=["src_file", "src_row", "text", "teacher_text", "verified",
                                      "wer_teacher_vs_ref", "source", "duration_s"]).to_pandas()
        df = df[df["source"].isin(SOURCES) & (df["duration_s"] >= 0.8) & (df["duration_s"] <= 28.0)]
        for rec in df.itertuples(index=False):
            fname = os.path.basename(rec.src_file)
            shard = int(fname.split("-")[1].split(".")[0])
            stats["rows_seen"] += 1
            if fname not in uni:
                stats["skip_audio_not_on_disk"] += 1
                continue
            if shard >= FORBIDDEN_FROM:
                stats["skip_forbidden_shard"] += 1
                continue
            if rec.source == "coral_conversation" and shard not in CONV_TRAIN_SHARDS:
                stats["skip_heldout_conversation"] += 1
                continue
            ref = WS_RE.sub(" ", rec.text or "").strip()
            teacher = WS_RE.sub(" ", rec.teacher_text or "").strip()
            nref = normalise(ref)
            if not nref:
                stats["skip_empty_after_filler_removal"] += 1
                continue
            if nref in test_refs:
                stats["skip_equals_leaderboard_test_reference"] += 1
                continue
            if teacher and (bool(rec.verified) or normalise(teacher) == nref):
                tier = "verified"
            elif rec.wer_teacher_vs_ref is not None and float(rec.wer_teacher_vs_ref) <= args.max_wer:
                tier = "human"
            else:
                stats["skip_reference_audio_mismatch"] += 1
                continue
            clean = strip_fillers(drop_inner_punct(ref))
            if not clean:
                stats["skip_empty_after_filler_removal"] += 1
                continue
            row = {"src_row": int(rec.src_row), "ref": ref, "label": clean, "tier": tier, "text": clean}
            need_punct.append(row)
            stats[f"keep_{rec.source}_{row['tier']}"] += 1
            by_shard[(rec.source, shard)].append(row)

    # Punctuation + sentence casing for the human tier (word identity verified per sentence).
    if need_punct:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer
        import restore_punctuation as RP
        tok = AutoTokenizer.from_pretrained("syvai/danish-pnc")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 6
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(hf_hub_download("syvai/danish-pnc", "pnc.onnx"), so,
                                    providers=["CPUExecutionProvider"])
        restored = RP.restore_danish_batch(sess, tok, need_punct, batch_size=64)
        ok_n = 0
        for r, cand in zip(need_punct, restored):
            ok, _ = RP.verify_word_identity(r["text"], cand or "")
            if ok:
                r["label"] = cand
                ok_n += 1
        stats["punct_restored"] = ok_n
        stats["punct_fallback"] = len(need_punct) - ok_n
        for r in need_punct:
            r.pop("text", None)
        print(f"punctuation restored for {ok_n}/{len(need_punct)} rows in {time.time()-t0:.0f}s", flush=True)

    jobs = []
    for (source, shard), rows in sorted(by_shard.items()):
        fname = f"train-{shard:05d}.parquet"
        jobs.append((uni[fname], rows, source, shard, source == "coral_conversation", args.min_snr_db))
    if args.limit_shards:
        jobs = jobs[: args.limit_shards]
    print(f"extracting {sum(len(j[1]) for j in jobs)} rows from {len(jobs)} (source, shard) groups "
          f"with {args.workers} workers", flush=True)

    out_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(extract_shard, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            source, shard, rows = fut.result()
            out_rows.extend(rows)
            print(f"  [{i}/{len(jobs)}] {source} shard {shard}: {len(rows)} clips "
                  f"({sum(r['duration_s'] for r in rows)/3600:.2f}h)  elapsed {time.time()-t0:.0f}s", flush=True)

    out_rows.sort(key=lambda r: r["clip_id"])
    assert len({r["clip_id"] for r in out_rows}) == len(out_rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    hours = defaultdict(float)
    for r in out_rows:
        hours[(r["source"], r["label_tier"])] += r["duration_s"] / 3600
    summary = {"rows": len(out_rows), "hours_total": round(sum(hours.values()), 2),
               "hours": {f"{a}/{b}": round(h, 2) for (a, b), h in sorted(hours.items())},
               "selection": dict(stats), "elapsed_s": round(time.time() - t0, 1), "manifest": str(out)}
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
