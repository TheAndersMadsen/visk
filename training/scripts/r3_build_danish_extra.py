#!/usr/bin/env python3
"""
Extra human-transcribed Danish for Round 3: shards of syvai/danish-asr-unified that have no
entry in the "verified" side dataset (CoRal read-aloud, FTSpeech).

Rows keep the corpus reference as-is (fillers removed, no punctuation); tier "unverified".
They only enter training after the style-transfer step has decoded the audio with our own
model and found the reference to match what is said (alignment threshold), which doubles as
the reference/audio check that the verified side dataset provides for the other shards.
"""
from __future__ import annotations

import argparse, glob, json, os, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path.home() / "danglish-asr"
sys.path.insert(0, str(ROOT / "scripts"))
import r3_build_danish as B  # noqa: E402

KEEP = ("coral_read_aloud", "ftspeech")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True, help="comma-separated shard ids")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "data/r3/danish_supervised_extra.jsonl"))
    args = ap.parse_args()
    t0 = time.time()
    ids = [int(x) for x in args.shards.split(",")]
    assert all(i < B.FORBIDDEN_FROM for i in ids)
    uni = {os.path.basename(p): p for p in glob.glob(str(B.CACHE / "datasets--syvai--danish-asr-unified/snapshots/*/data/*.parquet"))}
    test_refs = B.test_reference_set()
    stats = Counter()
    jobs = []
    for sh in ids:
        fname = f"train-{sh:05d}.parquet"
        if fname not in uni:
            stats["shard_not_on_disk"] += 1
            continue
        df = pq.read_table(uni[fname], columns=["text", "source"]).to_pandas()
        by_src = defaultdict(list)
        for i, (text, source) in enumerate(zip(df["text"], df["source"])):
            stats["rows_seen"] += 1
            if source not in KEEP:
                stats[f"skip_source_{source}"] += 1
                continue
            ref = B.WS_RE.sub(" ", text or "").strip()
            nref = B.normalise(ref)
            if len(nref.split()) < 2:
                stats["skip_too_few_words"] += 1
                continue
            if nref in test_refs:
                stats["skip_equals_leaderboard_test_reference"] += 1
                continue
            clean = B.strip_fillers(B.drop_inner_punct(ref))
            if not clean:
                stats["skip_empty_after_filler_removal"] += 1
                continue
            by_src[source].append({"src_row": i, "ref": ref, "label": clean, "tier": "unverified"})
            stats[f"keep_{source}"] += 1
        for source, rows in by_src.items():
            jobs.append((uni[fname], rows, source, sh, False, 6.0))
    print(f"extracting {sum(len(j[1]) for j in jobs)} rows from {len(jobs)} (source, shard) groups", flush=True)
    out_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(B.extract_shard, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            source, shard, rows = fut.result()
            out_rows.extend(rows)
            print(f"  [{i}/{len(jobs)}] {source} shard {shard}: {len(rows)} clips "
                  f"({sum(r['duration_s'] for r in rows)/3600:.2f}h)  elapsed {time.time()-t0:.0f}s", flush=True)
    out_rows.sort(key=lambda r: r["clip_id"])
    assert len({r["clip_id"] for r in out_rows}) == len(out_rows)
    out = Path(args.out)
    tmp = out.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    hours = defaultdict(float)
    for r in out_rows:
        hours[r["source"]] += r["duration_s"] / 3600
    summary = {"rows": len(out_rows), "hours_total": round(sum(hours.values()), 2),
               "hours": {k: round(v, 2) for k, v in sorted(hours.items())}, "selection": dict(stats),
               "elapsed_s": round(time.time() - t0, 1), "manifest": str(out)}
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
