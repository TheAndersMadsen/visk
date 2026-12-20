#!/usr/bin/env python3
"""Pack the human-referenced Danish clips into <= 28.5 s decode windows (consecutive rows of a
shard, i.e. consecutive utterances of a recording), so that styling the references costs one
encoder pass per ~20 s of audio instead of one per clip. Writes data/r3/danish_windows.jsonl for
ensemble_asr.py (rows carry "parts"; nothing is copied)."""
import argparse, json
from collections import defaultdict, Counter
from pathlib import Path
ROOT = Path.home() / "danglish-asr"
CAP, GAP = 28.5, 0.4
ap = argparse.ArgumentParser()
ap.add_argument("--refs", nargs="+", default=[str(ROOT / "data/r3/danish_supervised.jsonl")])
ap.add_argument("--skip", nargs="*", default=["nst_da"])
ap.add_argument("--out", default=str(ROOT / "data/r3/danish_windows.jsonl"))
args = ap.parse_args()
rows = [json.loads(l) for p in args.refs for l in open(p, encoding="utf-8") if l.strip()]
assert len({r["clip_id"] for r in rows}) == len(rows), "duplicate clip ids across manifests"
groups = defaultdict(list)
for r in rows:
    if r["source"] not in args.skip and "\\" not in r["raw_ref"]:
        groups[(r["source"], r["shard"])].append(r)
out = []
for (src, shard), rs in sorted(groups.items()):
    rs.sort(key=lambda r: r["src_row"])
    cur, tot = [], 0.0
    def flush():
        if cur:
            out.append({"clip_id": f"dawin_{src}_{shard:05d}_{cur[0]['src_row']:05d}", "source": src,
                        "duration_s": round(tot, 3), "clip_ids": [c["clip_id"] for c in cur],
                        "parts": [[c["audio_path"], GAP if n else 0.0] for n, c in enumerate(cur)]})
    for r in rs:
        d = float(r["duration_s"])
        # only neighbouring utterances share a window (a jump in row numbers is another recording)
        if cur and (tot + GAP + d > CAP or r["src_row"] - cur[-1]["src_row"] > 3):
            flush(); cur, tot = [], 0.0
        tot += d + (GAP if cur else 0.0)
        cur.append(r)
    flush()
with open(args.out, "w", encoding="utf-8") as f:
    for w in out:
        f.write(json.dumps(w, ensure_ascii=False) + "\n")
h = sum(w["duration_s"] for w in out) / 3600
print(f"windows={len(out)} hours={h:.1f} mean={h*3600/len(out):.1f}s clips={sum(len(w['clip_ids']) for w in out)} "
      f"by_source={dict(Counter(w['source'] for w in out))} max={max(w['duration_s'] for w in out):.1f}")
