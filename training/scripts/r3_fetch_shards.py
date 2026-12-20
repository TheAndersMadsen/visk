#!/usr/bin/env python3
"""Fetch extra shards of the public syvai/danish-asr-unified corpus (CC-BY-4.0) into the project cache."""
import os, sys, time
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path.home() / "danglish-asr"
ids = [int(x) for x in sys.argv[1].split(",")]
assert all(i < 689 for i in ids), "shards >= 689 hold the public test sets"
pats = [f"data/train-{i:05d}.parquet" for i in ids]
t0 = time.time()
p = snapshot_download("syvai/danish-asr-unified", repo_type="dataset", allow_patterns=pats,
                      cache_dir=str(ROOT / "data/_hf_cache"), max_workers=6,
                      token=os.environ.get("HF_TOKEN") or None)
got = sorted(f.name for f in (Path(p) / "data").glob("*.parquet"))
want = {Path(x).name for x in pats}
size = sum((Path(p) / "data" / n).stat().st_size for n in want if (Path(p) / "data" / n).exists())
print(f"snapshot {p}\nfetched {len(want & set(got))}/{len(want)} shards, {size/1e9:.2f} GB in {time.time()-t0:.0f}s; on disk now: {len(got)}")
print("FETCH_DONE" if want <= set(got) else "FETCH_INCOMPLETE")
