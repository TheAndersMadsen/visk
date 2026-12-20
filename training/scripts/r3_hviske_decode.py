#!/usr/bin/env python3
"""Decode the dev sets and the Benchmark-v2 clips with the two Hviske systems (via the patched
loaders in run_teachers.py) and write research/dev_r3/<system>/<manifest stem>.jsonl."""
import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path.home() / "danglish-asr"
ap = argparse.ArgumentParser()
ap.add_argument("--manifests", nargs="+", required=True)
ap.add_argument("--work", default=str(ROOT / "research/dev_r3_misc/hviske"))
ap.add_argument("--out-root", default=str(ROOT / "research/dev_r3"))
ap.add_argument("--teachers", default="hviske_v6,hviske_v5_3")
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--split-only", action="store_true")
args = ap.parse_args()

work = Path(args.work); work.mkdir(parents=True, exist_ok=True)
combined = work / "combined.jsonl"
stems = []
with open(combined, "w", encoding="utf-8") as f:
    for m in args.manifests:
        stem = Path(m).stem
        stems.append(stem)
        for l in open(m, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            f.write(json.dumps({"clip_id": f"{stem}::{r['clip_id']}", "audio_path": r["audio_path"],
                                "duration_s": r.get("duration_s")}, ensure_ascii=False) + "\n")
if not args.split_only:
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    cmd = [str(ROOT / ".venv/bin/python"), "-u", str(ROOT / "scripts/run_teachers.py"), "--manifest", str(combined),
           "--out-dir", str(work), "--teachers", args.teachers, "--batch-size", str(args.batch_size),
           "--hviske-v5-beams", "5", "--device", "cuda"]
    print("[hviske]", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        sys.exit(rc)
for t in args.teachers.split(","):
    src = work / f"teacher_{t}.jsonl"
    if not src.exists():
        print("[hviske] missing", src); continue
    per = {s: [] for s in stems}
    n_err = 0
    for l in open(src, encoding="utf-8"):
        r = json.loads(l)
        stem, _, cid = r["clip_id"].partition("::")
        if stem not in per:
            continue
        n_err += bool(r.get("error"))
        per[stem].append({"clip_id": cid, "text": r.get("text") or ""})
    d = Path(args.out_root) / t
    d.mkdir(parents=True, exist_ok=True)
    for stem, rows in per.items():
        with open(d / f"{stem}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (d / "DONE").touch()
    print(f"[hviske] {t}: " + ", ".join(f"{s}={len(v)}" for s, v in per.items()) + f"  errors={n_err}", flush=True)
