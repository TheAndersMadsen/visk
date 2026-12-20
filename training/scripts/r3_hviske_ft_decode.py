#!/usr/bin/env python3
"""Decode the dev sets and the Benchmark-v2 clips with our fine-tuned Hviske-v6
(models/exports/hviske_v6_danglish_v1) through the patched Hviske-v6 loader of run_teachers.py
(run_teachers.py itself is not changed: only its repo table entry is pointed at the local export).
Writes research/dev_r3/<name>/<manifest stem>.jsonl (+ DONE)."""
import argparse, json, os, sys
from pathlib import Path

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
ROOT = Path.home() / "danglish-asr"
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
import run_teachers as RT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifests", nargs="+", required=True)
ap.add_argument("--model-dir", default=str(ROOT / "models/exports/hviske_v6_danglish_v1"))
ap.add_argument("--name", default="hviske_v6_ft")
ap.add_argument("--work", default=str(ROOT / "research/dev_r3_misc/hviske_ft"))
ap.add_argument("--out-root", default=str(ROOT / "research/dev_r3"))
ap.add_argument("--batch-size", type=int, default=16)
args = ap.parse_args()
assert torch.cuda.is_available(), "GPU is not visible to torch"
model_dir = Path(args.model_dir).resolve()
assert (model_dir / "model.safetensors").stat().st_size > 1_000_000, model_dir

work = Path(args.work)
work.mkdir(parents=True, exist_ok=True)
rows, stems = [], []
for m in args.manifests:
    stem = Path(m).stem
    stems.append(stem)
    for l in open(m, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            rows.append({"clip_id": f"{stem}::{r['clip_id']}", "audio_path": r["audio_path"],
                         "duration_s": r.get("duration_s")})
RT.TEACHER_REPOS["hviske_v6"] = str(model_dir)
out = work / f"teacher_{args.name}.jsonl"
print(f"[hviske-ft] {len(rows)} clips from {len(stems)} manifests, model {model_dir}", flush=True)
RT.run_hviske_v6_teacher(rows, out, batch_size=args.batch_size, device="cuda", dtype=torch.bfloat16)

per = {s: [] for s in stems}
n_err = 0
for l in open(out, encoding="utf-8"):
    r = json.loads(l)
    stem, _, cid = r["clip_id"].partition("::")
    if stem in per:
        n_err += bool(r.get("error"))
        per[stem].append({"clip_id": cid, "text": r.get("text") or ""})
d = Path(args.out_root) / args.name
d.mkdir(parents=True, exist_ok=True)
for stem, rs in per.items():
    with open(d / f"{stem}.jsonl", "w", encoding="utf-8") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
(d / "DONE").touch()
print(f"[hviske-ft] {args.name}: " + ", ".join(f"{s}={len(v)}" for s, v in per.items()) + f"  errors={n_err}", flush=True)
