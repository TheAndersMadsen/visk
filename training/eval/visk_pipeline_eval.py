#!/usr/bin/env python3
"""Score speech models through Visk's real production pipeline.

Runs `Visk bench` (the app's own warm Metal engine, including Whisper Mode
preconditioning, language auto-detect, dictionary and deterministic cleanup)
on JSONL manifests and scores the output with the same normalisation and
WER/CER/ETPR/DTPR code as `eval_codictate_mac.py`.

Example:
  visk_pipeline_eval.py \
      --model turbo=/path/ggml-turbo.bin --model lv3=/path/ggml-lv3.bin \
      --set real_whisper=whisper_eval/eval_real_whisper_en.jsonl \
      --audio-dir real_whisper=whisper_eval/real_whisper_en_raw \
      --audio-key raw_audio_path --out-dir results/
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_codictate_mac as H  # noqa: E402

VISK_BIN = "/Applications/Visk.app/Contents/MacOS/Visk"
LINE_RE = re.compile(
    r"^(?P<clip>\S+)\s+(?P<audio>[\d.]+)s\s+(?P<asr>\d+)ms\s+(?P<fmt>\d+)ms\s+"
    r"(?P<total>\d+)ms\s+(?P<llm>yes|fast)\s+(?P<lang>\S+)(?:  (?P<text>.*))?$"
)
SLICE_KEYS = ("bucket", "eval_source", "pw_method", "airpods_profile", "language", "source")


def parse_kv(values: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for v in values or []:
        k, _, val = v.partition("=")
        if not val:
            raise SystemExit(f"expected name=value, got: {v}")
        out[k] = val
    return out


def load_set(manifest: Path, audio_key: str, audio_dir: Path | None) -> list[dict]:
    """Loads a manifest, remapping audio to a local file and keeping slice tags."""
    rows = [json.loads(ln) for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    local_rows = []
    for r in rows:
        src = r.get(audio_key) or r.get("audio_path")
        p = Path(src)
        if audio_dir is not None:
            p = audio_dir / p.name
        p = p.expanduser().resolve()
        if not p.exists():
            raise SystemExit(f"missing audio for {r.get('clip_id')}: {p}")
        rr = dict(r)
        rr["audio_path"] = str(p)
        local_rows.append(rr)

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for rr in local_rows:
            tf.write(json.dumps(rr, ensure_ascii=False) + "\n")
        local_manifest = Path(tf.name)

    items = H.load_dataset([str(local_manifest)])
    assert len(items) == len(local_rows)
    stems = set()
    for item, rr in zip(items, local_rows):
        stem = Path(item["audio_path"]).stem
        if stem in stems:
            raise SystemExit(f"duplicate audio stem in {manifest}: {stem}")
        stems.add(stem)
        item["stem"] = stem
        item["tags"] = {k: rr.get(k) for k in SLICE_KEYS if k in rr}
        item["duration_s"] = float(rr.get("duration_s") or 0.0)
    return items, local_manifest


def run_bench(model_path: str, manifest: Path, whisper_mode: str, lang: str, beam: int | None) -> tuple[dict, str, float]:
    cmd = [VISK_BIN, "bench", str(manifest), "--model", model_path, "--whisper-mode", whisper_mode, "--lang", lang]
    if beam is not None:
        cmd += ["--beam", str(beam)]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    wall = time.time() - t0
    if proc.returncode != 0:
        raise SystemExit(f"Visk bench failed ({proc.returncode}): {proc.stderr[-2000:]}")
    by_clip: dict[str, dict] = {}
    for line in proc.stdout.splitlines():
        m = LINE_RE.match(line.rstrip("\n"))
        if not m or m.group("clip") in ("Clip", "SUMMARY"):
            continue
        by_clip[m.group("clip")] = {
            "audio_s": float(m.group("audio")),
            "asr_ms": int(m.group("asr")),
            "total_ms": int(m.group("total")),
            "lang": m.group("lang"),
            "text": (m.group("text") or "").replace(" ↵ ", " ").strip(),
        }
    return by_clip, proc.stdout, wall


def aggregate(rows: list[dict]) -> dict:
    ref = [r for r in rows if r["has_reference"]]
    we, rw = sum(r["word_edits"] for r in ref), sum(r["ref_words"] for r in ref)
    ce, rc = sum(r["char_edits"] for r in ref), sum(r["ref_chars"] for r in ref)
    et, em = sum(r["etpr"]["total_terms"] for r in rows), sum(r["etpr"]["matched_exact"] for r in rows)
    dt, dm = sum(r["dtpr"]["total_terms"] for r in rows), sum(r["dtpr"]["matched_exact"] for r in rows)
    asr = sorted(r["asr_ms"] for r in rows)
    return {
        "clips": len(rows),
        "wer": we / rw if rw else None,
        "cer": ce / rc if rc else None,
        "etpr_exact": em / et if et else None,
        "etpr_terms": et,
        "dtpr_exact": dm / dt if dt else None,
        "dtpr_terms": dt,
        "empty": sum(1 for r in rows if not r["hypothesis"].strip()),
        "echo": sum(1 for r in rows if r["flags"]["prompt_echo"]),
        "loop": sum(1 for r in rows if r["flags"]["repetition_loop"]),
        "runaway": sum(1 for r in rows if r["flags"]["runaway_length"]),
        "avg_asr_ms": sum(asr) / len(asr) if asr else None,
        "p50_asr_ms": asr[len(asr) // 2] if asr else None,
        "p90_asr_ms": asr[int(len(asr) * 0.9)] if asr else None,
        "audio_s": sum(r["audio_s"] for r in rows),
        "lang_counts": dict(sorted(defaultdict(int, {l: sum(1 for r in rows if r["lang"] == l) for l in {r["lang"] for r in rows}}).items())),
    }


def pct(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=path (repeatable); append @beamN to force a beam, e.g. turbo_b5=/p.bin@beam5")
    ap.add_argument("--set", action="append", required=True, help="name=manifest.jsonl (repeatable)")
    ap.add_argument("--audio-dir", action="append", default=[], help="setname=local dir holding the audio files (by basename)")
    ap.add_argument("--audio-key", default="audio_path", help="manifest key for the audio file (default audio_path)")
    ap.add_argument("--whisper-mode", default="auto")
    ap.add_argument("--lang", default="auto")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    models = parse_kv(args.model)
    sets = parse_kv(args.set)
    audio_dirs = {k: Path(v) for k, v in parse_kv(args.audio_dir).items()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {"config": {"whisper_mode": args.whisper_mode, "lang": args.lang, "audio_key": args.audio_key}, "results": {}}
    for set_name, manifest in sets.items():
        items, local_manifest = load_set(Path(manifest), args.audio_key, audio_dirs.get(set_name))
        for model_name, spec in models.items():
            model_path, _, beam_s = spec.partition("@beam")
            beam = int(beam_s) if beam_s else None
            by_clip, stdout, wall = run_bench(model_path, local_manifest, args.whisper_mode, args.lang, beam)
            (out_dir / f"{model_name}__{set_name}.bench.txt").write_text(stdout, encoding="utf-8")
            rows = []
            missing = 0
            for it in items:
                res = by_clip.get(it["stem"])
                if res is None:
                    missing += 1
                    res = {"audio_s": it["duration_s"], "asr_ms": 0, "total_ms": 0, "lang": "?", "text": ""}
                hyp = res["text"]
                m = H.compute_wer_cer(it["reference"], hyp)
                flags = H.detect_hallucination_flags(it["reference"], hyp, None)
                rows.append({
                    "id": it["id"], "bucket": it["bucket"], "tags": it["tags"],
                    "reference": it["reference"], "hypothesis": hyp, "lang": res["lang"],
                    "audio_s": res["audio_s"], "asr_ms": res["asr_ms"], "total_ms": res["total_ms"],
                    "etpr": H.compute_etpr(hyp, it["english_terms"]),
                    "dtpr": H.compute_dtpr(hyp, it["danish_terms"]),
                    "flags": flags, **m,
                })
            agg = {"overall": aggregate(rows), "missing_outputs": missing, "bench_wall_s": round(wall, 1), "slices": {}}
            for key in SLICE_KEYS:
                vals = sorted({str(r["tags"].get(key)) for r in rows if key in r["tags"]})
                if len(vals) > 1:
                    for v in vals:
                        agg["slices"][f"{key}={v}"] = aggregate([r for r in rows if str(r["tags"].get(key)) == v])
            summary["results"].setdefault(set_name, {})[model_name] = agg
            (out_dir / f"{model_name}__{set_name}.json").write_text(
                json.dumps({"aggregate": agg, "utterances": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
            o = agg["overall"]
            print(f"[{set_name}] {model_name:28s} clips={o['clips']:4d} WER={pct(o['wer'])} CER={pct(o['cer'])} "
                  f"ETPR={pct(o['etpr_exact'])} DTPR={pct(o['dtpr_exact'])} empty={o['empty']} "
                  f"E/L/R={o['echo']}/{o['loop']}/{o['runaway']} asr avg/p50/p90={o['avg_asr_ms']:.0f}/{o['p50_asr_ms']}/{o['p90_asr_ms']} ms "
                  f"missing={missing} langs={o['lang_counts']}", flush=True)
            for sk, sv in agg["slices"].items():
                print(f"      {sk:34s} n={sv['clips']:4d} WER={pct(sv['wer'])} CER={pct(sv['cer'])} ETPR={pct(sv['etpr_exact'])} empty={sv['empty']}", flush=True)
        local_manifest.unlink(missing_ok=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
