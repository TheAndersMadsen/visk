#!/usr/bin/env python3
"""
Apples-to-Apples GPU/CPU Evaluation Suite for `syvai/hviske-v6` & `hviske_v6_danglish_v1`.

Evaluates any list of Hviske-v6 checkpoints sequentially (strictly ONE model on CUDA at a time,
full CUDA release between models) across the EXACT SAME 6 unseen evaluation benchmarks and
IDENTICAL normalization / WER / CER / ETPR (exact & relaxed) / DTPR (exact & relaxed) / loop /
runaway metrics as `eval_hf_gpu.py` for true scientific **Audio-LLM vs Whisper** comparison.

Default 6 unseen benchmarks (used automatically if `--eval-sets` is omitted):
  1. `eval_real_podcast_danglish`  (real Danish+English podcasts)
  2. `eval_hard_danglish`          (hard bidirectional Danglish with `da_with_en` & `en_to_da` sub-slices)
  3. `eval_fleurs_da`              (pure Danish anchor)
  4. `eval_cv17_da`                (pure Danish Common Voice 17 anchor)
  5. `eval_fleurs_en`              (pure English anchor)
  6. `eval_voxpopuli_en_accented`  (European-accented English anchor)

Supports:
  - Merged HF checkpoints / HF repo IDs (`stock_hviske_v6=syvai/hviske-v6`,
    `hviske_v6_danglish_v1=~/danglish-asr/models/exports/hviske_v6_danglish_v1`)
  - Unmerged LoRA adapters via `name=base_ref::lora_dir` syntax
  - Modes: `cased_punc` (default, `cased=True, punctuated=True`), `auto` (`cased=None, punctuated=None`),
    `cased_nopunc`, `nocase_nopunc`
  - Optional `--compare-whisper-json <eval_hf_gpu/eval_results.json>` to append a direct
    side-by-side **Audio-LLM vs Whisper** comparison table into `eval_summary.md`.

Outputs in `--out-dir`:
  - `eval_results.json`
  - `eval_summary.md`
  - `predictions/<model_name>.jsonl`
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_hf_gpu import (  # noqa: E402
    aggregate_records,
    auto_extract_english_terms,
    bucket_is_danglish,
    compute_dtpr,
    compute_etpr,
    compute_wer_cer,
    detect_hallucination_flags,
    load_audio_16k,
    load_eval_manifest,
    parse_named_spec,
)
from train_hviske_v6_danglish import (  # noqa: E402
    auto_extract_danish_terms,
    load_hviske_v6,
    release_cuda,
)

MODE_STYLE_MAP: Dict[str, Tuple[Optional[bool], Optional[bool]]] = {
    "cased_punc": (True, True),
    "auto": (None, None),
    "cased_nopunc": (True, False),
    "nocase_nopunc": (False, False),
}

DEFAULT_SIX_BENCHMARKS: Tuple[Tuple[str, str], ...] = (
    ("eval_real_podcast_danglish", "data/eval/eval_real_podcast_danglish.jsonl"),
    ("eval_hard_danglish", "data/eval/eval_hard_danglish.jsonl"),
    ("eval_fleurs_da", "data/eval/eval_fleurs_da.jsonl"),
    ("eval_cv17_da", "data/eval/eval_cv17_da.jsonl"),
    ("eval_fleurs_en", "data/eval/eval_fleurs_en.jsonl"),
    ("eval_voxpopuli_en_accented", "data/eval/eval_voxpopuli_en_accented.jsonl"),
)


def fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.2f}%"


def parse_model_ref(model_ref: str) -> Tuple[str, Optional[str]]:
    if "::" in model_ref:
        base_ref, lora_dir = model_ref.split("::", 1)
        return base_ref.strip(), lora_dir.strip()
    return model_ref.strip(), None


def evaluate_hviske_model(
    *,
    model_name: str,
    model_ref: str,
    eval_sets: Dict[str, List[Dict[str, Any]]],
    audio_cache: Dict[str, np.ndarray],
    modes: List[str],
    batch_size: int,
    num_beams: int,
    max_new_tokens: int,
    device: str,
    dtype: torch.dtype,
    pred_out_path: Path,
) -> Dict[str, Any]:
    t_model = time.time()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    base_ref, lora_dir = parse_model_ref(model_ref)
    print(
        f"\n[eval-hviske] Loading '{model_name}' (base={base_ref}"
        + (f", lora={lora_dir}" if lora_dir else "")
        + f", device={device}, dtype={dtype})...",
        flush=True,
    )
    model, tokenizer, snap_dir, classes = load_hviske_v6(
        base_ref,
        dtype=dtype,
        device=device,
        lora_dir=lora_dir,
        merge_lora=bool(lora_dir),
    )
    model.eval()
    asr = classes["HviskeASR"](model, tokenizer, device=device, dtype=dtype)

    pred_out_path.parent.mkdir(parents=True, exist_ok=True)
    bucket_results: Dict[str, Dict[str, Any]] = {}
    total_audio_s = 0.0
    total_infer_s = 0.0

    with pred_out_path.open("w", encoding="utf-8") as pred_f:
        for bucket, items in eval_sets.items():
            bucket_results[bucket] = {}
            waves = [audio_cache[it["audio_path"]] for it in items]
            bucket_audio_s = sum(len(w) / 16_000.0 for w in waves)

            for mode in modes:
                cased, punctuated = MODE_STYLE_MAP[mode]
                t0 = time.time()
                with torch.inference_mode():
                    hyps = asr.transcribe(
                        waves,
                        batch_size=batch_size,
                        cased=cased,
                        punctuated=punctuated,
                        max_new_tokens=max_new_tokens,
                        num_beams=num_beams,
                        do_sample=False,
                    )
                if isinstance(hyps, str):
                    hyps = [hyps]
                elapsed_s = time.time() - t0
                total_audio_s += bucket_audio_s
                total_infer_s += elapsed_s

                records: List[Dict[str, Any]] = []
                by_subbucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

                for it, hyp in zip(items, hyps):
                    ref = it["text"]
                    hyp_s = (hyp or "").strip()
                    en_terms = it["english_terms"]
                    if not en_terms:
                        en_terms = auto_extract_english_terms(ref, bucket)
                    da_terms = it["danish_terms"]
                    if not da_terms and bucket_is_danglish(bucket):
                        da_terms = auto_extract_danish_terms(ref, en_terms)

                    rec = {
                        "model_name": model_name,
                        "bucket": bucket,
                        "subbucket": it.get("subbucket"),
                        "mode": mode,
                        "clip_id": it["clip_id"],
                        "expected_lang": it.get("expected_lang"),
                        "detected_lang": None,  # Hviske-v6 is language-agnostic (no lang token lock)
                        "ref": ref,
                        "hyp": hyp_s,
                        "wer_cer": compute_wer_cer(ref, hyp_s),
                        "etpr": compute_etpr(hyp_s, en_terms),
                        "dtpr": compute_dtpr(hyp_s, da_terms),
                        "flags": detect_hallucination_flags(ref, hyp_s, prompt_used=None),
                    }
                    records.append(rec)
                    if it.get("subbucket"):
                        by_subbucket[it["subbucket"]].append(rec)
                    pred_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                agg = aggregate_records(records)
                agg["elapsed_s"] = round(elapsed_s, 2)
                agg["audio_s"] = round(bucket_audio_s, 1)
                agg["rtfx"] = round(bucket_audio_s / max(elapsed_s, 1e-6), 2)
                if by_subbucket:
                    agg["subbuckets"] = {
                        sb: aggregate_records(rs) for sb, rs in sorted(by_subbucket.items())
                    }
                bucket_results[bucket][mode] = agg

                etpr_s = (
                    f"{agg['etpr_exact']*100:.1f}%/{agg['etpr_relaxed']*100:.1f}%"
                    if agg.get("etpr_exact") is not None
                    else "—"
                )
                dtpr_s = (
                    f"{agg['dtpr_exact']*100:.1f}%/{agg['dtpr_relaxed']*100:.1f}%"
                    if agg.get("dtpr_exact") is not None
                    else "—"
                )
                print(
                    f"  [{model_name}] {bucket:<28} ({mode:<10}) N={agg['n']:>3} | "
                    f"WER={fmt_pct(agg.get('wer')):>7} CER={fmt_pct(agg.get('cer')):>6} "
                    f"ETPR={etpr_s:>13} DTPR={dtpr_s:>13} Loop={fmt_pct(agg.get('loop_rate'))} "
                    f"({agg['rtfx']:.1f}x RTFx)",
                    flush=True,
                )
                for sb, sb_agg in (agg.get("subbuckets") or {}).items():
                    sb_etpr = (
                        f"{sb_agg['etpr_exact']*100:.1f}%/{sb_agg['etpr_relaxed']*100:.1f}%"
                        if sb_agg.get("etpr_exact") is not None
                        else "—"
                    )
                    sb_dtpr = (
                        f"{sb_agg['dtpr_exact']*100:.1f}%/{sb_agg['dtpr_relaxed']*100:.1f}%"
                        if sb_agg.get("dtpr_exact") is not None
                        else "—"
                    )
                    print(
                        f"    ↳ {bucket}/{sb:<22} N={sb_agg['n']:>3} | "
                        f"WER={fmt_pct(sb_agg.get('wer')):>7} CER={fmt_pct(sb_agg.get('cer')):>6} "
                        f"ETPR={sb_etpr:>13} DTPR={sb_dtpr:>13}",
                        flush=True,
                    )

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else None
    )
    elapsed_total = round(time.time() - t_model, 2)
    release_cuda(asr, model, tokenizer)

    return {
        "model_name": model_name,
        "model_ref": model_ref,
        "resolved_snapshot": str(snap_dir),
        "lora_dir": lora_dir,
        "arch": "WhisperQwenForASR",
        "elapsed_s": elapsed_total,
        "total_audio_s": round(total_audio_s, 1),
        "overall_rtfx": round(total_audio_s / max(total_infer_s, 1e-6), 2),
        "peak_vram_gb": peak_vram_gb,
        "buckets": bucket_results,
    }


def render_markdown_report(
    results: Dict[str, Any],
    whisper_compare: Optional[Dict[str, Any]] = None,
) -> str:
    lines: List[str] = [
        "# Hviske-v6 (Audio-LLM) Evaluation Report",
        "",
        f"- Generated UTC: `{results['created_utc']}`",
        f"- Device: `{results['device']}` | Dtype: `{results['dtype']}` | Beams: `{results['num_beams']}` | Modes: `{', '.join(results['modes'])}`",
        "",
    ]
    buckets = results["bucket_names"]
    models = results["models"]

    # Model throughput / VRAM overview
    lines.append("## Runtime & Memory")
    lines.append("")
    lines.append("| Model | Overall RTFx | Peak VRAM (GB) | Elapsed (s) |")
    lines.append("|---|---:|---:|---:|")
    for m in models:
        vram = f"{m['peak_vram_gb']:.2f}" if m.get("peak_vram_gb") is not None else "—"
        lines.append(f"| `{m['model_name']}` | {m.get('overall_rtfx', 0):.1f}x | {vram} | {m.get('elapsed_s', 0):.1f} |")
    lines.append("")

    for mode in results["modes"]:
        lines.append(f"## Mode: `{mode}`")
        lines.append("")
        lines.append("| Model | Bucket | N | WER | CER | ETPR (Ex/Rel) | DTPR (Ex/Rel) | Loop | RTFx |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in models:
            mname = m["model_name"]
            for b in buckets:
                agg = m["buckets"].get(b, {}).get(mode)
                if not agg:
                    continue
                etpr_cell = (
                    f"{agg['etpr_exact']*100:.1f}% / {agg['etpr_relaxed']*100:.1f}%"
                    if agg.get("etpr_exact") is not None
                    else "—"
                )
                dtpr_cell = (
                    f"{agg['dtpr_exact']*100:.1f}% / {agg['dtpr_relaxed']*100:.1f}%"
                    if agg.get("dtpr_exact") is not None
                    else "—"
                )
                lines.append(
                    f"| `{mname}` | `{b}` | {agg['n']} | {fmt_pct(agg.get('wer'))} | {fmt_pct(agg.get('cer'))} "
                    f"| {etpr_cell} | {dtpr_cell} | {fmt_pct(agg.get('loop_rate'))} | {agg.get('rtfx', 0):.1f}x |"
                )
                for sb_name, sb_agg in (agg.get("subbuckets") or {}).items():
                    sb_etpr = (
                        f"{sb_agg['etpr_exact']*100:.1f}% / {sb_agg['etpr_relaxed']*100:.1f}%"
                        if sb_agg.get("etpr_exact") is not None
                        else "—"
                    )
                    sb_dtpr = (
                        f"{sb_agg['dtpr_exact']*100:.1f}% / {sb_agg['dtpr_relaxed']*100:.1f}%"
                        if sb_agg.get("dtpr_exact") is not None
                        else "—"
                    )
                    lines.append(
                        f"| `{mname}` | `↳ {b}/{sb_name}` | {sb_agg['n']} | {fmt_pct(sb_agg.get('wer'))} | {fmt_pct(sb_agg.get('cer'))} "
                        f"| {sb_etpr} | {sb_dtpr} | {fmt_pct(sb_agg.get('loop_rate'))} | — |"
                    )
        lines.append("")

    # Optional side-by-side Audio-LLM vs Whisper comparison table
    if whisper_compare and whisper_compare.get("models"):
        lines.append("## Apples-to-Apples: Audio-LLM (`Hviske-v6`) vs Whisper")
        lines.append("")
        primary_h_mode = results["modes"][0]
        w_modes = whisper_compare.get("modes") or []
        w_mode = "auto_noprompt" if "auto_noprompt" in w_modes else (w_modes[0] if w_modes else None)
        if w_mode:
            lines.append(f"_Comparing Hviske-v6 `{primary_h_mode}` vs Whisper `{w_mode}` across shared buckets._")
            lines.append("")
            header = "| Bucket | " + " | ".join(f"`{m['model_name']}` WER" for m in models) + " | " + " | ".join(
                f"`{wm['model_name']}` WER" for wm in whisper_compare["models"]
            ) + " |"
            sep = "|---|" + "---:|" * (len(models) + len(whisper_compare["models"]))
            lines.append(header)
            lines.append(sep)
            for b in buckets:
                cells = [f"`{b}`"]
                for m in models:
                    agg = m["buckets"].get(b, {}).get(primary_h_mode)
                    cells.append(fmt_pct(agg.get("wer")) if agg else "—")
                for wm in whisper_compare["models"]:
                    wagg = wm.get("buckets", {}).get(b, {}).get(w_mode)
                    cells.append(fmt_pct(wagg.get("wer")) if wagg else "—")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    p = argparse.ArgumentParser(
        description="Evaluate stock syvai/hviske-v6 & fine-tuned hviske_v6_danglish across the 6 unseen Danglish/DA/EN benchmarks."
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "stock_hviske_v6=syvai/hviske-v6",
            f"hviske_v6_danglish_v1={root / 'models/exports/hviske_v6_danglish_v1'}",
        ],
        help="Model specs as `alias=repo_or_dir` (or `alias=base::lora_dir`)",
    )
    p.add_argument(
        "--eval-sets",
        nargs="+",
        default=None,
        help="Optional eval JSONLs as `bucket=path.jsonl` (defaults to the 6 standard unseen benchmarks)",
    )
    p.add_argument(
        "--out-dir",
        default=str(root / "logs/eval_hviske_v6"),
        help="Output directory for eval_results.json, eval_summary.md, predictions/",
    )
    p.add_argument(
        "--modes",
        default="cased_punc",
        help="Comma-separated Hviske-v6 style modes: cased_punc,auto,cased_nopunc,nocase_nopunc (default: cased_punc)",
    )
    p.add_argument("--batch-size", type=int, default=16, help="Inference batch size (default: 16)")
    p.add_argument("--num-beams", type=int, default=2, help="Beam size (default: 2, matching stock HviskeASR)")
    p.add_argument("--max-new-tokens", type=int, default=440, help="Max generated tokens per clip (default: 440)")
    p.add_argument("--limit", type=int, default=None, help="Max clips per eval set (for fast smoke tests)")
    p.add_argument("--device", default=None, help="Device: cuda or cpu (default: auto)")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Precision (default: bf16)")
    p.add_argument(
        "--compare-whisper-json",
        default="",
        help="Optional path to eval_hf_gpu.py eval_results.json for Audio-LLM vs Whisper comparison table",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODE_STYLE_MAP]
    if bad:
        raise ValueError(f"Unknown mode(s): {bad}. Valid: {sorted(MODE_STYLE_MAP.keys())}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    eval_specs = args.eval_sets
    if not eval_specs:
        eval_specs = [f"{name}={root / rel}" for name, rel in DEFAULT_SIX_BENCHMARKS]

    eval_sets: Dict[str, List[Dict[str, Any]]] = {}
    audio_cache: Dict[str, np.ndarray] = {}
    for spec in eval_specs:
        bucket, path_str = parse_named_spec(spec, lambda s: Path(s).stem)
        p = Path(path_str).expanduser().resolve()
        items = load_eval_manifest(p, bucket, limit=args.limit)
        eval_sets[bucket] = items
        for it in items:
            ap = it["audio_path"]
            if ap not in audio_cache:
                audio_cache[ap] = load_audio_16k(ap)
        print(f"[eval-hviske] Loaded bucket '{bucket}': {len(items)} clips from {p}", flush=True)

    model_specs: List[Tuple[str, str]] = [
        parse_named_spec(m, lambda s: Path(s).name if Path(s).expanduser().exists() else s.replace("/", "__"))
        for m in args.models
    ]

    all_model_results: List[Dict[str, Any]] = []
    for mname, mref in model_specs:
        pred_path = out_dir / "predictions" / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', mname)}.jsonl"
        res = evaluate_hviske_model(
            model_name=mname,
            model_ref=mref,
            eval_sets=eval_sets,
            audio_cache=audio_cache,
            modes=modes,
            batch_size=args.batch_size,
            num_beams=args.num_beams,
            max_new_tokens=args.max_new_tokens,
            device=device,
            dtype=dtype,
            pred_out_path=pred_path,
        )
        all_model_results.append(res)

    whisper_compare = None
    if args.compare_whisper_json and Path(args.compare_whisper_json).expanduser().exists():
        whisper_compare = json.loads(Path(args.compare_whisper_json).expanduser().read_text(encoding="utf-8"))

    results = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "dtype": args.dtype,
        "num_beams": args.num_beams,
        "max_new_tokens": args.max_new_tokens,
        "modes": modes,
        "bucket_names": list(eval_sets.keys()),
        "bucket_sizes": {k: len(v) for k, v in eval_sets.items()},
        "models": all_model_results,
    }

    json_path = out_dir / "eval_results.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = render_markdown_report(results, whisper_compare=whisper_compare)
    md_path = out_dir / "eval_summary.md"
    md_path.write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"[eval-hviske] Wrote JSON -> {json_path}")
    print(f"[eval-hviske] Wrote Markdown -> {md_path}")
    return results


if __name__ == "__main__":
    main()
