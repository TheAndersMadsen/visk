#!/usr/bin/env python3
"""
Assemble Round-2 Fine-Tuning Manifest (`~/danglish-asr/data/merged/train_r2.jsonl`)
from 4-teacher-verified Round-2 hard negatives + stratified replay from `train_final.jsonl`.

Also computes full 4-teacher & Conformer (`syvai/hviske-v5.3`) agreement/rescue statistics
and runs the EXACT 11-split zero-leakage & <=15% effective synthetic cap audit from
`assemble_dataset.py`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from assemble_dataset import (  # noqa: E402
    add_symmetric_dual_conditioning,
    assign_prompts,
    assign_unique_sample_ids,
    assign_whisper_langs,
    audit_zero_leakage,
    canonical_path,
    clean_optional_id,
    extract_entity_ids,
    load_jsonl_records,
    normalize_text,
    stable_hash_int,
    standardize_row,
    summarize_rows,
    write_jsonl,
)
from fuse_and_filter_danglish import pairwise_wer  # noqa: E402

DEFAULT_ROOT = Path.home() / "danglish-asr"


def load_held_out_splits(root: Path) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    val_rows = load_jsonl_records(root / "data/merged/val_final.jsonl")
    eval_dir = root / "data/eval"
    eval_manifests: Dict[str, List[Dict[str, Any]]] = {}
    for p in sorted(eval_dir.glob("eval_*.jsonl")):
        eval_manifests[p.name] = load_jsonl_records(p)
    test_clips = root / "data/podcasts/manifests/test_clips.jsonl"
    if test_clips.exists():
        eval_manifests["test_clips.jsonl"] = load_jsonl_records(test_clips)
    test_acc = root / "data/podcasts/fused/test/accepted.jsonl"
    if test_acc.exists():
        eval_manifests["accepted.jsonl"] = load_jsonl_records(test_acc)
    return val_rows, eval_manifests


def build_held_out_text_set(
    val_rows: Sequence[Dict[str, Any]],
    eval_manifests: Dict[str, List[Dict[str, Any]]],
) -> Set[str]:
    texts: Set[str] = set()
    for rows in [val_rows, *eval_manifests.values()]:
        for r in rows:
            txt = r.get("text") if r.get("text") is not None else r.get("reference")
            if txt is not None:
                nt = normalize_text(str(txt))
                if nt:
                    texts.add(nt)
    return texts


def compute_conformer_stats(
    fused_all_path: Path,
    accepted_path: Path,
) -> Dict[str, Any]:
    """Compute exact 4-teacher & syvai/hviske-v5.3 Conformer agreement/rescue stats."""
    if not fused_all_path.exists():
        return {"available": False}

    fused_rows = load_jsonl_records(fused_all_path)
    acc_ids = {r["clip_id"] for r in load_jsonl_records(accepted_path)} if accepted_path.exists() else set()

    n_total = len(fused_rows)
    n_h5_present = 0
    wer_eh5_list: List[float] = []
    wer_wh5_list: List[float] = []
    wer_hh5_list: List[float] = []
    wer_to_gold: Dict[str, List[float]] = defaultdict(list)
    closest_teacher = Counter()
    conformer_strictly_best = 0
    conformer_tied_best = 0
    conformer_rescues_vs_edda = 0
    conformer_rescues_vs_whisper = 0
    disagree_clips_judged = 0

    for r in fused_rows:
        teachers = r.get("teachers") or {}
        h5_txt = (teachers.get("hviske_v5_3") or {}).get("text", "").strip()
        if not h5_txt:
            continue
        n_h5_present += 1
        m = r.get("metrics") or {}
        if m.get("wer_edda_hviske_v5_3") is not None:
            wer_eh5_list.append(float(m["wer_edda_hviske_v5_3"]))
        if m.get("wer_whisper_hviske_v5_3") is not None:
            wer_wh5_list.append(float(m["wer_whisper_hviske_v5_3"]))
        if m.get("wer_hviske_v6_hviske_v5_3") is not None:
            wer_hh5_list.append(float(m["wer_hviske_v6_hviske_v5_3"]))

        fusion = r.get("fusion") or {}
        gold = (fusion.get("text") or "").strip()
        if r.get("clip_id") not in acc_ids or not gold:
            continue

        t_wers: Dict[str, float] = {}
        for tname in ("edda", "whisper_v3", "hviske_v6", "hviske_v5_3"):
            ttxt = (teachers.get(tname) or {}).get("text", "").strip()
            if ttxt:
                w = pairwise_wer(gold, ttxt)
                if w is not None:
                    t_wers[tname] = w
                    wer_to_gold[tname].append(w)

        if "hviske_v5_3" in t_wers and len(t_wers) >= 3:
            min_w = min(t_wers.values())
            winners = [k for k, v in t_wers.items() if abs(v - min_w) <= 1e-6]
            for w_name in winners:
                closest_teacher[w_name] += 1
            if winners == ["hviske_v5_3"]:
                conformer_strictly_best += 1
            elif "hviske_v5_3" in winners:
                conformer_tied_best += 1

            wer_ew = m.get("wer_edda_whisper")
            if wer_ew is not None and float(wer_ew) >= 0.15:
                disagree_clips_judged += 1
                if "edda" in t_wers and t_wers["hviske_v5_3"] + 0.03 < t_wers["edda"]:
                    conformer_rescues_vs_edda += 1
                if "whisper_v3" in t_wers and t_wers["hviske_v5_3"] + 0.03 < t_wers["whisper_v3"]:
                    conformer_rescues_vs_whisper += 1

    def _mean(xs: List[float]) -> Optional[float]:
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "available": True,
        "total_fused_rows": n_total,
        "hviske_v5_3_present": n_h5_present,
        "mean_pairwise_wer": {
            "edda_vs_hviske_v5_3": _mean(wer_eh5_list),
            "whisper_v3_vs_hviske_v5_3": _mean(wer_wh5_list),
            "hviske_v6_vs_hviske_v5_3": _mean(wer_hh5_list),
        },
        "mean_wer_to_final_gold_accepted": {k: _mean(v) for k, v in sorted(wer_to_gold.items())},
        "closest_teacher_wins_incl_ties": dict(closest_teacher),
        "conformer_strictly_closest_to_gold": conformer_strictly_best,
        "conformer_tied_closest_to_gold": conformer_tied_best,
        "disagreement_clips_wer_ew_ge_0_15": disagree_clips_judged,
        "conformer_beats_edda_by_ge_3pp": conformer_rescues_vs_edda,
        "conformer_beats_whisper_v3_by_ge_3pp": conformer_rescues_vs_whisper,
    }


def sample_replay_bucket_by_hours(
    rows: Sequence[Dict[str, Any]],
    target_hours: float,
    *,
    group_key: str,
    rng: random.Random,
    prioritize_en_to_da: bool = False,
) -> List[Dict[str, Any]]:
    """
    Stratified replay sampling from `train_final.jsonl` by `group_key` (e.g. `sub_source`)
    up to `target_hours`, keeping unique `sample_id`s intact.
    """
    if target_hours <= 0.0 or not rows:
        return []
    by_grp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_grp[str(r.get(group_key) or r.get("source") or "default")].append(copy.deepcopy(r))

    for g in by_grp:
        if prioritize_en_to_da:
            en2da = [x for x in by_grp[g] if x.get("is_en_to_da")]
            other = [x for x in by_grp[g] if not x.get("is_en_to_da")]
            rng.shuffle(en2da)
            rng.shuffle(other)
            by_grp[g] = en2da + other
        else:
            rng.shuffle(by_grp[g])

    groups = sorted(by_grp.keys())
    per_grp_cap = target_hours / max(len(groups), 1)
    picked: List[Dict[str, Any]] = []
    picked_ids: Set[str] = set()
    used_hrs = 0.0

    # Pass 1: Water-fill across sub-sources
    for g in groups:
        g_hrs = 0.0
        for r in by_grp[g]:
            if g_hrs >= per_grp_cap or used_hrs >= target_hours:
                break
            sid = str(r.get("sample_id") or r["clip_id"])
            if sid in picked_ids:
                continue
            picked.append(r)
            picked_ids.add(sid)
            d = float(r["duration_s"]) / 3600.0
            g_hrs += d
            used_hrs += d

    # Pass 2: Top up from remaining rows if some sub-sources had fewer hours
    if used_hrs < target_hours * 0.98:
        leftover = [r for g in groups for r in by_grp[g] if str(r.get("sample_id") or r["clip_id"]) not in picked_ids]
        rng.shuffle(leftover)
        for r in leftover:
            if used_hrs >= target_hours:
                break
            sid = str(r.get("sample_id") or r["clip_id"])
            picked.append(r)
            picked_ids.add(sid)
            used_hrs += float(r["duration_s"]) / 3600.0

    return picked


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Assemble Round-2 hard-negative + replay fine-tuning manifest (train_r2.jsonl).")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument(
        "--hard-negatives",
        default=str(DEFAULT_ROOT / "data/podcasts/fused/train_hard_negatives/accepted_hard_negatives.jsonl"),
    )
    p.add_argument(
        "--hard-negatives-fused-all",
        default=str(DEFAULT_ROOT / "data/podcasts/fused/train_hard_negatives/fused_all.jsonl"),
    )
    p.add_argument("--train-final", default=str(DEFAULT_ROOT / "data/merged/train_final.jsonl"))
    p.add_argument("--out-manifest", default=str(DEFAULT_ROOT / "data/merged/train_r2.jsonl"))
    p.add_argument("--out-summary", default=str(DEFAULT_ROOT / "data/merged/train_r2_summary.json"))

    # Round-2 weighting & target replay hours (~15-17h effective total)
    p.add_argument("--hn-danglish-copies", type=int, default=2, help="Base copies for accepted R2 hard-negative Danglish clips (default: 2)")
    p.add_argument("--hn-da-max-hours", type=float, default=1.5, help="Max base hours of non-Danglish R2 hard-negative Danish clips (default: 1.5)")
    p.add_argument("--hn-max-effective-hours", type=float, default=9.5, help="Cap effective hours of R2 hard negatives (default: 9.5)")
    p.add_argument("--dual-cond-da-to-en", type=float, default=0.45, help="Dual-cond DA->EN ratio for R2 hard-negative Danglish clips")
    p.add_argument("--dual-cond-en-to-da", type=float, default=0.60, help="Dual-cond EN->DA ratio for R2 hard-negative Danglish clips")
    p.add_argument("--en-danglish-ratio", type=float, default=0.30, help="Primary whisper_lang='en' ratio for R2 Danglish clips")

    # Replay hours from train_final.jsonl
    p.add_argument("--replay-pure-da-hours", type=float, default=2.2)
    p.add_argument("--replay-pure-en-hours", type=float, default=2.0)
    p.add_argument("--replay-stitched-hours", type=float, default=1.2)
    p.add_argument("--replay-synth-hours", type=float, default=1.6)
    p.add_argument("--replay-silence-hours", type=float, default=0.4)
    p.add_argument("--replay-r1-podcast-hours", type=float, default=0.6)

    p.add_argument("--max-synth-ratio", type=float, default=0.15, help="Hard ceiling on effective synthetic hours ratio (default: 0.15)")
    p.add_argument("--codictate-prompt-ratio", type=float, default=0.30)
    p.add_argument("--context-prompt-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    root = Path(args.root).expanduser().resolve()

    hn_path = Path(args.hard_negatives).expanduser().resolve()
    fused_all_path = Path(args.hard_negatives_fused_all).expanduser().resolve()
    train_final_path = Path(args.train_final).expanduser().resolve()
    out_manifest = Path(args.out_manifest).expanduser().resolve()
    out_summary = Path(args.out_summary).expanduser().resolve()

    val_rows, eval_manifests = load_held_out_splits(root)
    held_out_texts = build_held_out_text_set(val_rows, eval_manifests)

    # 1. Load & standardize accepted Round-2 hard negatives
    raw_hn = load_jsonl_records(hn_path)
    hn_dg_base: List[Dict[str, Any]] = []
    hn_da_base: List[Dict[str, Any]] = []
    n_text_filtered = 0

    for rec in raw_hn:
        is_dg = bool(rec.get("is_danglish"))
        bucket = "podcast_danglish" if is_dg else "podcast_da"
        std = standardize_row(
            rec,
            bucket=bucket,
            split="train",
            verify_audio=True,
            min_dur=1.0,
            max_dur=30.0,
            force_is_danglish=is_dg,
        )
        if std is None:
            continue
        std["source"] = "danish_podcast_r2_hard_neg"
        std["sub_source"] = "danish_podcast_r2_hard_neg"
        std["is_round2_hard_negative"] = True
        # Drop any rare short-phrase exact normalized-text collision with held-out splits
        nt = normalize_text(std["text"])
        if nt and nt in held_out_texts:
            n_text_filtered += 1
            continue
        if is_dg:
            hn_dg_base.append(std)
        else:
            hn_da_base.append(std)

    print(
        f"[r2] Loaded {len(raw_hn)} accepted hard negatives -> "
        f"{len(hn_dg_base)} Danglish ({sum(r['duration_s'] for r in hn_dg_base)/3600:.2f}h), "
        f"{len(hn_da_base)} Danish ({sum(r['duration_s'] for r in hn_da_base)/3600:.2f}h), "
        f"held_out_text_filtered={n_text_filtered}",
        flush=True,
    )

    # Prioritize highest danglish_score / disagreement for Danglish, and cap non-Danglish R2 hours
    hn_dg_base.sort(key=lambda r: (-float(r.get("danglish_score") or 0.0), r["clip_id"]))
    hn_da_base.sort(key=lambda r: (-float(r.get("danglish_score") or 0.0), r["clip_id"]))

    hn_da_kept: List[Dict[str, Any]] = []
    da_hrs = 0.0
    for r in hn_da_base:
        if da_hrs >= args.hn_da_max_hours:
            break
        hn_da_kept.append(r)
        da_hrs += float(r["duration_s"]) / 3600.0

    # Assign primary whisper_lang + symmetric dual conditioning on copy 1 of hard-negative Danglish
    assign_whisper_langs(hn_dg_base, en_danglish_ratio=args.en_danglish_ratio, seed=args.seed)
    assign_whisper_langs(hn_da_kept, en_danglish_ratio=0.0, seed=args.seed + 1)

    hn_dg_dual = add_symmetric_dual_conditioning(
        hn_dg_base,
        dual_cond_da_to_en=args.dual_cond_da_to_en,
        dual_cond_en_to_da=args.dual_cond_en_to_da,
        seed=args.seed + 2,
    )

    # Add optional upsampled copies of hard-negative Danglish up to --hn-max-effective-hours
    hn_rows: List[Dict[str, Any]] = list(hn_dg_dual) + list(hn_da_kept)
    hn_eff_hrs = sum(float(r["duration_s"]) for r in hn_rows) / 3600.0
    if args.hn_danglish_copies >= 2 and hn_eff_hrs < args.hn_max_effective_hours:
        for copy_idx in range(2, args.hn_danglish_copies + 1):
            for r in hn_dg_base:
                if hn_eff_hrs >= args.hn_max_effective_hours:
                    break
                dup = copy.deepcopy(r)
                dup["is_upsampled"] = True
                dup["upsample_copy"] = copy_idx
                # Flip language on 50% of upsampled copies for balanced bidirectional robustness
                if (stable_hash_int(f"r2flip:{args.seed}:{r['clip_id']}:{copy_idx}") % 2) == 0:
                    dup["whisper_lang"] = "en" if dup["whisper_lang"] == "da" else "da"
                    dup["is_dual_conditioned"] = True
                    dup["dual_cond_direction"] = "da_to_en" if dup["whisper_lang"] == "en" else "en_to_da"
                hn_rows.append(dup)
                hn_eff_hrs += float(dup["duration_s"]) / 3600.0

    # Trim if base + dual already exceeded --hn-max-effective-hours (trim non-Danglish first, then dual copies)
    if hn_eff_hrs > args.hn_max_effective_hours:
        # Keep all primary Danglish base rows; cap total cleanly
        dg_primary = [r for r in hn_rows if r["bucket"] == "podcast_danglish" and not r.get("is_dual_conditioned") and not r.get("is_upsampled")]
        dg_extra = [r for r in hn_rows if r["bucket"] == "podcast_danglish" and (r.get("is_dual_conditioned") or r.get("is_upsampled"))]
        da_only = [r for r in hn_rows if r["bucket"] == "podcast_da"]
        rng.shuffle(dg_extra)
        rng.shuffle(da_only)
        trimmed = list(dg_primary)
        cur = sum(float(r["duration_s"]) for r in trimmed) / 3600.0
        for pool in (dg_extra, da_only):
            for r in pool:
                if cur >= args.hn_max_effective_hours:
                    break
                trimmed.append(r)
                cur += float(r["duration_s"]) / 3600.0
        hn_rows = trimmed
        hn_eff_hrs = cur

    # Assign prompts & unique sample_ids for Round-2 hard negatives (within-split context only)
    assign_unique_sample_ids(hn_rows)
    assign_prompts(
        hn_rows,
        seed=args.seed + 5,
        codictate_ratio=args.codictate_prompt_ratio,
        context_ratio=args.context_prompt_ratio,
    )

    # 2. Stratified Replay from Round-1 `train_final.jsonl` (prevents ANY forgetting!)
    r1_rows = load_jsonl_records(train_final_path)
    by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in r1_rows:
        r_copy = copy.deepcopy(r)
        r_copy["is_round2_hard_negative"] = False
        by_bucket[r_copy["bucket"]].append(r_copy)

    rep_pure_da = sample_replay_bucket_by_hours(by_bucket["pure_da"], args.replay_pure_da_hours, group_key="sub_source", rng=rng)
    rep_pure_en = sample_replay_bucket_by_hours(by_bucket["pure_en"], args.replay_pure_en_hours, group_key="sub_source", rng=rng)
    rep_stitched = sample_replay_bucket_by_hours(by_bucket["stitched_real_danglish"], args.replay_stitched_hours, group_key="sub_source", rng=rng)
    rep_silence = sample_replay_bucket_by_hours(by_bucket["silence_grounding"], args.replay_silence_hours, group_key="sub_source", rng=rng)
    rep_r1_pod = sample_replay_bucket_by_hours(by_bucket["podcast_danglish"], args.replay_r1_podcast_hours, group_key="show_slug", rng=rng)

    non_synth = hn_rows + rep_pure_da + rep_pure_en + rep_stitched + rep_silence + rep_r1_pod
    non_synth_hrs = sum(float(r["duration_s"]) for r in non_synth) / 3600.0

    # Strictly enforce <= max_synth_ratio (default 15.0%) on EFFECTIVE hours!
    max_allowed_synth_hrs = (args.max_synth_ratio / (1.0 - args.max_synth_ratio)) * non_synth_hrs * 0.96
    synth_target = min(args.replay_synth_hours, max_allowed_synth_hrs)
    rep_synth = sample_replay_bucket_by_hours(
        by_bucket["synth_danglish"],
        synth_target,
        group_key="category",
        rng=rng,
        prioritize_en_to_da=True,
    )
    while rep_synth:
        s_hrs = sum(float(r["duration_s"]) for r in rep_synth) / 3600.0
        if s_hrs / (non_synth_hrs + s_hrs) <= args.max_synth_ratio - 1e-4:
            break
        drop_idx = next((i for i in range(len(rep_synth) - 1, -1, -1) if not rep_synth[i].get("is_en_to_da")), len(rep_synth) - 1)
        rep_synth.pop(drop_idx)

    r2_rows = non_synth + rep_synth
    # Re-assign strictly unique sample_ids across the full combined Round-2 manifest
    assign_unique_sample_ids(r2_rows)
    r2_rows.sort(key=lambda r: stable_hash_int(f"r2order:{args.seed}:{r['sample_id']}"))

    # 3. Strict 11-split Zero-Leakage + <=15% Synth Cap Audit!
    leakage_report = audit_zero_leakage(
        r2_rows,
        val_rows,
        eval_manifests,
        max_synth_ratio=args.max_synth_ratio,
    )

    # 4. Write train_r2.jsonl atomically + train_r2_summary.json
    tmp_out = out_manifest.with_suffix(".jsonl.tmp")
    write_jsonl(tmp_out, r2_rows)
    os.replace(tmp_out, out_manifest)

    r2_stats = summarize_rows(r2_rows)
    conformer_stats = compute_conformer_stats(fused_all_path, hn_path)

    r2_hn_only = [r for r in r2_rows if r.get("is_round2_hard_negative")]
    r2_replay_only = [r for r in r2_rows if not r.get("is_round2_hard_negative")]

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "out_manifest": str(out_manifest),
        "inputs": {
            "accepted_hard_negatives": str(hn_path),
            "fused_all": str(fused_all_path),
            "train_final_replay": str(train_final_path),
        },
        "round2_hard_negatives_contribution": {
            "accepted_input_clips": len(raw_hn),
            "held_out_text_filtered": n_text_filtered,
            "unique_clips_included": len({r["clip_id"] for r in r2_hn_only}),
            "effective_rows": len(r2_hn_only),
            "effective_hours": round(sum(float(r["duration_s"]) for r in r2_hn_only) / 3600.0, 4),
            "effective_hour_pct": round(
                100.0 * sum(float(r["duration_s"]) for r in r2_hn_only) / max(sum(float(r["duration_s"]) for r in r2_rows), 1e-6),
                2,
            ),
            "replay_effective_rows": len(r2_replay_only),
            "replay_effective_hours": round(sum(float(r["duration_s"]) for r in r2_replay_only) / 3600.0, 4),
        },
        "conformer_hviske_v5_3_stats": conformer_stats,
        "train_r2": r2_stats,
        "zero_leakage_audit": leakage_report,
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[r2] SUCCESS -> {out_manifest}\n"
        f"     rows={r2_stats['n_rows']}, unique_clips={r2_stats['unique_clips']}, "
        f"total_hours={r2_stats['total_hours']}h, synth_pct={leakage_report['synth_effective_ratio']*100:.2f}%, "
        f"en_to_da_rows={r2_stats['en_to_da_rows']}, "
        f"danglish_en_pct={r2_stats['danglish_en_pct']}%, "
        f"zero_leakage={leakage_report['status']} ({len(leakage_report['checked_splits'])} splits)",
        flush=True,
    )


if __name__ == "__main__":
    main()
