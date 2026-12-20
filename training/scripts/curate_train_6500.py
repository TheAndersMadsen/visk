#!/usr/bin/env python3
"""
Create a curated, episode-stratified 6,500-clip (~27.5h) train podcast manifest
from train_clips.jsonl, prioritizing heavy-Danglish dev/AI/SaaS/tech shows and
high-density speech clips (5.0s <= duration_s <= 22.0s, speech_ratio >= 0.70).

CPU-only, deterministic, strictly verifies zero overlap with val and test manifests.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

MANIFEST_DIR = Path(os.environ.get("DANGLISH_ROOT", Path.home() / "danglish-asr")) / "data/podcasts/manifests"
TRAIN_IN = MANIFEST_DIR / "train_clips.jsonl"
VAL_IN = MANIFEST_DIR / "val_clips.jsonl"
TEST_IN = MANIFEST_DIR / "test_clips.jsonl"
OUT_PATH = MANIFEST_DIR / "train_curated_6500.jsonl"
SUMMARY_PATH = MANIFEST_DIR / "train_curated_6500_summary.json"

# Priority 14 heavy-Danglish dev/AI/SaaS/tech shows (~350-500 clips each;
# frederik_forklarer_internettet capped at all 245 available HQ clips) -> 5,355 clips
# Remaining 6 shows (180-200 clips each) -> 1,145 clips
# Grand total = 6,500 clips (~27.5 hours)
SHOW_QUOTAS: Dict[str, int] = {
    # Priority 14 heavy-Danglish dev/AI/SaaS/tech shows
    "verbos": 500,
    "saas_koebmaend": 420,
    "bootstrapping": 420,
    "revenue_aligned": 420,
    "ai_denmark": 400,
    "ai_revolutionen": 400,
    "ai_dans_paa_roser": 380,
    "edb_5_0": 380,
    "johnnys_garage": 370,
    "founders_and_finance": 360,
    "innovators_club": 360,
    "udviklere_er_ogsaa_mennesker": 350,
    "techtopia": 350,
    "frederik_forklarer_internettet": 245,
    # Remaining 6 shows (~150-250 clips each)
    "datarodet": 200,
    "teknisk_set": 200,
    "tech_og_strategi": 195,
    "cybernormer": 190,
    "elektronista": 180,
    "kpmg_tech_talk": 180,
}

PRIORITY_14 = {
    "verbos",
    "saas_koebmaend",
    "bootstrapping",
    "ai_denmark",
    "ai_revolutionen",
    "ai_dans_paa_roser",
    "edb_5_0",
    "revenue_aligned",
    "founders_and_finance",
    "udviklere_er_ogsaa_mennesker",
    "johnnys_garage",
    "innovators_club",
    "frederik_forklarer_internettet",
    "techtopia",
}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_hq(clip: Dict[str, Any]) -> bool:
    dur = float(clip["duration_s"])
    sr = float(clip["speech_ratio"])
    return 5.0 <= dur <= 22.0 and sr >= 0.70


def water_fill_quotas(capacities: Dict[str, int], target: int) -> Dict[str, int]:
    """Distribute `target` as evenly as possible across keys without exceeding capacities."""
    alloc = {k: 0 for k in capacities}
    total_cap = sum(capacities.values())
    remaining = min(target, total_cap)

    while remaining > 0:
        active = sorted(
            [k for k, cap in capacities.items() if alloc[k] < cap],
            key=lambda k: (-(capacities[k] - alloc[k]), k),
        )
        if not active:
            break
        share = max(1, remaining // len(active))
        progressed = False
        for k in active:
            if remaining <= 0:
                break
            give = min(share, capacities[k] - alloc[k], remaining)
            if give > 0:
                alloc[k] += give
                remaining -= give
                progressed = True
        if not progressed:
            break
    return alloc


def evenly_spaced_pick(clips: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    """Pick `k` uniformly spaced clips across chronological order (strictly distinct)."""
    n = len(clips)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(clips)
    ordered = sorted(clips, key=lambda c: (float(c.get("start_s", 0.0)), c["clip_id"]))
    indices = [int((i + 0.5) * n / k) for i in range(k)]
    assert len(set(indices)) == k and indices == sorted(indices) and indices[-1] < n
    return [ordered[idx] for idx in indices]


def main() -> None:
    train_rows = load_jsonl(TRAIN_IN)
    val_rows = load_jsonl(VAL_IN)
    test_rows = load_jsonl(TEST_IN)

    by_show_ep: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in train_rows:
        by_show_ep[r["show_slug"]][r["episode_id"]].append(r)

    assert set(by_show_ep.keys()) == set(SHOW_QUOTAS.keys()), (
        f"Show set mismatch: {set(by_show_ep.keys()) ^ set(SHOW_QUOTAS.keys())}"
    )

    selected: List[Dict[str, Any]] = []
    show_summary: List[Dict[str, Any]] = []

    for slug in sorted(SHOW_QUOTAS.keys()):
        quota = SHOW_QUOTAS[slug]
        ep_map = by_show_ep[slug]
        hq_by_ep = {ep: [c for c in clips if is_hq(c)] for ep, clips in ep_map.items()}
        fb_by_ep = {
            ep: sorted(
                [c for c in clips if not is_hq(c)],
                key=lambda c: (
                    0 if 5.0 <= float(c["duration_s"]) <= 22.0 else 1,
                    -float(c["speech_ratio"]),
                    c["clip_id"],
                ),
            )
            for ep, clips in ep_map.items()
        }

        hq_caps = {ep: len(v) for ep, v in hq_by_ep.items()}
        hq_alloc = water_fill_quotas(hq_caps, quota)

        show_clips: List[Dict[str, Any]] = []
        ep_counts: Dict[str, int] = {}
        n_hq_used = 0
        n_fb_used = 0

        for ep in sorted(ep_map.keys()):
            picked = evenly_spaced_pick(hq_by_ep[ep], hq_alloc[ep])
            show_clips.extend(picked)
            ep_counts[ep] = len(picked)
            n_hq_used += len(picked)

        # Fallback only if show HQ pool < quota
        shortfall = quota - len(show_clips)
        if shortfall > 0:
            fb_caps = {ep: len(v) for ep, v in fb_by_ep.items()}
            fb_alloc = water_fill_quotas(fb_caps, shortfall)
            for ep in sorted(ep_map.keys()):
                extra = evenly_spaced_pick(fb_by_ep[ep], fb_alloc[ep])
                show_clips.extend(extra)
                ep_counts[ep] += len(extra)
                n_fb_used += len(extra)

        selected.extend(show_clips)
        hrs = sum(float(c["duration_s"]) for c in show_clips) / 3600.0
        avg_dur = sum(float(c["duration_s"]) for c in show_clips) / max(len(show_clips), 1)
        avg_sr = sum(float(c["speech_ratio"]) for c in show_clips) / max(len(show_clips), 1)
        show_summary.append(
            {
                "show_slug": slug,
                "tier": "priority_14" if slug in PRIORITY_14 else "remaining_6",
                "episodes_total": len(ep_map),
                "episodes_covered": sum(1 for v in ep_counts.values() if v > 0),
                "clips_per_ep_min": min(ep_counts.values()),
                "clips_per_ep_max": max(ep_counts.values()),
                "target_clips": quota,
                "selected_clips": len(show_clips),
                "hq_clips": n_hq_used,
                "fallback_clips": n_fb_used,
                "hours": round(hrs, 3),
                "mean_dur_s": round(avg_dur, 2),
                "mean_speech_ratio": round(avg_sr, 4),
            }
        )

    # Sort deterministically by clip_id
    selected.sort(key=lambda c: c["clip_id"])

    # Strict invariants & zero-overlap checks against val and test
    sel_clip_ids = {c["clip_id"] for c in selected}
    sel_audio_paths = {c["audio_path"] for c in selected}
    sel_shows = {c["show_slug"] for c in selected}
    sel_eps = {c["episode_id"] for c in selected}

    assert len(sel_clip_ids) == len(selected), "Duplicate clip_id!"
    assert len(sel_audio_paths) == len(selected), "Duplicate audio_path!"

    for split_name, other_rows in (("val", val_rows), ("test", test_rows)):
        o_shows = {r["show_slug"] for r in other_rows}
        o_eps = {r["episode_id"] for r in other_rows}
        o_cids = {r["clip_id"] for r in other_rows}
        o_paths = {r["audio_path"] for r in other_rows}
        assert not (sel_shows & o_shows), f"Show overlap with {split_name}: {sel_shows & o_shows}"
        assert not (sel_eps & o_eps), f"Episode overlap with {split_name}: {sel_eps & o_eps}"
        assert not (sel_clip_ids & o_cids), f"Clip overlap with {split_name}"
        assert not (sel_audio_paths & o_paths), f"Audio path overlap with {split_name}"

    # Verify all audio paths exist on disk
    missing_files = [c["audio_path"] for c in selected if not Path(c["audio_path"]).exists()]
    assert not missing_files, f"Missing {len(missing_files)} WAV files! Sample: {missing_files[:3]}"

    # Write manifest atomically
    tmp_out = OUT_PATH.with_suffix(".jsonl.tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for c in selected:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    os.replace(tmp_out, OUT_PATH)

    total_hours = sum(float(c["duration_s"]) for c in selected) / 3600.0
    total_hq = sum(1 for c in selected if is_hq(c))
    summary = {
        "manifest_path": str(OUT_PATH),
        "total_clips": len(selected),
        "total_hours": round(total_hours, 3),
        "hq_clips": total_hq,
        "hq_pct": round(100.0 * total_hq / max(len(selected), 1), 2),
        "shows_covered": len(sel_shows),
        "episodes_covered": len(sel_eps),
        "priority_14_clips": sum(s["selected_clips"] for s in show_summary if s["tier"] == "priority_14"),
        "priority_14_hours": round(sum(s["hours"] for s in show_summary if s["tier"] == "priority_14"), 3),
        "remaining_6_clips": sum(s["selected_clips"] for s in show_summary if s["tier"] == "remaining_6"),
        "remaining_6_hours": round(sum(s["hours"] for s in show_summary if s["tier"] == "remaining_6"), 3),
        "zero_overlap_val_test_verified": True,
        "all_wavs_exist_verified": True,
        "shows": sorted(show_summary, key=lambda x: (0 if x["tier"] == "priority_14" else 1, -x["selected_clips"], x["show_slug"])),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {len(selected)} clips ({total_hours:.2f}h, {total_hq}/{len(selected)} HQ) -> {OUT_PATH}")
    print(f"Shows: {len(sel_shows)}/20 | Episodes: {len(sel_eps)}/85 | Zero val/test overlap: VERIFIED")
    print(f"\n{'TIER':11s} | {'SHOW':30s} | {'EPS':5s} | {'PER_EP':7s} | {'CLIPS':5s} | {'HQ':5s} | {'HOURS':6s} | {'MEAN_S':6s} | {'SR':6s}")
    print("-" * 102)
    for s in summary["shows"]:
        print(
            f"{s['tier']:11s} | {s['show_slug']:30s} | {s['episodes_covered']:2d}/{s['episodes_total']:<2d} | "
            f"{s['clips_per_ep_min']:3d}-{s['clips_per_ep_max']:<3d} | {s['selected_clips']:5d} | "
            f"{s['hq_clips']:5d} | {s['hours']:6.2f} | {s['mean_dur_s']:6.2f} | {s['mean_speech_ratio']:6.4f}"
        )


if __name__ == "__main__":
    main()
