#!/usr/bin/env python3
"""
Round-3 podcast scale-up.

Downloads and VAD-slices many more episodes from the existing RSS catalog, reusing the
proven per-episode pipeline in download_and_vad_podcasts.py (same trimming, Silero VAD,
chunking and quality filters, same per-episode state files). Show-level train/val/test
splits are taken from the catalog unchanged, so test shows never enter training.

Streaming: each episode is sliced as soon as it has downloaded, so partial progress is
usable. Fully resumable: finished episodes are skipped via their state files.

Outputs (data/podcasts/manifests/):
  r3_plan.json                 selection plan
  r3_<split>_clips.jsonl       all clips of the episodes selected in this round
  r3_summary.json              per-show hours and clip counts
  R3_DOWNLOAD_DONE             marker written on success
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_and_vad_podcasts as D  # noqa: E402

MAX_EPISODE_S = 3.5 * 3600


def build_plan(catalog: dict, caps_h: dict[str, float], already: set[str]) -> list[dict]:
    plans = []
    for show in catalog["shows"]:
        split, sid = show["split"], show["show_id"]
        cap = caps_h.get(split, 0.0)
        if cap <= 0:
            continue
        eps = [
            e for e in show["episodes"]
            if 600 <= (e.get("duration_s") or 0) <= MAX_EPISODE_S and e.get("enclosure_url")
        ]
        eps = [
            e for e in eps
            if not D.HOLIDAY_RE.search((e.get("title") or "") + " " + (e.get("description") or "")[:150])
        ]
        eps.sort(key=lambda e: (e.get("pub_date") or "", e.get("episode_id") or ""), reverse=True)
        chosen, hours = [], 0.0
        for e in eps:
            if e["episode_id"] in already:
                continue
            if hours >= cap:
                break
            chosen.append(e)
            hours += e["duration_s"] / 3600.0
        plans.append({
            "split": split, "show_slug": sid, "show_name": show["show_name"],
            "planned_hours": round(hours, 2), "episodes": chosen,
        })
    return plans


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-hours-per-show", type=float, default=16.0)
    ap.add_argument("--val-hours-per-show", type=float, default=4.0)
    ap.add_argument("--test-hours-per-show", type=float, default=5.0)
    ap.add_argument("--dl-workers", type=int, default=8)
    ap.add_argument("--vad-workers", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    catalog = json.loads(D.CATALOG_PATH.read_text(encoding="utf-8"))
    D.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    plan_path = D.MANIFEST_DIR / "r3_plan.json"

    if plan_path.exists():
        # Resume with the frozen plan so the selection never drifts between runs.
        saved = json.loads(plan_path.read_text(encoding="utf-8"))
        by_id = {e["episode_id"]: e for s in catalog["shows"] for e in s["episodes"]}
        plans = [
            {**p, "episodes": [by_id[i] for i in p["episode_ids"] if i in by_id]}
            for p in saved["shows"]
        ]
        D.log(f"Resuming frozen plan {plan_path}")
    else:
        already = {p.stem for p in D.EP_STATE_DIR.glob("*.json")}
        caps = {"train": args.train_hours_per_show, "val": args.val_hours_per_show,
                "test": args.test_hours_per_show}
        plans = build_plan(catalog, caps, already)
        if not args.dry_run:
            plan_path.write_text(json.dumps({
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "caps_hours_per_show": caps,
                "shows": [{k: v for k, v in p.items() if k != "episodes"}
                          | {"episode_ids": [e["episode_id"] for e in p["episodes"]]} for p in plans],
            }, indent=1, ensure_ascii=False), encoding="utf-8")

    tot = defaultdict(lambda: [0, 0.0])
    for p in plans:
        tot[p["split"]][0] += len(p["episodes"])
        tot[p["split"]][1] += sum(e["duration_s"] for e in p["episodes"]) / 3600.0
        D.log(f"  PLAN [{p['split']:5s}/{p['show_slug']:32s}] {len(p['episodes']):3d} episodes "
              f"{sum(e['duration_s'] for e in p['episodes'])/3600.0:6.1f}h")
    for sp, (n, h) in sorted(tot.items()):
        D.log(f"  --> {sp.upper()}: {n} episodes, {h:.1f}h raw")
    if args.dry_run:
        return 0

    D.TMP_WAV_DIR.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    vad_futs: list[concurrent.futures.Future] = []
    stats = {"dl_ok": 0, "dl_err": 0, "dl_hours": 0.0}

    vad_pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=args.vad_workers, initializer=D._init_vad_worker)

    def do_show(p: dict) -> None:
        for ep in p["episodes"]:
            ok, raw_path, dur, status = D.download_single_episode(p["split"], p["show_slug"], ep)
            if not ok:
                with lock:
                    stats["dl_err"] += 1
                D.log(f"  DL ERR [{p['split']}/{p['show_slug']}] {ep['episode_id']} - {status}")
                continue
            info = {
                "split": p["split"], "show_slug": p["show_slug"], "show_name": p["show_name"],
                "episode_id": ep["episode_id"], "episode_title": ep.get("title") or "",
                "pub_date": ep.get("pub_date") or "", "rss_duration_s": ep.get("duration_s"),
                "probed_duration_s": dur, "raw_path": str(raw_path), "download_status": status,
            }
            with lock:
                stats["dl_ok"] += 1
                stats["dl_hours"] += (dur or 0) / 3600.0
                vad_futs.append(vad_pool.submit(D.process_one_episode, info))
                n_ok, hrs = stats["dl_ok"], stats["dl_hours"]
            if n_ok % 10 == 0:
                D.log(f"  DL progress: {n_ok} episodes, {hrs:.1f}h raw, {time.time()-t0:.0f}s")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_workers) as dl_pool:
        list(dl_pool.map(do_show, plans))
    D.log(f"Downloads finished: ok={stats['dl_ok']} err={stats['dl_err']} "
          f"{stats['dl_hours']:.1f}h raw in {time.time()-t0:.0f}s; waiting for slicing")

    results, n_err = [], 0
    for i, fut in enumerate(concurrent.futures.as_completed(vad_futs), 1):
        try:
            res = fut.result()
        except Exception as exc:  # worker crash
            res = {"status": "error", "error": repr(exc)}
        if res.get("status") == "ok":
            results.append(res)
        else:
            n_err += 1
            D.log(f"  VAD ERR {res.get('episode_id')}: {res.get('error')}")
        if i % 20 == 0:
            D.log(f"  VAD progress: {i}/{len(vad_futs)}")
    vad_pool.shutdown()

    per_split: dict[str, list[dict]] = defaultdict(list)
    per_show: dict[str, dict] = {}
    for res in results:
        per_split[res["split"]].extend(res["clips"])
        st = per_show.setdefault(res["show_slug"], {
            "split": res["split"], "episodes": 0, "clips": 0, "raw_hours": 0.0, "kept_hours": 0.0})
        st["episodes"] += 1
        st["clips"] += res["clip_count"]
        st["raw_hours"] += res["raw_duration_s"] / 3600.0
        st["kept_hours"] += res["kept_duration_s"] / 3600.0
    summary = {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "elapsed_s": round(time.time() - t0, 1), "download_errors": stats["dl_err"],
               "vad_errors": n_err, "splits": {}, "shows": per_show}
    for sp, clips in per_split.items():
        clips.sort(key=lambda c: c["clip_id"])
        ids = [c["clip_id"] for c in clips]
        assert len(ids) == len(set(ids)), f"duplicate clip ids in {sp}"
        out = D.MANIFEST_DIR / f"r3_{sp}_clips.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for c in clips:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        hrs = sum(c["duration_s"] for c in clips) / 3600.0
        summary["splits"][sp] = {"clips": len(clips), "kept_hours": round(hrs, 2),
                                 "episodes": len({c["episode_id"] for c in clips}),
                                 "shows": len({c["show_slug"] for c in clips}), "manifest": str(out)}
        D.log(f"  {sp}: {len(clips)} clips, {hrs:.1f}h kept -> {out}")
    for st in per_show.values():
        st["raw_hours"] = round(st["raw_hours"], 2)
        st["kept_hours"] = round(st["kept_hours"], 2)
    (D.MANIFEST_DIR / "r3_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (D.MANIFEST_DIR / "R3_DOWNLOAD_DONE").write_text(summary["finished_at"] + "\n", encoding="utf-8")
    D.log(f"R3 download complete in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
