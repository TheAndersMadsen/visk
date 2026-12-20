#!/usr/bin/env python3
"""
Round-3 labelling units.

Whisper encodes a fixed 30 s window, so a 15 s clip costs as much to label and to train on as a
28 s one. Neighbouring VAD clips of an episode (the pause between them is a fraction of a
second) are therefore merged into units of at most 28.5 s; clips that have no neighbour that
fits stay as they are. Unit boundaries are always VAD pause boundaries.

Writes data/r3/label_queue.jsonl (one row per unit, ordered so that any prefix is balanced over
shows) and the merged WAVs under data/r3/units/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path.home() / "danglish-asr"
POD = ROOT / "data/podcasts"
OUT = ROOT / "data/r3"
SR = 16_000
sys.path.insert(0, str(ROOT / "scripts"))


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_unit(job: tuple[str, list[str], list[float]]) -> tuple[str, float]:
    path, parts, gaps = job
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path, sf.info(path).duration
    chunks = []
    for n, p in enumerate(parts):
        a, sr = sf.read(p, dtype="float32")
        assert sr == SR and a.ndim == 1, (p, sr, a.shape)
        if n:
            chunks.append(np.zeros(int(round(gaps[n - 1] * SR)), dtype=np.float32))
        chunks.append(a)
    wav = np.concatenate(chunks)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}.wav"
    sf.write(tmp, wav, SR, subtype="PCM_16", format="WAV")
    os.replace(tmp, path)
    return path, len(wav) / SR


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-s", type=float, default=28.5)
    ap.add_argument("--max-gap-s", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--block", type=int, default=48, help="units per show per round in the queue order")
    args = ap.parse_args()
    import r3_prepare as P

    cat = json.load(open(POD / "rss_catalog.json"))
    ep_meta = {e["episode_id"]: {"show_name": s["show_name"], "title": e.get("title") or "",
                                 "description": e.get("description") or ""}
               for s in cat["shows"] for e in s.get("episodes") or []}

    def ctx_prompt(row: dict) -> str:
        m = ep_meta.get(row["episode_id"], {})
        parts = [(m.get("show_name") or row.get("show_name") or "").strip(),
                 P.WS_RE.sub(" ", m.get("title") or row.get("episode_title") or "").strip(),
                 P.clean_description(m.get("description") or "")]
        parts = [P.sanitize(p) for p in parts if P.sanitize(p)]
        return " ".join(p if p.endswith((".", "!", "?")) else p + "." for p in parts)

    clips: dict[str, dict] = {}
    for name, origin in (("manifests/r3_train_clips.jsonl", "r3"), ("manifests/train_clips.jsonl", "r1")):
        for r in load(POD / name):
            if r.get("split") == "train" and r["clip_id"] not in clips:
                clips[r["clip_id"]] = {**r, "origin": origin}
    eps: dict[str, list[dict]] = defaultdict(list)
    for r in clips.values():
        eps[r["episode_id"]].append(r)

    units, jobs = [], []
    for e in sorted(eps):
        rs = sorted(eps[e], key=lambda r: r["start_s"])
        prompt = ctx_prompt(rs[0])
        k = 0
        while k < len(rs):
            members, gaps, tot = [rs[k]], [], float(rs[k]["duration_s"])
            while k + len(members) < len(rs):
                nxt, prev = rs[k + len(members)], members[-1]
                gap = float(nxt["start_s"]) - float(prev["end_s"])
                if gap < -0.05 or gap > args.max_gap_s:
                    break
                gap = min(max(gap, 0.05), 1.0)
                if tot + gap + float(nxt["duration_s"]) > args.cap_s:
                    break
                members.append(nxt); gaps.append(gap); tot += gap + float(nxt["duration_s"])
            first = members[0]
            if len(members) == 1:
                uid, path = first["clip_id"], first["audio_path"]
            else:
                uid = f"{e}__u{int(round(first['start_s'] * 1000)):08d}"
                path = str(OUT / "units" / first["show_slug"] / f"{uid}.wav")
                jobs.append((path, [m["audio_path"] for m in members], gaps))
            units.append({"clip_id": uid, "audio_path": path, "duration_s": round(tot, 3),
                          "show_slug": first["show_slug"], "episode_id": e, "start_s": first["start_s"],
                          "end_s": members[-1]["end_s"], "n_clips": len(members),
                          "clip_ids": [m["clip_id"] for m in members], "gaps": [round(g, 3) for g in gaps],
                          "speech_ratio": round(float(np.mean([m.get("speech_ratio") or 0 for m in members])), 3),
                          "pub_date": first.get("pub_date"), "origin": first["origin"], "ctx_prompt": prompt})
            k += len(members)

    print(f"clips={len(clips)} -> units={len(units)} (merged={len(jobs)}), writing merged WAVs with "
          f"{args.workers} workers", flush=True)
    durs: dict[str, float] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n, (path, d) in enumerate(ex.map(write_unit, jobs, chunksize=64), 1):
            durs[path] = d
            if n % 4000 == 0:
                print(f"  wrote {n}/{len(jobs)}", flush=True)
    bad = 0
    for u in units:
        if u["n_clips"] > 1:
            d = durs[u["audio_path"]]
            if abs(d - u["duration_s"]) > 0.05:
                bad += 1
            u["duration_s"] = round(d, 3)
    assert bad == 0, f"{bad} merged units differ in duration from their parts"
    assert max(u["duration_s"] for u in units) <= 30.0

    by_show: dict[str, list[dict]] = defaultdict(list)
    for u in units:
        by_show[u["show_slug"]].append(u)
    blocks = {}
    for show, us in by_show.items():
        us.sort(key=lambda u: (u["pub_date"] or "", u["episode_id"]), reverse=True)
        # newest episode first, chronological inside an episode
        seq, cur = [], []
        for u in us:
            if cur and cur[0]["episode_id"] != u["episode_id"]:
                seq += sorted(cur, key=lambda x: x["start_s"]); cur = []
            cur.append(u)
        seq += sorted(cur, key=lambda x: x["start_s"])
        blocks[show] = [seq[i:i + args.block] for i in range(0, len(seq), args.block)]
    queue, rnd = [], 0
    while any(rnd < len(b) for b in blocks.values()):
        for show in sorted(blocks):
            if rnd < len(blocks[show]):
                queue += blocks[show][rnd]
        rnd += 1
    assert len(queue) == len(units) and len({u["clip_id"] for u in queue}) == len(queue)
    with open(OUT / "label_queue.jsonl", "w", encoding="utf-8") as f:
        for u in queue:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    d = sorted(u["duration_s"] for u in queue)
    hrs = sum(d) / 3600
    summ = {"units": len(queue), "hours": round(hrs, 2), "mean_s": round(hrs * 3600 / len(queue), 2),
            "merged_units": len(jobs), "clips": len(clips),
            "n_clips_per_unit": dict(sorted(Counter(u["n_clips"] for u in queue).items())),
            "duration_pct": {p: round(d[int(len(d) * p / 100)], 1) for p in (5, 25, 50, 75, 95)},
            "origin": dict(Counter(u["origin"] for u in queue)),
            "first_3000_per_show": dict(Counter(u["show_slug"] for u in queue[:3000]))}
    (OUT / "label_queue.summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
