#!/usr/bin/env python3
"""
Round-3 preparation (CPU only, seconds):

  data/r3/label_queue.jsonl   every train-split podcast clip (round 1 + round 3 downloads), ordered so
                              that any prefix is balanced over shows; each row carries an episode
                              context prompt built from the RSS title/description.
  data/r3/bench_v2_clips.jsonl  ~1,200 clips from the four held-out test shows. Selection uses only
                              clip metadata (show, episode, duration, speech ratio) and a fixed seed,
                              never any model output.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path.home() / "danglish-asr"
POD = ROOT / "data/podcasts"
OUT = ROOT / "data/r3"
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\S+@\S+\.\S+)")
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
# keep Latin letters, digits and ordinary punctuation; emoji and other symbols confuse a decoder prompt
SYMBOL_RE = re.compile(r"[^\u0020-\u007E\u00A0-\u024F\u2010-\u2027\u2030-\u205E\u20AC]")


def sanitize(text: str) -> str:
    return WS_RE.sub(" ", SYMBOL_RE.sub(" ", text or "")).strip()
PROMO_RE = re.compile(r"(brug koden|rabatkode|sponsor|annonce|reklame|gave:|tilmeld dig|nyhedsbrev|følg os|"
                      r"find os|kontakt:|instagram|facebook|youtube|linkedin\.com|spotify|apple podcasts|"
                      r"hosted on|acast|privacy|se omnystudio|produceret af|musik:)", re.I)


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def clean_description(desc: str, max_words: int = 55) -> str:
    t = html.unescape(TAG_RE.sub(" ", desc or ""))
    t = SYMBOL_RE.sub(" ", URL_RE.sub(" ", t))
    sents = re.split(r"(?<=[.!?])\s+|\n+", t)
    keep = []
    for s in sents:
        s = WS_RE.sub(" ", s).strip()
        if len(s.split()) < 4 or PROMO_RE.search(s):
            continue
        keep.append(s)
        if sum(len(x.split()) for x in keep) >= max_words:
            break
    words = " ".join(keep).split()
    return " ".join(words[:max_words])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-per-show", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cat = json.load(open(POD / "rss_catalog.json"))
    ep_meta: dict[str, dict] = {}
    for s in cat["shows"]:
        for e in s.get("episodes") or []:
            ep_meta[e["episode_id"]] = {"show_name": s["show_name"], "title": e.get("title") or "",
                                        "description": e.get("description") or ""}

    def ctx_prompt(row: dict) -> str:
        m = ep_meta.get(row["episode_id"], {})
        title = WS_RE.sub(" ", m.get("title") or row.get("episode_title") or "").strip()
        show = (m.get("show_name") or row.get("show_name") or "").strip()
        desc = clean_description(m.get("description") or "")
        parts = [sanitize(p) for p in (show, title, desc) if sanitize(p)]
        return " ".join(p if p.endswith((".", "!", "?")) else p + "." for p in parts)

    # ---- label queue ------------------------------------------------------------------
    clips: dict[str, dict] = {}
    for name, origin in (("manifests/r3_train_clips.jsonl", "r3"), ("manifests/train_clips.jsonl", "r1")):
        for r in load(POD / name):
            if r.get("split") != "train" or r["clip_id"] in clips:
                continue
            clips[r["clip_id"]] = {
                "clip_id": r["clip_id"], "audio_path": r["audio_path"], "duration_s": r["duration_s"],
                "show_slug": r["show_slug"], "episode_id": r["episode_id"], "start_s": r["start_s"],
                "end_s": r["end_s"], "speech_ratio": r.get("speech_ratio"), "rms": r.get("rms"),
                "pub_date": r.get("pub_date"), "origin": origin, "ctx_prompt": ctx_prompt(r)}
    by_show: dict[str, list[dict]] = defaultdict(list)
    for r in clips.values():
        by_show[r["show_slug"]].append(r)
    blocks: dict[str, list[list[dict]]] = {}
    for show, rows in by_show.items():
        eps = defaultdict(list)
        for r in rows:
            eps[r["episode_id"]].append(r)
        order = sorted(eps, key=lambda e: (eps[e][0]["pub_date"] or "", e), reverse=True)
        seq = [r for e in order for r in sorted(eps[e], key=lambda x: x["start_s"])]
        blocks[show] = [seq[i:i + 64] for i in range(0, len(seq), 64)]
    queue: list[dict] = []
    rnd = 0
    while True:
        took = False
        for show in sorted(blocks):
            if rnd < len(blocks[show]):
                queue += blocks[show][rnd]
                took = True
        if not took:
            break
        rnd += 1
    # (the labelling queue itself is written by r3_units.py, which merges neighbouring clips)
    hrs = sum(r["duration_s"] for r in queue) / 3600
    print(f"label queue: {len(queue)} clips, {hrs:.1f} h, shows={len(by_show)}, "
          f"origin={dict(Counter(r['origin'] for r in queue))}")
    first = queue[:5000]
    print("  first 5000 clips per show:", dict(Counter(r["show_slug"] for r in first).most_common(25)))
    for r in random.Random(1).sample(queue, 4):
        print("  prompt example:", r["episode_id"], "|", r["ctx_prompt"][:330])
    pw = [len(r["ctx_prompt"].split()) for r in queue]
    print(f"  prompt words: mean={sum(pw)/len(pw):.0f} max={max(pw)} empty={sum(1 for x in pw if x == 0)}")

    # ---- benchmark v2 clip selection ----------------------------------------------------
    old_eval = {r["clip_id"] for r in load(ROOT / "data/eval/eval_real_podcast_danglish.jsonl")}
    test: dict[str, dict] = {}
    for name, origin in (("manifests/test_clips.jsonl", "r1"), ("manifests/r3_test_clips.jsonl", "r3")):
        for r in load(POD / name):
            if r.get("split") != "test" or r["clip_id"] in test:
                continue
            test[r["clip_id"]] = {**{k: r[k] for k in ("clip_id", "audio_path", "duration_s", "show_slug",
                                                        "episode_id", "start_s", "end_s")},
                                  "speech_ratio": r.get("speech_ratio"), "pub_date": r.get("pub_date"),
                                  "origin": origin, "in_old_eval": r["clip_id"] in old_eval,
                                  "ctx_prompt": ctx_prompt(r)}
    rng = random.Random(args.seed)
    by_show_ep: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in test.values():
        if 5.0 <= r["duration_s"] <= 25.0 and (r["speech_ratio"] or 0) >= 0.8:
            by_show_ep[r["show_slug"]][r["episode_id"]].append(r)
    chosen: list[dict] = []
    for show in sorted(by_show_ep):
        eps = by_show_ep[show]
        for e in eps:
            eps[e].sort(key=lambda x: x["clip_id"])
            rng.shuffle(eps[e])
        picked, i = [], 0
        ep_ids = sorted(eps)
        while len(picked) < args.bench_per_show and any(eps[e] for e in ep_ids):
            e = ep_ids[i % len(ep_ids)]
            if eps[e]:
                picked.append(eps[e].pop())
            i += 1
        chosen += picked
        print(f"bench v2: {show}: {len(picked)} clips from {len(ep_ids)} episodes "
              f"({sum(x['duration_s'] for x in picked)/3600:.2f} h)")
    chosen.sort(key=lambda r: (r["show_slug"], r["episode_id"], r["start_s"]))
    with open(OUT / "bench_v2_clips.jsonl", "w", encoding="utf-8") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"bench v2 total: {len(chosen)} clips, {sum(r['duration_s'] for r in chosen)/3600:.2f} h, "
          f"in_old_eval={sum(r['in_old_eval'] for r in chosen)}, origin={dict(Counter(r['origin'] for r in chosen))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
