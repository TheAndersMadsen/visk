#!/usr/bin/env python3
"""
Round-3 training manifest assembler (CPU, text only).

Sources
  podcast   ensemble-labelled train-split podcast clips (label JSONL from ensemble_asr.py joined
            with data/r3/label_queue.jsonl). Labels are cleaned (fillers, term canonicalisation),
            screened (repetition, rate, script, compression) and the least confident share is
            dropped. Clips keep their episode order so the trainer can pack neighbours.
  danish    data/r3/danish_supervised.jsonl (human references: CoRal conversation / read-aloud,
            FTSpeech, NST).
  legacy    rows of the earlier rounds that are not covered above: other human Danish
            (VoxPopuli, Nota), English, synthetic Danglish, stitched real-voice Danglish, silence.

Guards
  * no clip id that occurs in any validation or evaluation manifest,
  * no Danish row whose normalised text (>= 5 words) equals an Open Danish ASR Leaderboard
    test reference,
  * podcast clips only from train-split shows (the queue contains nothing else).

Output rows (train_whisper_r3.py): clip_id, audio_path, duration_s, text, lang, bucket, source,
group, order, start_s, end_s, keep_order, weight, p_flip, is_silence, english_terms.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path.home() / "danglish-asr"
sys.path.insert(0, str(ROOT / "scripts"))
import r3_text as X  # noqa: E402

EVAL_GLOBS = ["data/merged/val_final.jsonl", "data/merged/val_eval_subset.jsonl", "data/eval/*.jsonl",
              "data/hf_danish/val_da*.jsonl", "data/hf_english/val_en*.jsonl", "data/r3/bench_v2_clips.jsonl",
              "data/podcasts/manifests/test_clips.jsonl", "data/podcasts/manifests/val_clips.jsonl",
              "data/podcasts/manifests/r3_test_clips.jsonl", "data/podcasts/manifests/r3_val_clips.jsonl"]
P_FLIP = {"podcast_danglish": 0.25, "synth_danglish": 0.25, "stitched_real_danglish": 0.5,
          "podcast_da": 0.10, "pure_da": 0.10, "pure_en": 0.15, "silence_grounding": 0.5}


def load(p) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--podcast-labels", nargs="*", default=[], help="ensemble label JSONL files (later files win)")
    ap.add_argument("--queue", default=str(ROOT / "data/r3/label_queue.jsonl"))
    ap.add_argument("--danish", default=str(ROOT / "data/r3/danish_supervised.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/r3/train_r3.jsonl"))
    ap.add_argument("--drop-frac", type=float, default=0.10, help="least-confident share of podcast labels to drop")
    ap.add_argument("--min-score", type=float, default=None, help="absolute score floor (overrides --drop-frac)")
    ap.add_argument("--w-english", type=float, default=2.5)   # 1.5 until 2026-12-19: ~5% English once 350 h of podcasts join
    ap.add_argument("--w-synth", type=float, default=1.0)
    ap.add_argument("--w-read-aloud", type=float, default=0.7)
    ap.add_argument("--w-ftspeech", type=float, default=0.7)
    ap.add_argument("--max-podcast-hours", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    stats: Counter = Counter()
    rule_hits: Counter = Counter()
    from danish_asr_leaderboard.normalizer import normalise
    import pyarrow.parquet as pq
    refs = pq.read_table(ROOT / "research/lb_published_outputs/outputs/danish-foundation-models__edda-v0__2-duo.parquet",
                         columns=["reference"]).to_pandas()["reference"]
    test_refs = {n for n in (normalise(r or "") for r in refs) if len(n.split()) >= 5}

    held_out: set[str] = set()
    for g in EVAL_GLOBS:
        for p in glob.glob(str(ROOT / g)):
            for r in load(p):
                held_out.add(str(r.get("clip_id")))
                for c in r.get("source_clip_ids") or []:
                    held_out.add(str(c))
    print(f"held-out clip ids: {len(held_out)} | leaderboard test references guarded: {len(test_refs)}", flush=True)

    rows: dict[str, dict] = {}

    def add(row: dict) -> bool:
        cid = row["clip_id"]
        if cid in held_out:
            stats["skip_held_out_id"] += 1
            return False
        if cid in rows:
            stats["skip_duplicate_id"] += 1
            return False
        if not os.path.exists(row["audio_path"]):
            stats["skip_missing_audio"] += 1
            return False
        if row["lang"] == "da" and not row["is_silence"] and row["bucket"] == "pure_da":
            n = normalise(row["text"])
            if len(n.split()) >= 5 and n in test_refs:
                stats["skip_equals_leaderboard_test_reference"] += 1
                return False
        row.setdefault("p_flip", P_FLIP.get(row["bucket"], 0.0))
        rows[cid] = row
        return True

    # ---- 1. podcast (ensemble labels) -----------------------------------------------------
    if args.podcast_labels:
        import fuse_and_filter_danglish as F
        queue = {r["clip_id"]: r for r in load(args.queue)}
        labels: dict[str, dict] = {}
        for p in args.podcast_labels:
            for r in load(p):
                labels[r["clip_id"]] = r
        cand = []
        for cid, lab in labels.items():
            q = queue.get(cid)
            if q is None:
                stats["podcast_label_without_queue_row"] += 1
                continue
            if lab.get("trunc"):                       # decoder hit the token cap: the text is cut off
                stats["podcast_drop_truncated"] += 1
                continue
            text = X.clean_label(lab.get("text") or "", rule_hits)
            why = X.label_problem(text, float(q["duration_s"])) or F.check_text_quality(text, float(q["duration_s"]))
            if why:
                stats["podcast_drop_" + why.split(":")[0].split("(")[0]] += 1
                continue
            cand.append((cid, q, text, lab.get("score")))
        scored = sorted(s for _, _, _, s in cand if s is not None)
        thr = args.min_score
        if thr is None and scored and args.drop_frac > 0:
            thr = scored[int(len(scored) * args.drop_frac)]
        print(f"podcast labels: {len(labels)} | pass text screens: {len(cand)} | score threshold: {thr}", flush=True)
        kept_h = 0.0
        for cid, q, text, score in cand:
            if thr is not None and score is not None and score < thr:
                stats["podcast_drop_low_score"] += 1
                continue
            if args.max_podcast_hours and kept_h >= args.max_podcast_hours:
                stats["podcast_drop_over_hour_cap"] += 1
                continue
            dg = F.score_danglish([text])
            bucket = "podcast_danglish" if dg["is_likely_danglish"] else "podcast_da"
            if add({"clip_id": cid, "audio_path": q["audio_path"], "duration_s": float(q["duration_s"]),
                    "text": text, "lang": "da", "bucket": bucket, "source": "podcast_" + q["origin"],
                    "group": q["episode_id"], "order": float(q["start_s"]), "start_s": float(q["start_s"]),
                    "end_s": float(q["end_s"]), "keep_order": True, "weight": 1.0, "is_silence": False,
                    "english_terms": dg["en_terms_detected"], "label_score": score, "show_slug": q["show_slug"]}):
                kept_h += float(q["duration_s"]) / 3600

    # ---- 2. human-referenced Danish ---------------------------------------------------------
    for r in load(args.danish):
        text = X.clean_label(r["text"], rule_hits)
        if not text:
            stats["danish_empty_after_clean"] += 1
            continue
        w = {"coral_read_aloud": args.w_read_aloud, "ftspeech": args.w_ftspeech}.get(r["source"], 1.0)
        add({"clip_id": r["clip_id"], "audio_path": r["audio_path"], "duration_s": float(r["duration_s"]),
             "text": text, "lang": "da", "bucket": "pure_da", "source": r["source"],
             "group": f"{r['source']}:{int(r['shard']):05d}", "order": float(r["src_row"]), "start_s": None,
             "end_s": None, "keep_order": False, "weight": w, "is_silence": False, "english_terms": [],
             "label_tier": r.get("label_tier")})

    # ---- 3. legacy rows -----------------------------------------------------------------------
    legacy = load(ROOT / "data/merged/train_final.jsonl") + load(ROOT / "data/merged/train_r2.jsonl")
    ctx_prompts: dict[str, Counter] = {"da": Counter(), "en": Counter()}
    for r in legacy:
        if r.get("prompt_mode") == "context_prompt" and r.get("prompt_text"):
            ctx_prompts.get(str(r.get("whisper_lang")), Counter())[r["prompt_text"].strip()] += 1
        b = str(r.get("bucket"))
        if b in ("podcast_danglish", "podcast_da"):
            continue                       # podcast clips are relabelled in section 1
        sil = bool(r.get("is_silence")) or b == "silence_grounding"
        text = "" if sil else X.clean_label(r.get("text") or "", rule_hits)
        if not sil and not text:
            stats["legacy_empty_after_clean"] += 1
            continue
        src = str(r.get("source"))
        if b == "pure_en":
            lang, w, group = "en", args.w_english, f"pure_en:{src}"
        elif b == "pure_da":
            lang, w, group = "da", 1.0, f"legacy_da:{src}"
        elif b == "synth_danglish":
            lang, w, group = "da", args.w_synth, f"synth:{src}"
        elif b == "stitched_real_danglish":
            lang, w, group = "da", 1.0, "stitched"
        elif sil:
            lang, w, group = "da", 1.0, "silence"
        else:
            stats[f"legacy_skip_bucket_{b}"] += 1
            continue
        add({"clip_id": r["clip_id"], "audio_path": r["audio_path"], "duration_s": float(r["duration_s"]),
             "text": text, "lang": lang, "bucket": "silence_grounding" if sil else b, "source": src,
             "group": group, "order": 0.0, "start_s": None, "end_s": None, "keep_order": False,
             "weight": w, "is_silence": sil, "english_terms": list(r.get("english_terms") or [])})

    # English clips that are on disk but were never used (more English keeps English strong).
    en_extra = ROOT / "data/hf_english/train_en_punct.jsonl"
    if en_extra.exists():
        for r in load(en_extra):
            text = X.clean_label(r.get("text") or "", rule_hits)
            if not text or X.label_problem(text, float(r["duration_s"])):
                stats["english_extra_drop"] += 1
                continue
            if add({"clip_id": r["clip_id"], "audio_path": r["audio_path"], "duration_s": float(r["duration_s"]),
                    "text": text, "lang": "en", "bucket": "pure_en", "source": str(r.get("source")),
                    "group": f"pure_en:{r.get('source')}", "order": 0.0, "start_s": None, "end_s": None,
                    "keep_order": False, "weight": args.w_english, "is_silence": False, "english_terms": []}):
                stats["english_extra_added"] += 1

    # ---- write ----------------------------------------------------------------------------------
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows.values(), key=lambda r: (r["group"], r["order"], r["clip_id"]))
    tmp = out.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    pool = {lang: [t for t, _ in c.most_common()] for lang, c in ctx_prompts.items()}
    (out.parent / "context_prompts.json").write_text(json.dumps(pool, ensure_ascii=False, indent=1))

    hours, eff, n = defaultdict(float), defaultdict(float), Counter()
    for r in ordered:
        k = f"{r['bucket']}/{r['source']}"
        hours[k] += r["duration_s"] / 3600
        eff[r["bucket"]] += r["duration_s"] / 3600 * r["weight"]
        n[k] += 1
    tot_eff = sum(eff.values())
    summary = {"rows": len(ordered), "hours": round(sum(hours.values()), 2),
               "effective_hours_per_epoch": round(tot_eff, 2),
               "epoch_mix": {b: f"{h:.1f}h ({100*h/max(tot_eff,1e-9):.1f}%)" for b, h in sorted(eff.items(), key=lambda x: -x[1])},
               "by_bucket_source": {k: {"clips": n[k], "hours": round(h, 2)} for k, h in sorted(hours.items())},
               "stats": dict(stats), "term_rule_hits": dict(rule_hits.most_common()),
               "context_prompts": {k: len(v) for k, v in pool.items()}, "manifest": str(out)}
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    rng = random.Random(args.seed)
    for b in sorted({r["bucket"] for r in ordered}):
        ex = [r for r in ordered if r["bucket"] == b and not r["is_silence"]]
        for r in rng.sample(ex, min(3, len(ex))):
            print(f"  [{b}/{r['source']}] {r['text'][:170]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
