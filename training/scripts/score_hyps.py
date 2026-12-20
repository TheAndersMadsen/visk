#!/usr/bin/env python3
"""
Score ASR hypotheses against reference manifests with the public Danish leaderboard
normaliser (numbers, fillers, joined spellings), a thin Danglish layer on top, and
bootstrap confidence intervals.

  score_hyps.py --ref fleurs_da=eval_fleurs_da.jsonl --ref danglish=eval_real.jsonl \
                --hyp-root dev_eval            # dev_eval/<system>/<set>.jsonl
                [--baseline <system>] [--out report]

Reference rows: clip_id, text (or reference_text), optional english_terms, bucket/category.
Hypothesis rows: clip_id, text.
Run with the leaderboard overlay venv (it has num2words / text2num).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from danish_asr_leaderboard.metrics import per_utterance_counts
from danish_asr_leaderboard.normalizer import normalise

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
# Danglish layer: spelling/spacing variants of English loans that are the same spoken
# words. Applied identically to references and to every system's output.
_JOIN = {
    "chat gpt": "chatgpt", "chat gbt": "chatgpt", "open ai": "openai", "linked in": "linkedin",
    "you tube": "youtube", "git hub": "github", "git lab": "gitlab", "e mail": "email",
    "e mails": "emails", "set up": "setup", "start up": "startup", "start ups": "startups",
    "work flow": "workflow", "work flows": "workflows", "feed back": "feedback", "web site": "website",
    "back end": "backend", "front end": "frontend", "open source": "opensource", "data base": "database",
    "use case": "usecase", "use cases": "usecases", "pod cast": "podcast", "on boarding": "onboarding",
    "side note": "sidenote", "road map": "roadmap", "break down": "breakdown", "work shop": "workshop",
    "soft ware": "software", "hard ware": "hardware", "mind set": "mindset", "dead line": "deadline",
    "code base": "codebase", "kode base": "kodebase", "full stack": "fullstack", "dev ops": "devops",
    "ok": "okay", "o k": "okay", "a i": "ai",
}
_JOIN_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _JOIN), key=len, reverse=True)) + r")\b")
_APOS_RE = re.compile(r"(?<=\w)['’](?=\w)")


def norm_da(text: str) -> str:
    return normalise(text or "")


_NUM_THOUSAND_RE = re.compile(r"\b(\d{1,3})\s+tusinde?\b", re.I)    # "25 tusind"  -> "25.000"
_NUM_SPACED_RE = re.compile(r"\b(\d{1,3})\s(\d{3})\b(?![.,]?\d)")   # "25 000"     -> "25.000"


def norm_danglish(text: str) -> str:
    # The leaderboard normaliser spells "25.000", "25 tusind" and "25 000" three different ways.
    s = _NUM_THOUSAND_RE.sub(lambda m: m.group(1) + ".000", text or "")
    s = _NUM_SPACED_RE.sub(r"\1.\2", s)
    s = normalise(s)
    s = _APOS_RE.sub("", s)                  # ai'en / aien, setup'et / setupet
    s = _JOIN_RE.sub(lambda m: _JOIN[m.group(1)], s)
    return re.sub(r"\s+", " ", s).strip()


_EN_NORM = None


def norm_en(text: str) -> str:
    global _EN_NORM
    if _EN_NORM is None:
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        spell = {}
        for cand in (Path.home() / "danglish-asr/research/duo_code/normalizer.json",):
            if cand.exists():
                spell = json.loads(cand.read_text())
        _EN_NORM = EnglishTextNormalizer(spell)
    return _EN_NORM(text or "")


NORMS = {"da": norm_da, "danglish": norm_danglish, "en": norm_en}

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def term_hits(hyp_norm: str, terms: list[str], norm) -> tuple[int, int]:
    """English-term preservation: how many reference terms appear in the hypothesis."""
    hyp_tokens = hyp_norm.split()
    padded = " " + " ".join(hyp_tokens) + " "
    tot = hit = 0
    for t in terms:
        tn = norm(t)
        if not tn:
            continue
        tot += 1
        if " " + tn + " " in padded:
            hit += 1
    return hit, tot


_LOOP_RE = re.compile(r"\b(\w+(?: \w+){0,3})(?: \1){3,}\b")


def is_loop(hyp_norm: str) -> bool:
    return bool(_LOOP_RE.search(hyp_norm))


def bootstrap_ci(edits, units, n=1000, seed=7):
    rng = random.Random(seed)
    idx = range(len(edits))
    vals = []
    for _ in range(n):
        se = su = 0
        for _i in idx:
            j = rng.randrange(len(edits))
            se += edits[j]; su += units[j]
        vals.append(100.0 * se / max(su, 1))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def paired_bootstrap(ea, eb, units, n=2000, seed=11):
    """P(system A has lower WER than B) and the 95% CI of WER_A - WER_B, resampling clips."""
    rng = random.Random(seed)
    m = len(units)
    wins, deltas = 0, []
    for _ in range(n):
        sa = sb = su = 0
        for _i in range(m):
            j = rng.randrange(m)
            sa += ea[j]; sb += eb[j]; su += units[j]
        d = 100.0 * (sa - sb) / max(su, 1)
        deltas.append(d)
        wins += d < 0
    deltas.sort()
    return wins / n, deltas[int(0.025 * n)], deltas[int(0.975 * n) - 1]


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", action="append", required=True, help="set=manifest.jsonl[@norm] (norm: da|danglish|en)")
    ap.add_argument("--hyp-root", required=True, help="directory with <system>/<set>.jsonl")
    ap.add_argument("--systems", default="", help="comma-separated subset/order of systems")
    ap.add_argument("--baseline", default="", help="system for paired significance tests")
    ap.add_argument("--slice-key", default="", help="reference field to slice by (e.g. bucket, show_slug)")
    ap.add_argument("--out", default="", help="write <out>.json and <out>.md")
    ap.add_argument("--no-ci", action="store_true")
    args = ap.parse_args()

    root = Path(args.hyp_root)
    systems = [s for s in args.systems.split(",") if s] or sorted(p.name for p in root.iterdir() if p.is_dir())
    report = {"sets": {}, "systems": systems}
    lines = []
    for spec in args.ref:
        name, rest = spec.split("=", 1)
        path, _, norm_name = rest.partition("@")
        refs = load_jsonl(path)
        if not norm_name:
            langs = {(r.get("language") or r.get("dominant_lang") or "") for r in refs}
            norm_name = "en" if langs == {"en"} else "danglish"
        norm = NORMS[norm_name]
        ref_by = {r["clip_id"]: r for r in refs}
        ref_norm = {cid: norm(r.get("text") or r.get("reference_text") or "") for cid, r in ref_by.items()}
        per_sys = {}
        for sysname in systems:
            hp = root / sysname / f"{name}.jsonl"
            if not hp.exists():
                continue
            hyp_by = {h["clip_id"]: h.get("text") or "" for h in load_jsonl(hp)}
            ids = [cid for cid in ref_by if cid in hyp_by and ref_norm[cid].strip()]
            hn = {cid: norm(hyp_by[cid]) for cid in ids}
            ew, uw = per_utterance_counts([ref_norm[c] for c in ids], [hn[c] for c in ids], unit="word")
            ec, uc = per_utterance_counts([ref_norm[c] for c in ids], [hn[c] for c in ids], unit="char")
            hit = tot = 0
            for cid in ids:
                terms = ref_by[cid].get("english_terms") or []
                h, t = term_hits(hn[cid], terms, norm)
                hit += h; tot += t
            rec = {
                "n": len(ids), "missing": len(ref_by) - len(ids),
                "wer": round(100.0 * sum(ew) / max(sum(uw), 1), 2),
                "cer": round(100.0 * sum(ec) / max(sum(uc), 1), 2),
                "etpr": round(100.0 * hit / tot, 1) if tot else None, "terms": tot,
                "loops": sum(is_loop(hn[c]) for c in ids),
                "empty": sum(1 for c in ids if not hn[c].strip()),
                "exact": round(100.0 * sum(1 for e in ew if e == 0) / max(len(ew), 1), 1),
                "_ids": ids, "_ew": ew, "_uw": uw,
            }
            if not args.no_ci:
                lo, hi = bootstrap_ci(ew, uw)
                rec["wer_ci95"] = [round(lo, 2), round(hi, 2)]
            if args.slice_key:
                sl = defaultdict(lambda: [0, 0, 0])
                for cid, e, u in zip(ids, ew, uw):
                    k = str(ref_by[cid].get(args.slice_key))
                    sl[k][0] += e; sl[k][1] += u; sl[k][2] += 1
                rec["slices"] = {k: {"n": v[2], "wer": round(100.0 * v[0] / max(v[1], 1), 2)} for k, v in sorted(sl.items())}
            per_sys[sysname] = rec
        base = per_sys.get(args.baseline)
        if base:
            pos = {c: i for i, c in enumerate(base["_ids"])}
            for sysname, rec in per_sys.items():
                if sysname == args.baseline:
                    continue
                common = [c for c in rec["_ids"] if c in pos]
                ia = {c: i for i, c in enumerate(rec["_ids"])}
                ea = [rec["_ew"][ia[c]] for c in common]
                eb = [base["_ew"][pos[c]] for c in common]
                un = [base["_uw"][pos[c]] for c in common]
                p, lo, hi = paired_bootstrap(ea, eb, un)
                rec["vs_baseline"] = {"p_better": round(p, 3), "delta_ci95": [round(lo, 2), round(hi, 2)], "n": len(common)}
        lines.append(f"\n### {name}  (n={len(ref_by)}, normaliser={norm_name})\n")
        hdr = "| system | n | WER | 95% CI | CER | ETPR | exact | loops |" + (" vs baseline |" if base else "")
        lines.append(hdr)
        lines.append("|" + "---|" * (hdr.count("|") - 1))
        for sysname in sorted(per_sys, key=lambda s: per_sys[s]["wer"]):
            r = per_sys[sysname]
            ci = f"{r['wer_ci95'][0]:.2f}–{r['wer_ci95'][1]:.2f}" if "wer_ci95" in r else ""
            et = f"{r['etpr']:.1f}" if r["etpr"] is not None else "–"
            row = f"| {sysname} | {r['n']} | {r['wer']:.2f} | {ci} | {r['cer']:.2f} | {et} | {r['exact']:.1f} | {r['loops']} |"
            if base:
                vb = r.get("vs_baseline")
                row += (f" Δ {vb['delta_ci95'][0]:+.2f}..{vb['delta_ci95'][1]:+.2f}, P(better)={vb['p_better']:.2f} |" if vb else " (baseline) |")
            lines.append(row)
            if args.slice_key and r.get("slices"):
                lines.append("|   ↳ " + ", ".join(f"{k}: {v['wer']:.1f} (n={v['n']})" for k, v in r["slices"].items()) + " |")
        report["sets"][name] = {s: {k: v for k, v in r.items() if not k.startswith("_")} for s, r in per_sys.items()}
    md = "\n".join(lines)
    print(md)
    if args.out:
        Path(args.out + ".json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
        Path(args.out + ".md").write_text(md + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
