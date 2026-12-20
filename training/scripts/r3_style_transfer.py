#!/usr/bin/env python3
"""
Give human-referenced Danish labels the punctuation, casing and number formatting of an
acoustic model, without changing a single word of the human reference.

The human corpora (CoRal, FTSpeech, NST) come unpunctuated (FTSpeech also lower-cased). A
text-only punctuation model reproduces Whisper-style punctuation only moderately on spontaneous
speech, and it cannot restore proper-noun casing. Here the reference words are aligned with the
transcript of our own Whisper model for the same clip:

  * where a reference word and a hypothesis word are the same word after leaderboard
    normalisation, the hypothesis' surface form is used (casing, digits, accents) together with
    its trailing punctuation;
  * everywhere else the reference words are kept as they are, and the punctuation that closes
    the disagreeing hypothesis span is attached to the last reference word of that span.

The result is verified: after normalisation it must equal the reference exactly, otherwise (or
when too few words align) the earlier text-model label is kept.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path.home() / "danglish-asr"
sys.path.insert(0, str(ROOT / "scripts"))
from danish_asr_leaderboard.normalizer import normalise  # noqa: E402
import r3_text as X  # noqa: E402

TRAIL_RE = re.compile(r"[.,?!;:\"”»)]+$")
LEAD_RE = re.compile(r"^[\"“«(]+")
SENT_END = (".", "?", "!")
# a full stop after these is an abbreviation or an ordinal, not the end of a sentence
ABBREV = {"hr", "fru", "frk", "ca", "kl", "nr", "bl.a", "f.eks", "dvs", "osv", "evt", "inkl", "ekskl", "mht",
          "pga", "jf", "stk", "pct", "mio", "mia", "kr", "tlf", "mr", "mrs", "ms", "dr", "st", "vs", "etc",
          "e.g", "i.e", "o.l", "m.m", "m.fl", "o.s.v", "bl", "f", "d", "s", "t", "m", "o", "feks", "maks", "min"}


def ends_sentence(core: str, punct: str) -> bool:
    if punct in ("?", "!"):
        return True
    return punct == "." and core.lower().rstrip(".") not in ABBREV and not core.replace(",", "").isdigit()
_cache: dict[str, str] = {}


def key(w: str) -> str:
    k = _cache.get(w)
    if k is None:
        k = _cache[w] = normalise(w)
    return k


def split_tok(tok: str) -> tuple[str, str]:
    """(core, trailing sentence punctuation) of one whitespace token."""
    m = TRAIL_RE.search(tok)
    trail = m.group(0) if m else ""
    core = LEAD_RE.sub("", tok[: len(tok) - len(trail)] if trail else tok)
    # keep only real sentence punctuation; quotes / brackets are dropped
    trail = "".join(c for c in trail if c in ".,?!")
    if len(trail) > 1:
        trail = "?" if "?" in trail else ("!" if "!" in trail else ("." if "." in trail else ","))
    return core, trail


def transfer(ref_text: str, hyp_text: str) -> tuple[str, float]:
    out, ratios = transfer_many([ref_text], hyp_text)
    return out[0], ratios[0]


def transfer_many(ref_texts: list[str], hyp_text: str) -> tuple[list[str], list[float]]:
    """Several consecutive references (the clips of one decoded window) against one hypothesis.
    Returns one styled text and one alignment ratio per reference."""
    ref, owner = [], []
    for n, rt in enumerate(ref_texts):
        for t in rt.split():
            w = split_tok(t)[0]
            if w:
                ref.append(w); owner.append(n)
    hyp = [(c, p) for c, p in (split_tok(t) for t in hyp_text.split()) if c]
    if not ref:
        return [""] * len(ref_texts), [0.0] * len(ref_texts)
    rk, hk = [key(w) for w in ref], [key(c) for c, _ in hyp]
    out: list[list[str]] = []          # [word, punct]; exactly one entry per reference word
    eq = [0] * len(ref_texts)
    sm = difflib.SequenceMatcher(a=rk, b=hk, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                if rk[i]:
                    out.append([hyp[j][0], hyp[j][1]]); eq[owner[i]] += 1
                else:                   # word that normalises to nothing: keep the reference form
                    out.append([ref[i], ""])
        elif op in ("replace", "delete"):
            for n, i in enumerate(range(i1, i2)):
                w = ref[i]
                if op == "replace" and (i2 - i1) == (j2 - j1):
                    h = hyp[j1 + n][0]      # same position, similar word, model wrote a capital: a name
                    if (h[:1].isupper() and w[:1].islower() and (j1 + n) > 0
                            and not ends_sentence(*hyp[j1 + n - 1])
                            and difflib.SequenceMatcher(a=w.lower(), b=h.lower()).ratio() >= 0.6):
                        w = w[:1].upper() + w[1:]
                out.append([w, ""])
            if op == "replace" and hyp[j2 - 1][1]:
                out[-1][1] = hyp[j2 - 1][1]
        elif op == "insert" and out:
            # words only the model heard: keep a sentence end they carry, never a new comma
            ends = [p for _, p in hyp[j1:j2] if p in SENT_END]
            if ends and (j2 == len(hyp) or out[-1][1] in ("", ",")):
                out[-1][1] = ends[-1]
    # sentence casing: capital after a sentence end and at the start; lower-case a function
    # word that the reference capitalised only because it opened the reference line
    assert len(out) == len(ref), (len(out), len(ref))
    texts: list[list[str]] = [[] for _ in ref_texts]
    cap, prev_owner = True, -1
    for (w, p), n in zip(out, owner):
        if n != prev_owner:              # every clip is its own utterance: capital at the start,
            cap, prev_owner = True, n    # and a comma never ends the clip before it
            for m in range(n):
                if texts[m] and texts[m][-1].endswith(","):
                    texts[m][-1] = texts[m][-1][:-1]
        if cap and w[:1].islower():
            w = w[:1].upper() + w[1:]
        texts[n].append(w + p)
        cap = ends_sentence(w, p)
    if texts[-1] and texts[-1][-1].endswith(","):
        texts[-1][-1] = texts[-1][-1][:-1]
    counts = Counter(owner)
    return [" ".join(t) for t in texts], [eq[n] / max(counts.get(n, 0), 1) for n in range(len(ref_texts))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="+", default=[str(ROOT / "data/r3/danish_supervised.jsonl")])
    ap.add_argument("--hyps", nargs="+", required=True, help="JSONL with clip_id, text (acoustic model output)")
    ap.add_argument("--out", default=str(ROOT / "data/r3/danish_supervised_styled.jsonl"))
    ap.add_argument("--min-align", type=float, default=0.6)
    ap.add_argument("--min-align-unverified", type=float, default=0.7,
                    help="rows of tier 'unverified' (no corpus-side check of reference vs audio) are kept only "
                         "when our own decode matches the reference at least this well")
    ap.add_argument("--windows", default="", help="JSONL of decoded windows: clip_id (window id), clip_ids [...]")
    ap.add_argument("--require-hyp-sources", nargs="*", default=["ftspeech"],
                    help="sources whose references carry no casing: rows that cannot be styled are dropped")
    ap.add_argument("--drop-sources", nargs="*", default=["nst_da"])
    args = ap.parse_args()

    import r3_build_danish as B
    hyps: dict[str, str] = {}
    for p in args.hyps:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                hyps[r["clip_id"]] = r.get("text") or ""
    stats: Counter = Counter()
    ratios = []
    out_rows = []

    def clean_ref(raw: str) -> str:
        t = X.tidy(B.strip_fillers(B.drop_inner_punct(raw)))
        return X.WS_RE.sub(" ", X.FILLER_RE.sub(" ", t)).strip()

    rows = [json.loads(l) for p in args.refs for l in open(p, encoding="utf-8") if l.strip()]
    assert len({r["clip_id"] for r in rows}) == len(rows), "duplicate clip ids across manifests"
    by_id = {r["clip_id"]: r for r in rows}
    styled: dict[str, tuple[str, float]] = {}
    if args.windows:
        for l in open(args.windows, encoding="utf-8"):
            w = json.loads(l)
            hyp = X.strip_fillers(X.tidy(hyps.get(w["clip_id"], "")))
            ids = [c for c in w["clip_ids"] if c in by_id]
            if not hyp or not ids:
                continue
            texts, rts = transfer_many([clean_ref(by_id[c]["raw_ref"]) for c in ids], hyp)
            for c, t, q in zip(ids, texts, rts):
                styled[c] = (t, q)
    else:
        for r in rows:
            hyp = X.strip_fillers(X.tidy(hyps.get(r["clip_id"], "")))
            if hyp:
                styled[r["clip_id"]] = transfer(clean_ref(r["raw_ref"]), hyp)

    for r in rows:
        src = r["source"]
        r["text_pnc"] = r["text"]
        if src in args.drop_sources:
            stats[f"drop_source_{src}"] += 1
            continue
        if "\\" in r["raw_ref"]:
            stats["drop_markup_in_reference"] += 1
            continue
        why = None
        if r["clip_id"] not in styled:
            why = "no_hypothesis"
        else:
            text, ratio = styled[r["clip_id"]]
            ratios.append(ratio)
            r["align_ratio"] = round(ratio, 3)
            if normalise(text) != normalise(clean_ref(r["raw_ref"])):
                why = "verification_failed"
            elif ratio < args.min_align:
                why = "low_alignment"
        unverified = r.get("label_tier") == "unverified"
        if unverified and why is None and ratio < args.min_align_unverified:
            why = "reference_audio_mismatch"
        if why is None:
            stats["styled_from_hypothesis"] += 1
            r["text"], r["style_src"] = text, "hyp"
        elif unverified:
            stats[f"drop_unverified_{src}_{why}"] += 1
            continue
        elif src in args.require_hyp_sources:
            stats[f"drop_{src}_{why}"] += 1
            continue
        else:
            stats[f"keep_pnc_{why}"] += 1
            r["style_src"] = "pnc"
        out_rows.append(r)
    out = Path(args.out)
    tmp = out.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    ratios.sort()
    summ = {"rows": len(out_rows), "stats": dict(stats),
            "align_ratio_pct": {q: round(ratios[int(len(ratios) * q / 100)], 3) for q in (5, 25, 50, 75)} if ratios else {},
            "out": str(out)}
    Path(str(out) + ".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    by_src: dict[str, list[dict]] = {}
    for r in out_rows:
        by_src.setdefault(r["source"], []).append(r)
    import random
    rng = random.Random(7)
    for src, rs in sorted(by_src.items()):
        for r in rng.sample(rs, min(4, len(rs))):
            print(f"[{src}] ({r.get('style_src')}, align={r.get('align_ratio')})\n   ref: {r['raw_ref'][:200]}\n   hyp: {hyps.get(r['clip_id'], '')[:200]}\n   out: {r['text'][:200]}")
    return 0


_T = [
    ("det er jo dér vi bruger chatgpt i femogtyve minutter", "Det er jo der, vi bruger ChatGPT i 25 minutter.",
     "Det er jo der, vi bruger ChatGPT i 25 minutter."),
    ("ja men altså jeg jeg tror ikke at danmark kan", "Ja, men altså, jeg tror ikke, at Danmark kan.",
     "Ja, men altså, jeg jeg tror ikke, at Danmark kan."),
    ("hr kristian jensen sagde det i folketinget", "Hr. Christian Jensen sagde det i Folketinget.",
     "Hr. Kristian Jensen sagde det i Folketinget."),
    ("det koster cirka fem kroner den tyvende januar", "Det koster ca. 5 kroner den 20. januar.",
     "Det koster ca. 5 kroner den 20. januar."),
    ("vi var ca fem mand den gang", "Vi var ca. fem mand dengang.", "Vi var ca. fem mand den gang."),
    ("vi skal på the beach i morgen", "Vi skal på stranden i morgen. Ja.", "Vi skal på the beach i morgen."),
    ("det ved jeg ikke", "Det ved jeg ikke, nej? Okay.", "Det ved jeg ikke."),
]
_TM = (["ja det tror jeg", "har det så mest været klassisk musik eller", "nej vi har sunget beatles i femogtyve år"],
       "Ja, det tror jeg. Har det så mest været klassisk musik, eller? Nej, vi har sunget Beatles i 25 år.",
       ["Ja, det tror jeg.", "Har det så mest været klassisk musik, eller?", "Nej, vi har sunget Beatles i 25 år."])

if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        bad = 0
        for ref, hyp, want in _T:
            got, ratio = transfer(ref, hyp)
            ok = got == want and normalise(got) == normalise(ref)
            bad += not ok
            print("ok " if ok else "BAD", repr(got), f"(align {ratio:.2f})", "" if ok else f"want {want!r}")
        got, rts = transfer_many(_TM[0], _TM[1])
        ok = got == _TM[2]
        bad += not ok
        print("ok " if ok else "BAD", got, rts)
        raise SystemExit(1 if bad else 0)
    raise SystemExit(main())
