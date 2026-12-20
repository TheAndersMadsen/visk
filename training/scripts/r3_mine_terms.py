#!/usr/bin/env python3
"""
Mine teacher labels for systematic misspellings of names and terms (text only, CPU).

  A. Frequent out-of-vocabulary tokens: not an ordinary Danish word (human references), not an
     English dictionary word. Sorted by count; with the number of episodes and one context.
  B. Per-episode near-misses of a term that the episode's own title/description spells out:
     a label token that is not a known word but is within a small edit distance of such a term.

Output is a review list; rules are added to r3_text.py by hand after reading it.
"""
import argparse, collections, difflib, json, os, re, sys
from pathlib import Path

ROOT = Path.home() / "danglish-asr"
sys.path.insert(0, str(ROOT / "scripts"))
import r3_text as X

ap = argparse.ArgumentParser()
ap.add_argument("--labels", nargs="+", required=True)
ap.add_argument("--queue", default=str(ROOT / "data/r3/label_queue.jsonl"))
ap.add_argument("--top", type=int, default=250)
ap.add_argument("--min-count", type=int, default=4)
ap.add_argument("--out", default="")
args = ap.parse_args()

WORD = re.compile(r"[A-Za-zÆØÅæøåÉéÜüÖöÄä][A-Za-zÆØÅæøåÉéÜüÖöÄä0-9'’\-]*")
da = set(json.load(open(ROOT / "research/bench_v2/danish_lexicon.json")))
en = set()
for p in ("/usr/share/dict/american-english", "/usr/share/dict/british-english"):
    if os.path.exists(p):
        en |= {w.strip().lower() for w in open(p, encoding="utf-8", errors="ignore") if w.strip() and "'" not in w}
SUFFIX = ("erne", "ernes", "ens", "ets", "ene", "en", "et", "er", "e", "s", "'en", "'et", "'er", "'s", "'erne", "ede", "ing", "ings", "ed")


def known(w: str) -> bool:
    w = w.lower().replace("’", "'")
    if w in da or w in en:
        return True
    for suf in SUFFIX:                       # Danish inflection of a known Danish/English stem
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            st = w[: -len(suf)].rstrip("'-")
            if st in da or st in en:
                return True
    for i in range(3, len(w) - 2):           # two-part compound of known words (optionally with -s-/-e-)
        a, b = w[:i], w[i:]
        if (a in da or a in en) and (b in da or b in en or (b[:1] in "se" and b[1:] in da)):
            return True
    if "-" in w:
        return all(known(x) for x in w.split("-") if x)
    return False


queue = {}
ep_ctx = {}
for l in open(args.queue, encoding="utf-8"):
    r = json.loads(l)
    for cid in [r["clip_id"]] + list(r.get("clip_ids") or []):
        queue[cid] = r["episode_id"]
    ep_ctx.setdefault(r["episode_id"], r.get("ctx_prompt") or "")

cnt = collections.Counter(); eps = collections.defaultdict(set); ex = {}
by_ep = collections.defaultdict(collections.Counter)
n_lab = 0
for p in args.labels:
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        text = X.clean_label(r.get("text") or "", collections.Counter())
        ep = queue.get(r["clip_id"], "?")
        n_lab += 1
        for m in WORD.finditer(text):
            w = m.group(0)
            if len(w) < 3 or known(w):
                continue
            k = w.lower()
            cnt[k] += 1; eps[k].add(ep); by_ep[ep][w] += 1
            if k not in ex or (len(ex[k]) < 60):
                ex[k] = text[max(0, m.start() - 45): m.end() + 35]
lines = [f"labels={n_lab}  distinct OOV tokens={len(cnt)}  OOV occurrences={sum(cnt.values())}", "", "## A. frequent OOV tokens"]
for k, v in cnt.most_common(args.top):
    if v < args.min_count:
        break
    lines.append(f"{v:6d}  ep={len(eps[k]):3d}  {k:24s}  …{ex[k]}…")

lines += ["", "## B. near-misses of a term in the episode's own title/description"]
agg = collections.Counter(); agg_ex = {}
for ep, toks in by_ep.items():
    ctx = ep_ctx.get(ep, "")
    terms = {m.group(0) for m in WORD.finditer(ctx) if len(m.group(0)) >= 4 and not (m.group(0).lower() in da)}
    tl = {t.lower(): t for t in terms}
    for w, c in toks.items():
        wl = w.lower()
        if wl in tl:
            continue
        best = max(tl, key=lambda t: difflib.SequenceMatcher(a=wl, b=t).ratio(), default=None)
        if best is None:
            continue
        ratio = difflib.SequenceMatcher(a=wl, b=best).ratio()
        if ratio >= 0.78 and abs(len(wl) - len(best)) <= 2 and wl[0] == best[0]:
            agg[(wl, tl[best])] += c
            agg_ex[(wl, tl[best])] = ep
for (w, t), c in agg.most_common(args.top):
    lines.append(f"{c:6d}  {w:24s} -> {t:24s}  e.g. {agg_ex[(w, t)]}")
out = "\n".join(lines) + "\n"
if args.out:
    Path(args.out).write_text(out, encoding="utf-8")
print(out[:12000])
