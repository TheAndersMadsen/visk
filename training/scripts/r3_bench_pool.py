#!/usr/bin/env python3
"""
Benchmark v2: references for real Danglish podcast speech by blind pooled adjudication.

No human transcripts exist for this audio, and references written by one ASR system favour
that system. So every system under test transcribes every clip, the transcripts are aligned
into a confusion network, and

  * words on which all systems agree are the reference,
  * readings that differ only in word division (cloud code / cloudcode) are one reading,
  * a spot where at least 80 % of the systems agree and only ordinary Danish words are
    involved takes the majority reading,
  * a spot where the readings differ only in discourse particles or in a repeated neighbouring
    word (hesitations: some systems write them, some do not) accepts every reading,
  * with --adjudicate terms (default), any other spot that involves only ordinary Danish words
    accepts every reading ("neutral": it counts against no system, so systems close to the
    majority are not favoured; ordinary Danish is measured exactly by the human-referenced
    test sets),
  * every other spot (always: any spot with an English term, name, number or unknown word) goes
    to an adjudicator who sees the alternatives without knowing which system wrote which or how
    many systems wrote it. The adjudicator picks one reading, several equally acceptable ones, writes
    a correction that no system produced, or marks the spot as undecidable from text (then the
    readings shared by at least 30 % of the voting systems are accepted, or all of them when no
    reading has that support).

Voting systems (--systems) are a balanced set of independent recognisers. Further systems
(--extra-systems: ensembles, later models) add their readings to the spots but have no vote, so
a family with many variants cannot outvote the others.

Scoring is word error rate against that reference lattice (minimum over accepted readings,
divided by the length of the primary reading) plus accuracy on the contested term spots.

  build     pool + adjudication sheets          apply      decisions -> reference lattice
  score     score systems against the lattice   extend     follow-up sheets for systems outside the pool
                                                apply_ext  follow-up decisions -> updated lattice
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path.home() / "danglish-asr"
sys.path.insert(0, str(ROOT / "scripts"))


def load(p) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def get_norm():
    import score_hyps as S
    return S.norm_danglish


def tokens(text: str, norm) -> list[str]:
    return norm(text or "").split()


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def lattice_distance(segments: list[list[list[str]]], hyp: list[str]) -> int:
    """Minimum word edit distance between hyp and any path through the reference lattice."""
    n = len(hyp)
    dp = list(range(n + 1))
    for alts in segments:
        best = None
        for alt in alts:
            cur = dp
            for tok in alt:
                nxt = [cur[0] + 1] + [0] * n
                for j in range(1, n + 1):
                    nxt[j] = min(cur[j] + 1, nxt[j - 1] + 1, cur[j - 1] + (hyp[j - 1] != tok))
                cur = nxt
            best = list(cur) if best is None else [min(a, b) for a, b in zip(best, cur)]
        dp = best
    return dp[n]


# ---------------------------------------------------------------------------------------------
# confusion network
# ---------------------------------------------------------------------------------------------
def build_network(hyps: dict[str, list[str]]) -> dict:
    """hyps: system -> normalised tokens. Returns pivot tokens and the list of regions; each
    region is {"a": first pivot index, "b": end pivot index, "variants": {system: tokens}}."""
    names = sorted(hyps)
    cost = {s: sum(edit_distance(hyps[s], hyps[t]) for t in names if t != s) for s in names}
    pivot_sys = min(names, key=lambda s: (cost[s], s))
    pivot = hyps[pivot_sys]
    n = len(pivot)
    ops = {s: difflib.SequenceMatcher(a=pivot, b=hyps[s], autojunk=False).get_opcodes() for s in names}
    # items: gap_0, tok_0, gap_1, ..., tok_{n-1}, gap_n  ->  index 2*i for gap_i, 2*i+1 for tok_i
    dirty = [False] * (2 * n + 1)
    for s in names:
        for op, i1, i2, j1, j2 in ops[s]:
            if op == "equal":
                continue
            if i1 == i2:
                dirty[2 * i1] = True
            else:
                for k in range(2 * i1 + 1, 2 * i2):
                    dirty[k] = True
    regions = []
    k = 0
    while k < 2 * n + 1:
        if not dirty[k]:
            k += 1
            continue
        k2 = k
        while k2 < 2 * n + 1 and dirty[k2]:
            k2 += 1
        a, b = k // 2, k2 // 2                # pivot tokens a..b-1 are inside the region
        regions.append({"a": a, "b": b, "gap_lo": k % 2 == 0, "gap_hi": (k2 - 1) % 2 == 0})
        k = k2
    for reg in regions:
        reg["variants"] = {s: region_content(reg, ops[s], hyps[s]) for s in names}
    return {"pivot": pivot, "pivot_system": pivot_sys, "regions": regions}


def region_content(reg: dict, opcodes, hyp: list[str]) -> list[str]:
    a, b = reg["a"], reg["b"]
    out: list[str] = []
    for op, i1, i2, j1, j2 in opcodes:
        if op == "equal":
            lo, hi = max(i1, a), min(i2, b)
            if lo < hi:
                out += hyp[j1 + (lo - i1): j1 + (hi - i1)]
        elif i1 == i2:                         # insertion at gap i1
            if (a < i1 < b) or (i1 == a and reg["gap_lo"]) or (i1 == b and reg["gap_hi"]) \
                    or (a == b and i1 == a):
                out += hyp[j1:j2]
        elif i1 < b and i2 > a:                # replace / delete overlapping the region
            out += hyp[j1:j2]
    return out


def contents_for(net: dict, hyp: list[str]) -> list[list[str]]:
    """Region contents of an arbitrary hypothesis (used for systems outside the pool)."""
    ops = difflib.SequenceMatcher(a=net["pivot"], b=hyp, autojunk=False).get_opcodes()
    return [region_content(reg, ops, hyp) for reg in net["regions"]]


def segments_of(net: dict, accepted: list[list[list[str]]]) -> list[list[list[str]]]:
    segs, pos = [], 0
    for reg, alts in zip(net["regions"], accepted):
        for t in net["pivot"][pos:reg["a"]]:
            segs.append([[t]])
        segs.append(alts)
        pos = reg["b"]
    for t in net["pivot"][pos:]:
        segs.append([[t]])
    return segs


# ---------------------------------------------------------------------------------------------
def lexicon() -> set[str]:
    """Ordinary Danish words: everything that occurs at least twice in human references."""
    cache = ROOT / "research/bench_v2/danish_lexicon.json"
    if cache.exists():
        return set(json.load(open(cache)))
    norm = get_norm()
    c: Counter = Counter()
    for r in load(ROOT / "data/r3/danish_supervised.jsonl"):
        c.update(norm(r["raw_ref"]).split())
    import pyarrow.parquet as pq
    refs = pq.read_table(ROOT / "research/lb_published_outputs/outputs/danish-foundation-models__edda-v0__2-duo.parquet",
                         columns=["reference"]).to_pandas()["reference"]
    for r in refs:
        c.update(norm(r or "").split())
    lex = sorted(w for w, k in c.items() if k >= 2 and not w.isdigit())
    cache.parent.mkdir(parents=True, exist_ok=True)
    json.dump(lex, open(cache, "w"), ensure_ascii=False)
    return set(lex)


PARTICLES = set("altså ja jo jamen nå øh øhm hm mm okay ik så og men at ligesom sådan bare lige".split())


def joined(toks) -> str:
    return "".join(toks)


def optional_region(readings: list[list[str]], pivot: list[str], a: int, b: int) -> bool:
    """The readings differ only in discourse particles or in an immediate repeat of the words
    next to the spot (hesitation / restart), and at least one reading has nothing there."""
    if not any(len(v) == 0 for v in readings):
        return False
    for v in readings:
        if all(t in PARTICLES for t in v):
            continue
        n = len(v)
        if v == pivot[b:b + n] or (a >= n and v == pivot[a - n:a]):
            continue
        return False
    return True


def is_term_spot(variants: list[dict], lex: set[str]) -> bool:
    """A word outside the Danish lexicon (English term, name, garbled word) or a digit."""
    return any((w not in lex) or any(ch.isdigit() for ch in w)
               for v in variants for sp in v["spellings"] for w in sp)


def split_of(rows: list[dict]) -> dict[str, str]:
    """dev = every third episode of each show (by episode id, i.e. by date); test = the rest.
    Computed over the whole clip list, so a pool built from one half keeps the same split."""
    eps = defaultdict(set)
    for r in rows:
        eps[r["show_slug"]].add(r["episode_id"])
    dev = {e for lst in eps.values() for i, e in enumerate(sorted(lst)) if i % 3 == 0}
    return {r["clip_id"]: ("dev" if r["episode_id"] in dev else "test") for r in rows}


def group_variants(reg_variants: dict[str, list[str]], systems: list[str], voters=None) -> list[dict]:
    """Readings that are the same letters with different word division count as one variant.
    n = number of voting systems behind the variant, n_all = all systems."""
    voters = set(systems if voters is None else voters)
    groups: dict[str, list[tuple[str, tuple]]] = defaultdict(list)
    for s in systems:
        t = tuple(reg_variants[s])
        groups[joined(t)].append((s, t))
    out = []
    for _, lst in groups.items():
        spell = Counter(t for _, t in lst)
        ordered = sorted(spell.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))
        out.append({"tokens": list(ordered[0][0]), "spellings": [list(t) for t, _ in ordered],
                    "n": sum(s in voters for s, _ in lst), "n_all": len(lst), "systems": [s for s, _ in lst]})
    out.sort(key=lambda v: (-v["n"], -v["n_all"], v["tokens"]))
    return out


def accepted_for(reg: dict, choice: str | None, norm, n_voters: int = 0) -> tuple[list[list[str]] | None, str]:
    """Accepted readings of one region and how they were decided."""
    vs = reg["variants"]
    if reg["auto"] == "majority":
        return vs[0]["spellings"], "auto"
    if reg["auto"] == "optional":
        return [sp for v in vs for sp in v["spellings"]], "optional"
    if reg["auto"] == "neutral":
        return [sp for v in vs for sp in v["spellings"]], "neutral"
    if choice is None:
        return None, "missing"
    if choice.startswith("="):
        return [norm(choice[1:]).split()], "corrected"
    if choice == "?":
        thr = max(2, math.ceil(0.3 * n_voters))
        keep = [v for v in vs if v["n"] >= thr] or vs
        return [sp for v in keep for sp in v["spellings"]], "undecided"
    alts = []
    letters = choice.split("|")
    for letter in letters:
        k = "abcdefghijklmnop".index(letter)
        if k >= len(reg["display_order"]):
            return None, "bad_letter"
        alts += vs[reg["display_order"][k]]["spellings"]
    return alts, ("chosen" if len(letters) == 1 else "tie")


def cmd_build(args) -> int:
    norm = get_norm()
    lex = lexicon()
    clips = load(args.clips)
    split = split_of(load(args.split_clips) if args.split_clips else clips)
    assert all(c["clip_id"] in split for c in clips), "--split-clips must contain every clip"
    if args.subset != "all":
        clips = [c for c in clips if split[c["clip_id"]] == args.subset]
    voters = [s for s in args.systems.split(",") if s]
    extras = [s for s in (args.extra_systems or "").split(",") if s and s not in voters]
    systems = voters + extras
    stem = args.hyp_stem or Path(args.clips).stem
    hyp = {s: {r["clip_id"]: r.get("text") or "" for r in load(Path(args.hyp_root) / s / f"{stem}.jsonl")}
           for s in systems}
    for s in systems:
        missing = sum(1 for c in clips if c["clip_id"] not in hyp[s])
        assert missing == 0, f"{s}: {missing} clips without a hypothesis"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    need = math.ceil(args.majority * len(voters))
    pool, stats = [], Counter()
    for c in clips:
        cid = c["clip_id"]
        toks = {s: tokens(hyp[s].get(cid, ""), norm) for s in systems}
        net = build_network(toks)
        regs = []
        for reg in net["regions"]:
            variants = group_variants(reg["variants"], systems, voters)
            words = {w for v in variants for sp in v["spellings"] for w in sp}
            ordinary = all((w in lex) for w in words)
            if len(variants) == 1:
                auto = "majority"                      # only the word division differed
            elif variants[0]["n"] >= need and ordinary:
                auto = "majority"
            elif optional_region([v["tokens"] for v in variants], net["pivot"], reg["a"], reg["b"]):
                auto = "optional"
            elif args.adjudicate == "terms" and not is_term_spot(variants, lex):
                auto = "neutral"
            else:
                auto = None
            order = list(range(len(variants)))
            rng.shuffle(order)                         # letters carry no information about support order
            regs.append({"a": reg["a"], "b": reg["b"], "gap_lo": reg["gap_lo"], "gap_hi": reg["gap_hi"],
                         "variants": variants, "auto": auto, "display_order": order})
            stats["regions"] += 1
            stats[f"auto_{auto}" if auto else "manual"] += 1
        stats["clips"] += 1
        stats["pivot_tokens"] += len(net["pivot"])
        pool.append({"clip_id": cid, "show_slug": c["show_slug"], "episode_id": c["episode_id"],
                     "split": split[cid], "pivot": net["pivot"], "regions": regs})
    json.dump({"systems": systems, "voters": voters, "extras": extras, "majority": args.majority,
               "subset": args.subset, "adjudicate": args.adjudicate, "clips": pool},
              open(out / "pool.json", "w"), ensure_ascii=False)

    # adjudication sheets: grouped by episode, no system names, shuffled variant letters
    meta = {c["clip_id"]: c for c in clips}
    todo = [p for p in pool if any(r["auto"] is None for r in p["regions"])]
    todo.sort(key=lambda p: (p["episode_id"], meta[p["clip_id"]].get("start_s") or 0, p["clip_id"]))
    n_batches = max(1, math.ceil(len(todo) / args.batch))
    size = math.ceil(len(todo) / n_batches)
    key = {}
    for b in range(n_batches):
        lines, last_ep = [], None
        for p in todo[b * size:(b + 1) * size]:
            num = f"{len(key) + 1:04d}"
            key[num] = p["clip_id"]
            if p["episode_id"] != last_ep:
                last_ep = p["episode_id"]
                lines.append(f"\n===== EPISODE: {' '.join((meta[p['clip_id']].get('ctx_prompt') or '').split()[:45])}")
            text, pos, rl = [], 0, []
            for r in p["regions"]:
                text += p["pivot"][pos:r["a"]]
                if r["auto"] is None:
                    k = len(rl) + 1
                    text.append(f"[{k}]")
                    opts = []
                    for letter, vi in zip("abcdefghijklmnop", r["display_order"]):
                        v = r["variants"][vi]
                        opts.append(f"{letter}) {' '.join(v['tokens']) or '∅'}")
                    rl.append(f"  [{k}] " + " | ".join(opts))
                else:
                    text += r["variants"][0]["tokens"]
                pos = r["b"]
            text += p["pivot"][pos:]
            lines.append(f"\n#{num}  {' '.join(text)}")
            lines += rl
        (out / f"sheet_{b + 1:02d}.txt").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    json.dump(key, open(out / "sheet_key.json", "w"))
    stats["clips_needing_adjudication"] = len(todo)
    stats["sheets"] = n_batches
    json.dump(dict(stats), open(out / "pool_stats.json", "w"), indent=1)
    print(json.dumps(dict(stats), indent=1))
    return 0


DEC_RE = re.compile(r"^#?(\d{4})\s*[:\-]?\s*(.*)$")
# "1=a 2=b|c 3=? 4==claude code 5=a": a correction runs up to the next "<number>=" or the line end
CHOICE_RE = re.compile(r"(\d+)\s*=\s*(=(?:(?!\s+\d+\s*=).)*|[a-p?](?:\|[a-p])*)")


def parse_choices(d: str) -> dict[int, str]:
    return {int(m.group(1)): m.group(2).strip() for m in CHOICE_RE.finditer(d)}


def cmd_apply(args) -> int:
    pool = json.load(open(Path(args.pool) / "pool.json"))
    key = json.load(open(Path(args.pool) / "sheet_key.json"))
    norm = get_norm()
    dec = read_decisions(args.decisions, key)
    stats = Counter()
    out_rows = []
    for c in pool["clips"]:
        d = dec.get(c["clip_id"], "")
        manual = [r for r in c["regions"] if r["auto"] is None]
        if manual and c["clip_id"] not in dec:
            stats["clips_without_decision"] += 1
            continue
        if d.upper().startswith("DROP"):
            stats["clips_dropped_by_adjudicator"] += 1
            continue
        choice = parse_choices(d)
        accepted, kinds, k, undecided = [], [], 0, 0
        ok = True
        for r in c["regions"]:
            ch = None
            if r["auto"] is None:
                k += 1
                ch = choice.get(k)
            alts, kind = accepted_for(r, ch, norm, len(pool.get("voters") or pool["systems"]))
            if alts is None:
                ok = False
                break
            undecided += kind == "undecided"
            accepted.append(alts); kinds.append(kind)
        if not ok:
            stats["clips_with_incomplete_decision"] += 1
            continue
        if undecided > args.max_undecided:
            stats["clips_dropped_too_many_undecided"] += 1
            continue
        for kd in kinds:
            stats["region_" + kd] += 1
        net = {"pivot": c["pivot"], "regions": c["regions"]}
        segs = segments_of(net, accepted)
        primary = [t for alts in segs for t in alts[0]]
        out_rows.append({"clip_id": c["clip_id"], "show_slug": c["show_slug"], "episode_id": c["episode_id"],
                         "split": c.get("split"), "text": " ".join(primary), "segments": segs, "pivot": c["pivot"],
                         "regions": [{"a": r["a"], "b": r["b"], "gap_lo": r["gap_lo"], "gap_hi": r["gap_hi"],
                                      "accepted": acc, "kind": kd}
                                     for r, acc, kd in zip(c["regions"], accepted, kinds)]})
        stats["clips_kept"] += 1
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(dict(stats), indent=1))
    return 0


def subset_refs(refs: list[dict], subset: str) -> list[dict]:
    """dev = every third episode of each show (by episode id, i.e. by date); test = the rest.
    Choices (which teacher, which checkpoint) are made on dev; results are reported on test."""
    if subset == "all":
        return refs
    if all(r.get("split") for r in refs):
        return [r for r in refs if r["split"] == subset]
    eps = defaultdict(set)
    for r in refs:
        eps[r["show_slug"]].add(r["episode_id"])
    dev = {e for lst in eps.values() for i, e in enumerate(sorted(lst)) if i % 3 == 0}
    return [r for r in refs if (r["episode_id"] in dev) == (subset == "dev")]


def cmd_score(args) -> int:
    norm = get_norm()
    lex = lexicon()
    refs = subset_refs(load(args.refs), args.subset)
    systems = [s for s in args.systems.split(",") if s]
    stem = args.hyp_stem
    per: dict[str, list[tuple[int, int, int, int]]] = {}
    for s in systems:
        hyp = {r["clip_id"]: r.get("text") or "" for r in load(Path(args.hyp_root) / s / f"{stem}.jsonl")}
        rows = []
        for r in refs:
            h = tokens(hyp.get(r["clip_id"], ""), norm)
            n = sum(len(alts[0]) for alts in r["segments"])
            # contested term spots: adjudicated regions whose primary reading has a non-Danish word
            net = {"pivot": r["pivot"], "regions": r["regions"]}
            cont = contents_for(net, h)
            t_tot = t_hit = 0
            acc = []
            for reg, got in zip(r["regions"], cont):
                same = joined(got) in {joined(a) for a in reg["accepted"]}
                # the system's own word division of an accepted reading is accepted too
                acc.append(reg["accepted"] + ([got] if same and got not in reg["accepted"] else []))
                if reg["kind"] not in ("chosen", "tie", "corrected"):
                    continue
                if any(w not in lex for w in reg["accepted"][0]):
                    t_tot += 1
                    t_hit += same
            err = lattice_distance(segments_of(net, acc), h)
            rows.append((err, n, t_hit, t_tot))
        per[s] = rows
    rng = random.Random(1)
    idx_sets = [[rng.randrange(len(refs)) for _ in refs] for _ in range(args.bootstrap)]

    def wer(rows, idx=None):
        it = rows if idx is None else [rows[i] for i in idx]
        return 100.0 * sum(x[0] for x in it) / max(sum(x[1] for x in it), 1)

    def term(rows, idx=None):
        it = rows if idx is None else [rows[i] for i in idx]
        return 100.0 * sum(x[2] for x in it) / max(sum(x[3] for x in it), 1)

    base = args.baseline if args.baseline in per else None
    res = {}
    print(f"subset={args.subset} clips={len(refs)} reference words={sum(x[1] for x in per[systems[0]])} "
          f"contested term spots={sum(x[3] for x in per[systems[0]])}")
    print(f"{'system':28s} {'WER %':>7s} {'95% CI':>15s} {'term acc %':>11s} {'95% CI':>15s}" +
          (f"  dWER vs {base} (p)" if base else ""))
    for s in sorted(systems, key=lambda s: wer(per[s])):
        w = sorted(wer(per[s], i) for i in idx_sets)
        t = sorted(term(per[s], i) for i in idx_sets)
        lo, hi = int(0.025 * len(w)), int(0.975 * len(w)) - 1
        line = f"{s:28s} {wer(per[s]):7.2f} [{w[lo]:5.2f}, {w[hi]:5.2f}] {term(per[s]):11.1f} [{t[lo]:5.1f}, {t[hi]:5.1f}]"
        res[s] = {"wer": round(wer(per[s]), 3), "wer_ci": [round(w[lo], 3), round(w[hi], 3)],
                  "term_acc": round(term(per[s]), 2), "term_ci": [round(t[lo], 2), round(t[hi], 2)]}
        if base and s != base:
            d = [wer(per[s], i) - wer(per[base], i) for i in idx_sets]
            p = 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / len(d)
            line += f"  {wer(per[s]) - wer(per[base]):+6.2f} (p={min(p, 1.0):.3f})"
            res[s]["dwer_vs_baseline"] = round(wer(per[s]) - wer(per[base]), 3)
            res[s]["p"] = round(min(p, 1.0), 4)
        print(line)
    if args.out:
        json.dump({"subset": args.subset, "clips": len(refs), "systems": res, "baseline": base}, open(args.out, "w"), indent=1)
    return 0


ADJ_KINDS = ("chosen", "tie", "corrected", "undecided")
LETTERS = "abcdefghijklmnop"


def read_decisions(paths, key: dict) -> dict[str, str]:
    dec: dict[str, str] = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            m = DEC_RE.match(line.strip())
            if m and m.group(1) in key:
                dec[key[m.group(1)]] = m.group(2).strip()
    return dec


def cmd_extend(args) -> int:
    """Follow-up adjudication for systems that were not in the pool (later models).

    A late system must not lose because it is late: wherever it writes something at an adjudicated
    spot that no adjudicator has seen, the spot is adjudicated again, with the earlier alternatives
    and the new reading mixed blind. A reading that was already shown and not accepted stays
    rejected; spots decided by majority and words the whole pool agreed on stay as they are."""
    norm = get_norm()
    lex = lexicon()
    pool = {c["clip_id"]: c for c in json.load(open(Path(args.pool) / "pool.json"))["clips"]}
    clips = {c["clip_id"]: c for c in load(args.clips)}
    refs = load(args.refs)
    systems = [s for s in args.systems.split(",") if s]
    hyp = {s: {r["clip_id"]: r.get("text") or "" for r in load(Path(args.hyp_root) / s / f"{args.hyp_stem}.jsonl")}
           for s in systems}
    for s in systems:
        missing = sum(1 for r in refs if r["clip_id"] not in hyp[s])
        assert missing == 0, f"{s}: {missing} clips without a hypothesis"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    ext, stats = [], Counter()
    for r in refs:
        net = {"pivot": r["pivot"], "regions": r["regions"]}
        cont = {s: contents_for(net, tokens(hyp[s][r["clip_id"]], norm)) for s in systems}
        spots = []
        for k, (reg, preg) in enumerate(zip(r["regions"], pool[r["clip_id"]]["regions"])):
            if reg["kind"] == "neutral":
                # a neutral spot counts against nobody: an unseen reading of ordinary words is
                # accepted too; an unseen reading with a term must be adjudicated (added if chosen)
                acc_j = {joined(a) for a in reg["accepted"]}
                for s in systems:
                    got = cont[s][k]
                    if joined(got) in acc_j:
                        continue
                    if not is_term_spot([{"spellings": [got]}], lex):
                        reg["accepted"].append(got)
                        acc_j.add(joined(got))
                        stats["neutral_unseen_ordinary_accepted"] += 1
                if not any(joined(cont[s][k]) not in acc_j for s in systems):
                    continue
            elif reg["kind"] not in ADJ_KINDS:
                continue
            stats["adjudicated_spots"] += 1
            acc_j = {joined(a) for a in reg["accepted"]}
            options = [{"tokens": v["tokens"], "spellings": v["spellings"], "novel": False} for v in preg["variants"]]
            options += [{"tokens": o, "spellings": [o], "novel": False} for o in reg.get("ext_options", [])]
            seen = {joined(sp) for o in options for sp in o["spellings"]}
            for a_ in reg["accepted"]:                     # an earlier correction
                if joined(a_) not in seen:
                    options.append({"tokens": a_, "spellings": [a_], "novel": False})
                    seen.add(joined(a_))
            novel: dict[str, dict] = {}
            for s in systems:
                got = cont[s][k]
                if joined(got) in seen:
                    stats["readings_accepted" if joined(got) in acc_j else "readings_already_rejected"] += 1
                    continue
                stats["readings_unseen"] += 1
                o = novel.setdefault(joined(got), {"tokens": got, "spellings": [], "novel": True})
                if got not in o["spellings"]:
                    o["spellings"].append(got)
            if not novel:
                continue
            options += list(novel.values())
            if len(options) > len(LETTERS):                # keep what matters: accepted and unseen readings
                keep = [o for o in options if o["novel"] or joined(o["tokens"]) in acc_j]
                rest = [o for o in options if not (o["novel"] or joined(o["tokens"]) in acc_j)]
                options = (keep + rest)[:len(LETTERS)]
            order = list(range(len(options)))
            rng.shuffle(order)
            every = reg["kind"] == "undecided" and all(joined(v["tokens"]) in acc_j for v in preg["variants"])
            spots.append({"region": k, "options": options, "display_order": order, "all_accepted": every})
            stats["spots_to_adjudicate"] += 1
        if spots:
            ext.append({"clip_id": r["clip_id"], "episode_id": r["episode_id"], "spots": spots})
            stats["clips_to_adjudicate"] += 1
    by_ref = {r["clip_id"]: r for r in refs}
    ext.sort(key=lambda e: (e["episode_id"], clips.get(e["clip_id"], {}).get("start_s") or 0, e["clip_id"]))
    json.dump({"systems": systems, "refs": str(out / "refs_base.jsonl"), "clips": ext}, open(out / "ext.json", "w"),
              ensure_ascii=False)
    with open(out / "refs_base.jsonl", "w", encoding="utf-8") as f:     # refs + neutral auto-accepts
        for r in refs:
            if any(reg["kind"] == "neutral" for reg in r["regions"]):
                r["segments"] = segments_of({"pivot": r["pivot"], "regions": r["regions"]},
                                            [reg["accepted"] for reg in r["regions"]])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_batches = max(1, math.ceil(len(ext) / args.batch))
    size = max(1, math.ceil(len(ext) / n_batches))
    key = {}
    for b in range(n_batches):
        lines, last_ep = [], None
        for e in ext[b * size:(b + 1) * size]:
            r = by_ref[e["clip_id"]]
            num = f"{len(key) + 1:04d}"
            key[num] = e["clip_id"]
            if e["episode_id"] != last_ep:
                last_ep = e["episode_id"]
                lines.append(f"\n===== EPISODE: {' '.join((clips.get(e['clip_id'], {}).get('ctx_prompt') or '').split()[:45])}")
            spot_at = {sp["region"]: (i + 1, sp) for i, sp in enumerate(e["spots"])}
            text, pos, rl = [], 0, []
            for k, reg in enumerate(r["regions"]):
                text += r["pivot"][pos:reg["a"]]
                if k in spot_at:
                    i, sp = spot_at[k]
                    text.append(f"[{i}]")
                    rl.append(f"  [{i}] " + " | ".join(f"{letter}) {' '.join(sp['options'][oi]['tokens']) or '∅'}"
                                                      for letter, oi in zip(LETTERS, sp["display_order"])))
                else:
                    text += reg["accepted"][0]
                pos = reg["b"]
            text += r["pivot"][pos:]
            lines.append(f"\n#{num}  {' '.join(text)}")
            lines += rl
        (out / f"sheet_{b + 1:02d}.txt").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    json.dump(key, open(out / "sheet_key.json", "w"))
    stats["sheets"] = n_batches
    json.dump(dict(stats), open(out / "ext_stats.json", "w"), indent=1)
    print(json.dumps(dict(stats), indent=1))
    return 0


def cmd_apply_ext(args) -> int:
    """Merge follow-up decisions into the references.

    The adjudicator kept an earlier accepted reading -> any unseen reading chosen with it is added.
    The adjudicator chose only readings that were not accepted before, at least one of them unseen
    -> policy "replace": the new choice is the reference (it was made with more alternatives in
    view); policy "union": the unseen readings are added and nothing is taken away.
    The adjudicator chose only earlier readings -> the unseen readings are rejected, nothing changes."""
    norm = get_norm()
    ext = json.load(open(Path(args.ext) / "ext.json"))
    dec = read_decisions(args.decisions, json.load(open(Path(args.ext) / "sheet_key.json")))
    by_clip = {e["clip_id"]: e for e in ext["clips"]}
    refs = load(args.refs or ext["refs"])
    stats = Counter()
    for r in refs:
        e = by_clip.get(r["clip_id"])
        if e is None:
            continue
        if r["clip_id"] not in dec:
            stats["clips_without_decision"] += 1
        choice = parse_choices(dec.get(r["clip_id"], ""))
        for i, sp in enumerate(e["spots"], 1):
            reg = r["regions"][sp["region"]]
            ch = choice.get(i)
            if ch is None:
                stats["spots_without_decision"] += 1
                continue
            opts = sp["options"]
            novel = [o for o in opts if o["novel"]]
            acc_j = {joined(a) for a in reg["accepted"]}
            reg["ext_options"] = reg.get("ext_options", []) + [o["tokens"] for o in novel]
            if ch == "?":
                if sp["all_accepted"] or reg["kind"] == "neutral":                     # nothing could be told apart before either
                    reg["accepted"] = reg["accepted"] + [s_ for o in novel for s_ in o["spellings"]]
                    stats["spots_undecided_unseen_accepted"] += 1
                else:
                    stats["spots_undecided_unchanged"] += 1
                continue
            if ch.startswith("="):
                corr = norm(ch[1:]).split()
                if joined(corr) in acc_j:
                    stats["spots_old_choice_confirmed"] += 1
                    continue
                if reg["kind"] == "neutral" or args.policy == "union":
                    reg["accepted"] = reg["accepted"] + [corr]
                else:
                    reg["accepted"] = [corr]
                    reg["kind"] = "corrected"
                stats["spots_corrected"] += 1
                continue
            letters = ch.split("|")
            idx = [sp["display_order"][LETTERS.index(l)] if LETTERS.index(l) < len(sp["display_order"]) else None
                   for l in letters]
            if None in idx:
                stats["spots_bad_letter"] += 1
                continue
            chosen = sorted((opts[j] for j in idx), key=lambda o: o["novel"])
            keeps_old = any(joined(s_) in acc_j for o in chosen for s_ in o["spellings"])
            if not any(o["novel"] for o in chosen):
                stats["spots_unseen_rejected"] += 1
                stats["spots_old_choice_confirmed" if keeps_old else "spots_old_choice_contradicted"] += 1
                continue
            add = [s_ for o in chosen if o["novel"] for s_ in o["spellings"]]
            if keeps_old or args.policy == "union" or reg["kind"] == "neutral":
                reg["accepted"] = reg["accepted"] + add
            else:
                reg["accepted"] = [s_ for o in chosen for s_ in o["spellings"]]
                reg["kind"] = "chosen" if len(chosen) == 1 else "tie"
            stats["spots_unseen_accepted"] += 1
            stats["spots_unseen_preferred"] += not keeps_old
        net = {"pivot": r["pivot"], "regions": r["regions"]}
        r["segments"] = segments_of(net, [reg["accepted"] for reg in r["regions"]])
        r["text"] = " ".join(t for alts in r["segments"] for t in alts[0])
    with open(args.out, "w", encoding="utf-8") as f:
        for r in refs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(dict(stats), indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--clips", default=str(ROOT / "data/r3/bench_v2_clips.jsonl"))
    b.add_argument("--hyp-root", default=str(ROOT / "research/bench_v2/hyps"))
    b.add_argument("--hyp-stem", default="", help="hypothesis file stem (default: stem of --clips)")
    b.add_argument("--systems", required=True, help="voting systems (balanced, independent)")
    b.add_argument("--extra-systems", default="", help="systems that add readings but have no vote")
    b.add_argument("--out", default=str(ROOT / "research/bench_v2/pool"))
    b.add_argument("--majority", type=float, default=0.8)
    b.add_argument("--batch", type=int, default=150)
    b.add_argument("--seed", type=int, default=11)
    b.add_argument("--subset", default="all", choices=["all", "dev", "test"],
                   help="build the pool from one half only (dev: choices; test: final report)")
    b.add_argument("--split-clips", default=str(ROOT / "data/r3/bench_v2_clips.jsonl"),
                   help="full clip list that defines the dev/test split ('' = --clips)")
    b.add_argument("--adjudicate", default="terms", choices=["terms", "all"],
                   help="terms: spots with only ordinary Danish words accept every reading")
    a = sub.add_parser("apply")
    a.add_argument("--pool", default=str(ROOT / "research/bench_v2/pool"))
    a.add_argument("--decisions", nargs="+", required=True)
    a.add_argument("--out", default=str(ROOT / "research/bench_v2/refs.jsonl"))
    a.add_argument("--max-undecided", type=int, default=3)
    s = sub.add_parser("score")
    s.add_argument("--refs", default=str(ROOT / "research/bench_v2/refs.jsonl"))
    s.add_argument("--hyp-root", default=str(ROOT / "research/bench_v2/hyps"))
    s.add_argument("--hyp-stem", default="bench_v2_clips")
    s.add_argument("--systems", required=True)
    s.add_argument("--baseline", default="")
    s.add_argument("--bootstrap", type=int, default=1000)
    s.add_argument("--subset", default="all", choices=["all", "dev", "test"])
    s.add_argument("--out", default="")
    e = sub.add_parser("extend")
    e.add_argument("--pool", default=str(ROOT / "research/bench_v2/pool"))
    e.add_argument("--clips", default=str(ROOT / "data/r3/bench_v2_clips.jsonl"))
    e.add_argument("--refs", default=str(ROOT / "research/bench_v2/refs.jsonl"))
    e.add_argument("--hyp-root", default=str(ROOT / "research/bench_v2/hyps"))
    e.add_argument("--hyp-stem", default="bench_v2_clips")
    e.add_argument("--systems", required=True, help="systems that were not in the pool")
    e.add_argument("--out", required=True, help="directory for ext.json and the follow-up sheets")
    e.add_argument("--batch", type=int, default=150)
    e.add_argument("--seed", type=int, default=12)
    x = sub.add_parser("apply_ext")
    x.add_argument("--refs", default="", help="default: the refs written by extend (refs_base.jsonl)")
    x.add_argument("--ext", required=True)
    x.add_argument("--decisions", nargs="+", required=True)
    x.add_argument("--policy", default="replace", choices=["replace", "union"])
    x.add_argument("--out", required=True)
    args = ap.parse_args()
    return {"build": cmd_build, "apply": cmd_apply, "score": cmd_score, "extend": cmd_extend,
            "apply_ext": cmd_apply_ext}[args.cmd](args)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        H = {"s1": "det er jo claude code der kan lave en hel applikation".split(),
             "s2": "det er jo cloud code der kan lave en hel applikation".split(),
             "s3": "det er jo cloud code som kan lave en hel application nu".split(),
             "s4": "det er clod code der kan lave hel applikation".split(),
             "s5": "det er jo cloud code der kan lave en hel applikation".split()}
        net = build_network(H)
        print("pivot:", net["pivot_system"], net["pivot"])
        for r in net["regions"]:
            print("  region", r["a"], r["b"], r["gap_lo"], r["gap_hi"], {s: " ".join(v) for s, v in r["variants"].items()})
        for s, h in H.items():                    # every system reproduces itself through its region contents
            segs = segments_of(net, [[r["variants"][s]] for r in net["regions"]])
            assert [t for alts in segs for t in alts[0]] == h, (s, segs)
            assert contents_for(net, h) == [r["variants"][s] for r in net["regions"]]
        acc = [[r["variants"]["s1"]] for r in net["regions"]]
        segs = segments_of(net, acc)
        d = {s: lattice_distance(segs, h) for s, h in H.items()}
        print("errors vs s1-as-reference:", d)
        assert d == {s: edit_distance(H["s1"], h) for s, h in H.items()}
        two = [[r["variants"]["s1"], r["variants"]["s3"]] for r in net["regions"]]
        assert lattice_distance(segments_of(net, two), H["s3"]) == 0
        assert lattice_distance([[["a"], []], [["b"]]], ["b"]) == 0 and lattice_distance([[["a"]], [["b"]]], ["x", "b", "c"]) == 2
        rng = random.Random(0)
        vocab = "a b c d e f g".split()
        for trial in range(400):
            base = [rng.choice(vocab) for _ in range(rng.randint(0, 12))]
            HH = {}
            for k in range(rng.randint(2, 6)):
                h = []
                for t in base:
                    u = rng.random()
                    if u < 0.12:
                        continue
                    h.append(rng.choice(vocab) if u < 0.24 else t)
                    if rng.random() < 0.1:
                        h.append(rng.choice(vocab))
                HH[f"s{k}"] = h
            net = build_network(HH)
            for sname, h in HH.items():
                segs = segments_of(net, [[r["variants"][sname]] for r in net["regions"]])
                assert [t for alts in segs for t in alts[0]] == h, (trial, sname, HH, net)
                assert contents_for(net, h) == [r["variants"][sname] for r in net["regions"]]
                for other, h2 in HH.items():
                    assert lattice_distance(segs, h2) == edit_distance(h, h2)
            # an outside hypothesis never scores better than its true edit distance to the reference
            ref = rng.choice(list(HH))
            segs = segments_of(net, [[r["variants"][ref]] for r in net["regions"]])
            out = [rng.choice(vocab) for _ in range(rng.randint(0, 12))]
            assert lattice_distance(segs, out) == edit_distance(HH[ref], out)
        gv = group_variants({"s1": ["cloud", "code"], "s2": ["cloudcode"], "s3": ["cloud", "code"], "s4": ["claude", "code"]},
                            ["s1", "s2", "s3", "s4"])
        assert gv[0]["tokens"] == ["cloud", "code"] and gv[0]["n"] == 3 and ["cloudcode"] in gv[0]["spellings"], gv
        assert gv[1]["tokens"] == ["claude", "code"] and gv[1]["n"] == 1
        piv = "jamen altså du kunne ikke få det".split()
        assert optional_region([[], ["altså"]], piv, 1, 1)
        assert optional_region([[], ["altså", "du"]], piv, 1, 1)            # repeat of the next two words
        assert optional_region([[], ["jamen"]], piv, 1, 1)                  # repeat of the previous word
        assert not optional_region([[], ["ikke"]], piv, 1, 1)               # a negation is never optional
        assert not optional_region([["var"], ["er", "jo"]], piv, 1, 2)
        reg = {"auto": None, "variants": gv, "display_order": [1, 0]}
        ident = lambda x: x
        assert accepted_for(reg, "a", ident) == ([["claude", "code"]], "chosen")
        assert accepted_for(reg, "b", ident)[0] == [["cloud", "code"], ["cloudcode"]]
        assert accepted_for(reg, "a|b", ident)[1] == "tie" and accepted_for(reg, "?", ident, 4)[0] == [["cloud", "code"], ["cloudcode"]]
        gv2 = group_variants({"s1": ["x"], "s2": ["y"], "e1": ["y"], "e2": ["y"]}, ["s1", "s2", "e1", "e2"], ["s1", "s2"])
        assert [(v["tokens"], v["n"], v["n_all"]) for v in gv2] == [(["y"], 1, 3), (["x"], 1, 1)]
        assert len(accepted_for({"auto": None, "variants": gv2, "display_order": [0, 1]}, "?", ident, 2)[0]) == 2   # nobody has support
        assert accepted_for(reg, "=claude code", ident) == ([["claude", "code"]], "corrected")
        assert accepted_for(reg, None, ident)[0] is None and accepted_for(reg, "c", ident)[0] is None
        assert parse_choices("1=a|c 2=? 3==claude code 4=b") == {1: "a|c", 2: "?", 3: "=claude code", 4: "b"}
        assert parse_choices("1 = a  2==open ai  3=?") == {1: "a", 2: "=open ai", 3: "?"}
        assert DEC_RE.match("0413: 1=a").groups() == ("0413", "1=a") and DEC_RE.match("#0414 DROP").group(2) == "DROP"
        print("selftest ok")
        raise SystemExit(0)
    raise SystemExit(main())
