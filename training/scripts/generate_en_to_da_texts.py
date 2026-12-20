#!/usr/bin/env python3
"""
Step 1b: Generate +600 ultra-realistic bidirectional `en_to_da` utterances
(starting in English and switching mid-sentence or next-sentence into natural Danish):
  - 60% Mid-sentence EN -> DA (starts with 4-12 English words, switches mid-sentence to Danish)
  - 25% Sentence-boundary EN -> DA (full English sentence -> full Danish sentence)
  - 15% Triple-switch EN -> DA -> EN (starts English -> Danish -> English tech term / ending)

Splits cleanly with zero overlap:
  - +500 into train_texts.jsonl (total 3,500)
  - +40  into val_texts.jsonl (total 160)
  - +60  into test_hard_danglish_texts.jsonl (total 140, strictly disjoint vocab/templates!)

Also annotates BOTH `english_terms` and `danish_terms` on ALL 140 test_hard_danglish utterances
and sets `dominant_lang` ("en" / "da") and `bucket` ("en_to_da" / "da_with_en") cleanly.
"""

import gc
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from rapidfuzz import fuzz, process
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

# Reuse language validator & vocab from Step 1
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_synth_texts as g1

SEED = 20261218
random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path.home() / "danglish-asr"
OUT_DIR = ROOT / "data" / "synthetic"
MODEL_ID = "danish-foundation-models/munin-qwen3.5-9B"
BATCH_SIZE = 24
LINES_PER_PROMPT = 10

TEST_EN2DA_TARGETS = {
    "mid_sentence": 36,
    "sent_boundary": 15,
    "triple_switch": 9,
}  # sum = 60

VAL_EN2DA_TARGETS = {
    "mid_sentence": 24,
    "sent_boundary": 10,
    "triple_switch": 6,
}  # sum = 40

TRAIN_EN2DA_TARGETS = {
    "mid_sentence": 300,
    "sent_boundary": 125,
    "triple_switch": 75,
}  # sum = 500

EN_STARTER_PHRASES = [
    "Hey guys,", "Wait a second,", "Honestly,", "Let's", "Can you", "Quick question,",
    "I think we should", "Before we forget,", "Just a heads-up,", "To be fair,",
    "Actually,", "By the way,", "Could you please", "We really need to",
    "I just noticed that", "Don't forget to", "If we want to", "Look,",
    "Sounds good,", "Sorry to interrupt,", "From my perspective,", "Realistically,",
    "On another note,", "Give me a second,", "No worries,", "Good catch,",
    "Seriously though,", "As far as I know,", "Long story short,", "Quick update:",
]

DA_PIVOT_WORDS = {
    "men", "og", "fordi", "så", "når", "hvis", "selvom", "inden", "før", "efter",
    "uden", "ellers", "som", "der", "hvordan", "hvorfor", "hvornår", "hvor",
    "bare", "lige", "altså", "egentlig", "faktisk", "desværre", "heldigvis",
    "samtidig", "derfor", "alligevel", "medmindre",
}

TRAIN_TOPICS = [
    "merging feature branches, code reviews, staging tests, and production deploys",
    "debugging API timeouts, database migrations, Redis caches, and crash logs",
    "AI agent workflows, Whisper transcription, LLM prompts, and GPU benchmarks",
    "product roadmaps, sprint planning, customer onboarding, and pricing tiers",
    "Slack check-ins, standup updates, rescheduling calls, and email follow-ups",
    "startup demos, investor pitch decks, churn numbers, and beta launches",
    "casual work chats about lunch, coffee runs, commuting, and weekend plans",
    "MacBook setups, Docker containers, Tailscale tunnels, and CLI tools",
    "UX wireframes, A/B-tests, user interviews, and support tickets",
    "remote team handoffs, documentation updates, and release checklists",
]

TEST_TOPICS = [
    "WebAssembly modules, GraphQL schemas, Terraform plans, and Cloudflare Workers",
    "Prometheus alerts, Grafana dashboards, Kafka consumer lag, and backpressure",
    "KV cache quantization, speculative decoding, beam search, and vector databases",
    "enterprise procurement, legal compliance sign-off, and quarterly business reviews",
    "incident post-mortems, on-call rotations, canary rollouts, and circuit breakers",
    "Supabase auth, Stripe webhooks, TLS certificates, and OAuth handshakes",
    "everyday life: airport lounges, marathon training, sourdough bakeries, and ferry trips",
    "design critiques, usability studies, renewal negotiations, and scope creep",
]

SYSTEM_PROMPT = (
    "You are an expert bilingual Danish-English (Danglish) speech dataset writer. "
    "You specialize in authentic spoken dictation where a fluent Danish speaker STARTS speaking in natural English "
    "and seamlessly switches mid-sentence or next-sentence into natural spoken Danish (and optionally drops English terms back in). "
    "Use 100% natural, idiomatic English for all English segments and 100% natural, idiomatic spoken Danish (with proper æ/ø/å and correct Danish grammar) for all Danish segments. "
    "STRICT FORMAT RULES:\n"
    "- Output ONLY the requested utterances, one utterance per line.\n"
    "- NO numbering, NO bullets, NO dashes, NO markdown, NO emojis, NO quotation marks, NO explanations.\n"
    "- Each utterance must be 1 to 2 sentences, 12 to 40 words long, properly capitalized and punctuated."
)


def build_en2da_prompt(subtype: str, is_test: bool) -> str:
    topic = random.choice(TEST_TOPICS if is_test else TRAIN_TOPICS)
    starters = random.sample(EN_STARTER_PHRASES, 5)
    style = random.choice(g1.SPEAKER_STYLES)
    if is_test:
        seeds = random.sample(g1.TEST_EXCLUSIVE_TECH_TERMS + g1.TEST_EXCLUSIVE_WORK_TERMS, 6)
    else:
        seeds = random.sample(g1.TRAIN_TECH_TERMS + g1.TRAIN_WORK_TERMS + g1.TRAIN_CASUAL_IDIOMS, 6)

    if subtype == "mid_sentence":
        return (
            f"Write {LINES_PER_PROMPT} unique spoken Danglish utterances (EXACTLY 1 sentence, 14-35 words each) about {topic}, while {style}.\n"
            f"CRITICAL RULE FOR EVERY SINGLE LINE:\n"
            f"1. START in pure, natural English (5 to 12 English words, ZERO Danish words in the opening).\n"
            f"2. SWITCH MID-SENTENCE (typically after a comma with 'men', 'fordi', 'så', 'og', 'inden', 'hvis', 'selvom', 'når') into natural spoken Danish.\n"
            f"3. FINISH the sentence in natural Danish (at least 6 Danish words).\n"
            f"Vary openings using styles like: {', '.join(starters)}.\n"
            f"Optionally weave in ideas from: {', '.join(seeds)}.\n"
            f"Examples of the exact mid-sentence EN -> DA style (do NOT copy these):\n"
            f"Hey guys, I think we should merge this feature branch, men lad os lige teste den på staging først.\n"
            f"Wait a second, can you check the error logs in production, fordi API'en timer ud hele tiden?\n"
            f"Honestly, this new architecture makes total sense, og det gør hele vores workflow meget hurtigere.\n"
            f"Let's schedule a quick sync tomorrow morning, så vi kan gennemgå hele roadmappet sammen.\n"
            f"Output {LINES_PER_PROMPT} brand-new single-sentence EN -> DA lines now:"
        )

    elif subtype == "sent_boundary":
        return (
            f"Write {LINES_PER_PROMPT} unique spoken bidirectional utterances (EXACTLY 2 sentences, 14-36 words total) about {topic}, while {style}.\n"
            f"CRITICAL RULE FOR EVERY SINGLE LINE:\n"
            f"- Sentence 1 MUST be completely in pure, natural English (6 to 16 words, ZERO Danish words).\n"
            f"- Sentence 2 MUST be completely in natural spoken Danish (6 to 20 words, with natural æ/ø/å).\n"
            f"Vary openings using styles like: {', '.join(starters)}.\n"
            f"Optionally weave in ideas from: {', '.join(seeds)}.\n"
            f"Examples of exact Sentence 1 EN -> Sentence 2 DA (do NOT copy these):\n"
            f"Quick heads-up before the afternoon standup. Vi har lige fundet årsagen til at betalingerne fejlede i går.\n"
            f"Could you double check the latest metrics on the dashboard? Jeg synes tallene ser lidt skæve ud efter opdateringen.\n"
            f"Output {LINES_PER_PROMPT} brand-new 2-sentence lines (Sentence 1 English, Sentence 2 Danish):"
        )

    elif subtype == "triple_switch":
        return (
            f"Write {LINES_PER_PROMPT} unique spoken triple-switch utterances (1 sentence, 16-38 words each) about {topic}, while {style}.\n"
            f"CRITICAL RULE FOR EVERY SINGLE LINE (EN -> DA -> EN):\n"
            f"1. START in pure, natural English (5 to 10 English words).\n"
            f"2. SWITCH MID-SENTENCE into natural spoken Danish (5 to 12 Danish words with æ/ø/å).\n"
            f"3. SWITCH BACK to natural English for the final clause (4 to 10 English words at the end).\n"
            f"Vary openings using styles like: {', '.join(starters)}.\n"
            f"Optionally weave in ideas from: {', '.join(seeds)}.\n"
            f"Examples of exact EN -> DA -> EN style (do NOT copy these):\n"
            f"I just pushed a quick fix for the timeout issue, men vi bliver nødt til at køre alle testene before we merge into main.\n"
            f"Look, we really need to cut down our cloud spend, fordi lige nu brænder vi alt for mange penge af on idle GPU instances.\n"
            f"Can we postpone the client walkthrough until Thursday, så vi lige når at rette de sidste fejl before the live demo?\n"
            f"Output {LINES_PER_PROMPT} brand-new EN -> DA -> EN lines now:"
        )

    raise ValueError(subtype)


def is_clean_english_span(words: list[str]) -> bool:
    if len(words) < 4:
        return False
    joined = " ".join(words)
    if g1.DANISH_CHAR_RE.search(joined):
        return False
    tags = [g1.classify_token(w) for w in words]
    if any(t in ("DA", "DANGLISH") for t in tags):
        return False
    n_en = sum(t == "EN" for t in tags)
    n_dict = sum(w.lower().split("'")[0] in g1.EN_DICT or w.lower() in g1.ENGLISH_FUNCTION for w in words)
    return n_en >= 3 and (n_dict / len(words)) >= 0.72


def validate_en2da(text: str, subtype: str, is_test: bool) -> tuple[bool, str]:
    if not text or len(text) < 28 or len(text) > 360:
        return False, "len_chars"
    low = text.lower()
    for bad in g1.BAD_SUBSTRINGS:
        if bad in low:
            return False, f"bad_substr"
    if not g1.ALLOWED_CHARS_RE.match(text):
        return False, "bad_chars"
    if not text[0].isupper():
        return False, "no_cap"
    if text[-1] not in ".?!":
        return False, "no_end_punct"

    words = g1.WORD_RE.findall(text)
    if not (10 <= len(words) <= 45):
        return False, "word_count"
    sents = g1.split_sentences(text)
    if not (1 <= len(sents) <= 2):
        return False, "sent_count"

    if not is_test:
        for term in g1.TEST_EXCLUSIVE_LOWER:
            if term in low:
                return False, "test_term_leak"

    tags = [g1.classify_token(w) for w in words]

    if subtype == "sent_boundary":
        if len(sents) != 2:
            return False, "need_2_sents"
        w1 = g1.WORD_RE.findall(sents[0])
        w2 = g1.WORD_RE.findall(sents[1])
        if len(w1) < 5 or not is_clean_english_span(w1):
            return False, "s1_not_en"
        t2 = [g1.classify_token(w) for w in w2]
        da_e2 = sum(t == "DA" for t in t2)
        da_a2 = sum(t in ("DA", "DA_SOFT") for t in t2)
        if len(w2) < 5 or da_e2 < 3 or da_a2 < 4:
            return False, "s2_not_da"
        return True, "ok"

    elif subtype == "mid_sentence":
        if len(sents) != 1:
            return False, "need_1_sent"
        # Find first clear Danish token or Danish pivot after >= 4 English tokens
        split_idx = -1
        for i in range(4, len(words) - 3):
            wl = words[i].lower()
            if tags[i] == "DA" or (wl in DA_PIVOT_WORDS and any(t == "DA" for t in tags[i:i+4])):
                split_idx = i
                break
        if split_idx < 4:
            return False, "no_mid_switch"
        en_head = words[:split_idx]
        da_tail = words[split_idx:]
        if not is_clean_english_span(en_head):
            return False, "head_not_en"
        tail_tags = tags[split_idx:]
        da_e = sum(t == "DA" for t in tail_tags)
        da_a = sum(t in ("DA", "DA_SOFT") for t in tail_tags)
        if len(da_tail) < 5 or da_e < 3 or da_a < 4:
            return False, "tail_not_da"
        # Ensure it actually ENDS in Danish (not triple switch)
        last3_tags = tail_tags[-3:]
        if sum(t in ("DA", "DA_SOFT") for t in last3_tags) < 1 and not g1.DANISH_CHAR_RE.search(" ".join(da_tail[-3:])):
            return False, "tail_ends_en"
        return True, "ok"

    elif subtype == "triple_switch":
        # Start EN (>=4 words) -> Middle DA (>=4 words, >=2 DA_EXCL) -> End EN (>=3 words, >=2 EN, 0 DA_EXCL)
        # Find where initial EN ends
        da_start = -1
        for i in range(4, len(words) - 6):
            wl = words[i].lower()
            if tags[i] == "DA" or (wl in DA_PIVOT_WORDS and any(t == "DA" for t in tags[i:i+4])):
                da_start = i
                break
        if da_start < 4 or not is_clean_english_span(words[:da_start]):
            return False, "triple_head_not_en"

        # Find longest clean English suffix (at least 3 words)
        en_end_start = len(words)
        for i in range(len(words) - 1, da_start + 3, -1):
            if tags[i] in ("DA", "DANGLISH") or g1.DANISH_CHAR_RE.search(words[i]):
                break
            if tags[i] == "DA_SOFT" and words[i].lower() not in g1.EN_DICT:
                break
            en_end_start = i
        # Trim leading neutral tokens from suffix if needed
        while en_end_start < len(words) and tags[en_end_start] != "EN":
            en_end_start += 1
        en_tail = words[en_end_start:]
        if len(en_tail) < 3:
            return False, "triple_tail_short"
        tail_en_cnt = sum(t == "EN" for t in tags[en_end_start:])
        tail_dict_cnt = sum(w.lower().split("'")[0] in g1.EN_DICT or w.lower() in g1.ENGLISH_FUNCTION for w in en_tail)
        if tail_en_cnt < 2 or (tail_dict_cnt / len(en_tail)) < 0.75:
            return False, "triple_tail_not_en"

        mid_tags = tags[da_start:en_end_start]
        if len(mid_tags) < 4 or sum(t == "DA" for t in mid_tags) < 2 or sum(t in ("DA", "DA_SOFT") for t in mid_tags) < 3:
            return False, "triple_mid_not_da"
        return True, "ok"

    return False, "bad_subtype"


def generate_batch(model, tok, prompts: list[str], max_new_tokens=560, temperature=0.88):
    texts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for p in prompts
    ]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    in_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.92,
            repetition_penalty=1.06,
            pad_token_id=tok.pad_token_id,
        )
    decoded = [tok.decode(o[in_len:], skip_special_tokens=True) for o in out]
    del enc, out
    return decoded


def extract_bilingual_terms_llm(model, tok, texts: list[str]) -> list[tuple[list[str], list[str]]]:
    """Extract verified verbatim BOTH english_terms AND danish_terms for every eval utterance."""
    sys_p = (
        "You extract English terms/phrases AND Danish terms/phrases from Danish-English (Danglish) utterances.\n"
        "Output ONLY a valid JSON object with exactly two keys: \"english_terms\" and \"danish_terms\", each a list of exact verbatim substrings from the input text.\n"
        "- \"english_terms\": key English words, multi-word English phrases, tech terms, idioms, or English clauses (NEVER Danish words).\n"
        "- \"danish_terms\": key Danish content words or short Danish phrases (especially words with æ/ø/å, Danish verbs/nouns/idioms; NEVER English words)."
    )
    results = []
    bs = 20
    for start in range(0, len(texts), bs):
        chunk = texts[start:start + bs]
        formatted = []
        for t in chunk:
            u = f'Utterance:\n"{t}"\nJSON:'
            formatted.append(
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": u}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        enc = tok(formatted, return_tensors="pt", padding=True).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=260,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for idx, o in enumerate(out):
            raw = tok.decode(o[in_len:], skip_special_tokens=True).strip()
            src = chunk[idx]
            src_low = src.lower()
            en_terms, da_terms = [], []
            m = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        for item in parsed.get("english_terms", []) or []:
                            if not isinstance(item, str):
                                continue
                            it = item.strip()
                            if len(it) < 2 or it.lower() not in src_low:
                                continue
                            if g1.DANISH_CHAR_RE.search(it) and "-" not in it:
                                continue
                            ws = g1.WORD_RE.findall(it.lower())
                            if len(ws) == 1 and ws[0] in g1.DANISH_EXCLUSIVE:
                                continue
                            if it not in en_terms:
                                en_terms.append(it)
                        for item in parsed.get("danish_terms", []) or []:
                            if not isinstance(item, str):
                                continue
                            it = item.strip()
                            if len(it) < 2 or it.lower() not in src_low:
                                continue
                            ws = g1.WORD_RE.findall(it.lower())
                            if len(ws) == 1 and ws[0] in g1.ENGLISH_EXCLUSIVE and not g1.DANISH_CHAR_RE.search(it):
                                continue
                            if it not in da_terms:
                                da_terms.append(it)
                except Exception:
                    pass
            # Clean fallback guarantees non-empty verified lists
            if not en_terms:
                for w in g1.WORD_RE.findall(src):
                    if g1.classify_token(w) in ("EN", "DANGLISH") and w.lower() not in g1.DANISH_EXCLUSIVE:
                        if w not in en_terms:
                            en_terms.append(w)
            if not da_terms:
                for w in g1.WORD_RE.findall(src):
                    if g1.classify_token(w) == "DA" and len(w) >= 3:
                        if w not in da_terms:
                            da_terms.append(w)
            results.append((en_terms, da_terms))
        del enc, out
    return results


def fill_en2da(model, tok, targets, pool, is_test, external_checks, raw_f, max_rounds=25):
    counts = Counter()
    rejects = Counter()
    for rnd in range(1, max_rounds + 1):
        deficits = {s: targets[s] - counts[s] for s in targets if counts[s] < targets[s]}
        if not deficits:
            break
        prompts, p_subs = [], []
        tot_def = sum(deficits.values())
        for s, d in sorted(deficits.items(), key=lambda x: -x[1]):
            n_p = max(1, round(BATCH_SIZE * (d / tot_def)))
            for _ in range(n_p):
                if len(prompts) < BATCH_SIZE:
                    prompts.append(build_en2da_prompt(s, is_test=is_test))
                    p_subs.append(s)
        subs_cycle = sorted(deficits.keys(), key=lambda x: -deficits[x])
        ci = 0
        while len(prompts) < BATCH_SIZE:
            s = subs_cycle[ci % len(subs_cycle)]
            prompts.append(build_en2da_prompt(s, is_test=is_test))
            p_subs.append(s)
            ci += 1

        t0 = time.time()
        temp = 0.86 if rnd <= 6 else 0.93
        outputs = generate_batch(model, tok, prompts, max_new_tokens=560, temperature=temp)
        dt = time.time() - t0

        added_n = 0
        raw_n = 0
        for sub, out_text in zip(p_subs, outputs):
            for raw_line in out_text.splitlines():
                line = g1.clean_line(raw_line)
                if not line:
                    continue
                raw_n += 1
                raw_f.write(json.dumps({"split": "test_en2da" if is_test else "main_en2da", "subtype": sub, "text": line}, ensure_ascii=False) + "\n")
                if counts[sub] >= targets[sub]:
                    continue
                ok, reason = validate_en2da(line, sub, is_test=is_test)
                if not ok:
                    rejects[reason] += 1
                    continue
                item = {
                    "text": line,
                    "category": "en_to_da",
                    "subtype": sub,
                    "lang_label": "en",
                    "dominant_lang": "en",
                    "word_count": len(g1.WORD_RE.findall(line)),
                }
                added, add_reason = pool.try_add(item, external_checks=external_checks)
                if added:
                    counts[sub] += 1
                    added_n += 1
                else:
                    rejects[add_reason] += 1
        raw_f.flush()
        done_str = " ".join(f"{s}:{counts[s]}/{targets[s]}" for s in targets)
        print(
            f"[EN2DA {'TEST' if is_test else 'MAIN'} rnd={rnd:02d}] +{added_n} (from {raw_n} raw) "
            f"in {dt:.1f}s | {done_str} | GPU peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
            flush=True,
        )
    return counts, rejects


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    t0 = time.time()
    train_existing = load_jsonl(OUT_DIR / "train_texts.jsonl")
    val_existing = load_jsonl(OUT_DIR / "val_texts.jsonl")
    test_existing = load_jsonl(OUT_DIR / "test_hard_danglish_texts.jsonl")
    print(f"Loaded existing texts: train={len(train_existing)}, val={len(val_existing)}, test={len(test_existing)}", flush=True)

    # Ensure dominant_lang & bucket on existing records
    for r in train_existing + val_existing:
        r["dominant_lang"] = "en" if r.get("lang_label") == "en" or r.get("category") in ("cat3b_en_to_da", "en_to_da") else "da"
    for r in test_existing:
        r["dominant_lang"] = "en" if r.get("lang_label") == "en" or r.get("category") in ("cat3b_en_to_da", "en_to_da") else "da"
        r["bucket"] = "en_to_da" if r["dominant_lang"] == "en" else "da_with_en"

    exist_train_norms = [g1.CorpusPool.norm(r["text"]) for r in train_existing]
    exist_val_norms = [g1.CorpusPool.norm(r["text"]) for r in val_existing]
    exist_test_norms = [g1.CorpusPool.norm(r["text"]) for r in test_existing]

    print(f"Loading {MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"Model loaded in {time.time()-t0:.1f}s | GPU alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    raw_path = OUT_DIR / "raw_en_to_da_generations.jsonl"
    with open(raw_path, "w", encoding="utf-8") as raw_f:
        print("\n--- Phase 1: Generating +60 strictly disjoint test en_to_da utterances ---", flush=True)
        test_new_pool = g1.CorpusPool(max_internal_ratio=78.0, max_prefix_count=3)
        tc, tr = fill_en2da(
            model, tok, TEST_EN2DA_TARGETS, test_new_pool, is_test=True,
            external_checks=[(exist_train_norms, 72.0), (exist_val_norms, 72.0), (exist_test_norms, 78.0)],
            raw_f=raw_f, max_rounds=12,
        )
        print(f"New test en_to_da: {len(test_new_pool.items)} | rejects={dict(tr.most_common(8))}", flush=True)

        all_test_norms = exist_test_norms + test_new_pool.norms

        print("\n--- Phase 2: Generating +40 val en_to_da utterances ---", flush=True)
        val_new_pool = g1.CorpusPool(max_internal_ratio=82.0, max_prefix_count=3)
        vc, vr = fill_en2da(
            model, tok, VAL_EN2DA_TARGETS, val_new_pool, is_test=False,
            external_checks=[(all_test_norms, 72.0), (exist_val_norms, 82.0), (exist_train_norms, 80.0)],
            raw_f=raw_f, max_rounds=12,
        )
        print(f"New val en_to_da: {len(val_new_pool.items)} | rejects={dict(vr.most_common(8))}", flush=True)

        all_val_norms = exist_val_norms + val_new_pool.norms

        print("\n--- Phase 3: Generating +500 train en_to_da utterances ---", flush=True)
        train_new_pool = g1.CorpusPool(max_internal_ratio=85.0, max_prefix_count=7)
        trc, trr = fill_en2da(
            model, tok, TRAIN_EN2DA_TARGETS, train_new_pool, is_test=False,
            external_checks=[(all_test_norms, 72.0), (all_val_norms, 80.0), (exist_train_norms, 85.0)],
            raw_f=raw_f, max_rounds=25,
        )
        print(f"New train en_to_da: {len(train_new_pool.items)} | rejects={dict(trr.most_common(8))}", flush=True)

        # Phase 4: Annotate BOTH english_terms and danish_terms on ALL 140 test_hard_danglish items!
        print("\n--- Phase 4: Annotating english_terms + danish_terms on ALL 140 eval utterances ---", flush=True)
        for idx, it in enumerate(test_new_pool.items):
            it["id"] = f"eval_hard_dg_en2da_{idx:04d}"
            it["bucket"] = "en_to_da"
        all_test_items = test_existing + test_new_pool.items
        bi_terms = extract_bilingual_terms_llm(model, tok, [x["text"] for x in all_test_items])
        for item, (en_t, da_t) in zip(all_test_items, bi_terms):
            # Keep existing verified english_terms if better, else use new
            if item.get("english_terms") and len(item["english_terms"]) >= len(en_t):
                pass
            else:
                item["english_terms"] = en_t
            item["danish_terms"] = da_t

    # Assign clean IDs to new train/val items and merge cleanly
    start_tr = len(train_existing)
    for idx, it in enumerate(train_new_pool.items):
        it["id"] = f"synth_train_{start_tr + idx:04d}"
    start_va = len(val_existing)
    for idx, it in enumerate(val_new_pool.items):
        it["id"] = f"synth_val_{start_va + idx:04d}"

    all_train = train_existing + train_new_pool.items
    all_val = val_existing + val_new_pool.items
    all_test = all_test_items

    def write_jsonl(path: Path, items: list[dict]):
        with open(path, "w", encoding="utf-8") as f:
            for rec in items:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write_jsonl(OUT_DIR / "train_texts.jsonl", all_train)
    write_jsonl(OUT_DIR / "val_texts.jsonl", all_val)
    write_jsonl(OUT_DIR / "test_hard_danglish_texts.jsonl", all_test)

    # Update stats JSON
    stats_path = OUT_DIR / "text_generation_stats.json"
    prev_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    stats = {
        "model_id": MODEL_ID,
        "step1a_wall_seconds": prev_stats.get("wall_seconds"),
        "step1b_en2da_wall_seconds": round(time.time() - t0, 1),
        "peak_gpu_alloc_gb": round(peak_gb, 2),
        "counts": {
            "train": len(all_train),
            "val": len(all_val),
            "test_hard_danglish": len(all_test),
            "total": len(all_train) + len(all_val) + len(all_test),
        },
        "category_breakdown": {
            "train": dict(Counter(x["category"] for x in all_train)),
            "val": dict(Counter(x["category"] for x in all_val)),
            "test_hard_danglish": dict(Counter(x["category"] for x in all_test)),
        },
        "en_to_da_subtype_breakdown": {
            "train": dict(Counter(x.get("subtype") for x in train_new_pool.items)),
            "val": dict(Counter(x.get("subtype") for x in val_new_pool.items)),
            "test_hard_danglish": dict(Counter(x.get("subtype") for x in test_new_pool.items)),
        },
        "dominant_lang_breakdown": {
            "train": dict(Counter(x["dominant_lang"] for x in all_train)),
            "val": dict(Counter(x["dominant_lang"] for x in all_val)),
            "test_hard_danglish": dict(Counter(x["dominant_lang"] for x in all_test)),
        },
        "eval_bucket_breakdown": dict(Counter(x["bucket"] for x in all_test)),
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\n=== UPDATED TEXT GENERATION STATS (3,800 TOTAL) ===", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)

    print("\n=== 8 SAMPLE NEW en_to_da UTTERANCES ===", flush=True)
    for s in (test_new_pool.items[:4] + train_new_pool.items[:4]):
        extra = f" | en={s.get('english_terms')} | da={s.get('danish_terms')}" if "danish_terms" in s else ""
        print(f"  [{s['subtype']} | {s['dominant_lang']}] {s['text']}{extra}", flush=True)

    # UNLOAD LLM COMPLETELY
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\nLLM unloaded completely. GPU alloc={torch.cuda.memory_allocated()/1e9:.3f}GB", flush=True)


if __name__ == "__main__":
    main()
