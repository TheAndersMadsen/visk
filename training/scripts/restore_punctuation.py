#!/usr/bin/env python3
"""
CPU-ONLY Natural Punctuation & Casing Restoration for Danish & Accented English ASR Training/Val Manifests.

Models:
  - Danish:  syvai/danish-pnc (Electra-small-nordic ONNX FP32 `pnc.onnx` via ONNXRuntime CPUExecutionProvider)
  - English: oliverguhr/fullstop-punctuation-multilang-large (XLM-RoBERTa-large via PyTorch CPU)

Constraints enforced:
  1. Strictly CPU-only (CUDA_VISIBLE_DEVICES="", zero GPU VRAM touched).
  2. Never modifies original train_*.jsonl, val_*.jsonl, or eval_*.jsonl files.
  3. Strict Zero-Word-Corruption Invariant verified on EVERY single restored sentence:
     stripping punctuation and lowercasing yields the EXACT same word sequence as the original text;
     if any sentence fails, automatically falls back to the original text.
  4. Writes atomically to *_punct.jsonl preserving all original metadata plus `raw_text_orig` and
     `punctuation_restored`.
"""
import os

# Enforce strict CPU-only execution BEFORE importing torch / onnxruntime
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import json
import re
import time
from collections import Counter

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForTokenClassification, AutoTokenizer

HF_TOKEN = os.environ.get("HF_TOKEN")
DATA_ROOT = os.path.expanduser("~/danglish-asr/data")

DA_JOBS = [
    (
        os.path.join(DATA_ROOT, "hf_danish", "train_da.jsonl"),
        os.path.join(DATA_ROOT, "hf_danish", "train_da_punct.jsonl"),
    ),
    (
        os.path.join(DATA_ROOT, "hf_danish", "val_da.jsonl"),
        os.path.join(DATA_ROOT, "hf_danish", "val_da_punct.jsonl"),
    ),
]

EN_JOBS = [
    (
        os.path.join(DATA_ROOT, "hf_english", "train_en.jsonl"),
        os.path.join(DATA_ROOT, "hf_english", "train_en_punct.jsonl"),
    ),
    (
        os.path.join(DATA_ROOT, "hf_english", "val_en.jsonl"),
        os.path.join(DATA_ROOT, "hf_english", "val_en_punct.jsonl"),
    ),
]

# Danish fillers/conjunctions/articles that should not trigger threshold-promoted terminal periods
DA_NO_PROMOTE_END = {
    "øh", "øhm", "øhh", "æh", "eh", "hm",
    "og", "men", "eller", "at", "hvis", "fordi", "som", "en", "et", "hvor",
}

# Unambiguous English function/discourse words that are NEVER proper nouns mid-sentence
# (excludes "i"/"i'm"/etc., titles, months, acronyms). If the original text already has one of these
# capitalized immediately after a predicted comma, the original boundary was a sentence break.
EN_CAP_SENTENCE_STARTERS = {
    "and", "but", "so", "or", "yet", "nor",
    "however", "therefore", "moreover", "furthermore", "nevertheless",
    "nonetheless", "meanwhile", "instead", "otherwise", "indeed",
    "actually", "unfortunately", "finally", "first", "second", "third",
    "firstly", "secondly", "thirdly", "lastly", "then", "now", "here",
    "there", "this", "that", "these", "those", "the", "a", "an",
    "it", "its", "it's", "we", "we're", "we've", "we'll",
    "they", "they're", "they've", "they'll", "he", "he's", "she", "she's",
    "you", "you're", "our", "their", "my", "your", "his", "her",
    "if", "when", "while", "because", "although", "though", "since",
    "unless", "until", "before", "after", "during", "for", "with", "without",
    "in", "on", "at", "by", "from", "to", "as", "of",
    "what", "why", "how", "where", "who", "which",
    "yes", "no", "well", "please", "thank", "thanks", "let", "let's",
    "not", "never", "always", "also", "even", "only", "just", "still",
    "already", "both", "all", "every", "each", "many", "most", "more",
    "some", "any", "none", "such", "other", "another",
    "today", "yesterday", "tomorrow",
}

PUNCT_SET = {".", ",", "?", "!"}
DOUBLE_PUNCT_RE = re.compile(r"[.,?!]{2,}")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s[.,?!]")
STRIP_PUNCT_RE = re.compile(r"[.,?!;:\-\"'()\[\]{}«»“”‘’…]+")
NON_WORD_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)


def safe_capitalize_first(word: str) -> str:
    """Capitalize only the first character if safe under Unicode casefold/lower round-trip."""
    if not word:
        return word
    c0 = word[0]
    if c0.islower():
        u0 = c0.upper()
        if len(u0) == 1 and u0.lower() == c0:
            return u0 + word[1:]
    return word


def is_attachable_token(word: str) -> bool:
    """Avoid attaching punctuation to standalone non-alnum symbols like '&' or '-' (allow '%')."""
    if any(ch.isalnum() for ch in word):
        return True
    if word == "%":
        return True
    return False


def verify_word_identity(orig: str, restored: str) -> tuple[bool, str]:
    """
    STRICT ZERO-WORD-CORRUPTION INVARIANT:
      1. Exact token count & token-by-token lowercased identity after stripping single trailing punct.
      2. Global punctuation-stripped lowercased word-sequence identity (both explicit punct & non-word).
      3. Formatting cleanliness: no double punct, no trailing comma, no space before punct.
    """
    orig_words = orig.split()
    rest_words = restored.split()
    if len(orig_words) != len(rest_words):
        return False, f"len_mismatch:{len(orig_words)}!={len(rest_words)}"
    for i, (wo, wr) in enumerate(zip(orig_words, rest_words)):
        wr_core = wr[:-1] if (len(wr) > 1 and wr[-1] in PUNCT_SET) else wr
        if wr_core.lower() != wo.lower():
            return False, f"tok_mismatch@{i}:{wo!r}!={wr!r}"
    # Global punctuation-stripped lowercased word-sequence checks
    if STRIP_PUNCT_RE.sub("", restored).lower().split() != STRIP_PUNCT_RE.sub("", orig).lower().split():
        return False, "global_punct_strip_mismatch"
    if NON_WORD_RE.sub("", restored).lower().split() != NON_WORD_RE.sub("", orig).lower().split():
        return False, "global_nonword_strip_mismatch"
    # Formatting sanity checks
    if DOUBLE_PUNCT_RE.search(restored):
        return False, "double_punct"
    if restored.endswith(","):
        return False, "trailing_comma"
    if SPACE_BEFORE_PUNCT_RE.search(restored):
        return False, "space_before_punct"
    return True, "ok"


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl_atomic(path: str, rows: list[dict]) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def restore_danish_batch(
    sess: ort.InferenceSession,
    tokenizer,
    rows_to_restore: list[dict],
    batch_size: int = 64,
    max_length: int = 256,
) -> list[str]:
    """Restore Danish punctuation & sentence-initial casing using syvai/danish-pnc ONNX FP32."""
    n_total = len(rows_to_restore)
    results = [None] * n_total
    if n_total == 0:
        return results

    # Sort by word count for minimal padding overhead
    indexed = sorted(enumerate(rows_to_restore), key=lambda x: len(x[1]["text"].split()))
    punc_classes = ["", ",", ".", "?", "!"]

    for start in range(0, n_total, batch_size):
        chunk = indexed[start : start + batch_size]
        orig_word_lists = [r["text"].split() for _, r in chunk]
        lower_word_lists = [[w.lower() for w in wl] for wl in orig_word_lists]

        enc = tokenizer(
            lower_word_lists,
            is_split_into_words=True,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        feeds = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
            "token_type_ids": enc["token_type_ids"].astype(np.int64),
        }
        logits_batch = sess.run(None, feeds)[0]  # [B, T, 10]

        for bi, (orig_idx, rec) in enumerate(chunk):
            words = orig_word_lists[bi]
            n_words = len(words)
            wids = enc.word_ids(batch_index=bi)
            # Map each word to its FIRST subword's marginalized punctuation probs
            w_probs = [None] * n_words
            for ti, wid in enumerate(wids):
                if wid is None or wid >= n_words or w_probs[wid] is not None:
                    continue
                l = logits_batch[bi, ti]
                l = l - np.max(l)
                p = np.exp(l)
                p /= np.sum(p)
                # Marginalize casing bit: O=(0,1), ,=(2,3), .=(4,5), ?=(6,7), !=(8,9)
                w_probs[wid] = np.array(
                    [p[0] + p[1], p[2] + p[3], p[4] + p[5], p[6] + p[7], p[8] + p[9]],
                    dtype=np.float64,
                )

            # Fallback for any truncated tail word (never triggered for <=85 words, but safe)
            for wi in range(n_words):
                if w_probs[wi] is None:
                    w_probs[wi] = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

            source = rec.get("source", "")
            tau_end = 0.06 if source == "coral_read_aloud" else 0.20

            puncts = [""] * n_words
            for wi in range(n_words):
                mp = w_probs[wi]
                if not is_attachable_token(words[wi]):
                    puncts[wi] = ""
                    continue
                if wi < n_words - 1:
                    pred_idx = int(np.argmax(mp))
                    # Suppress low-confidence exclamation marks (model's weakest class, F1=0.27)
                    if pred_idx == 4 and mp[4] < 0.50:
                        mp_no_ex = mp.copy()
                        mp_no_ex[4] = -1.0
                        pred_idx = int(np.argmax(mp_no_ex))
                    puncts[wi] = punc_classes[pred_idx]
                else:
                    # Final word: NEVER emit trailing comma
                    p_end = float(mp[2] + mp[3] + mp[4])
                    mp_end_only = mp[2:5]  # ., ?, !
                    best_end = punc_classes[2 + int(np.argmax(mp_end_only))]
                    # Direct argmax among non-comma classes
                    mp_nocomma = mp.copy()
                    mp_nocomma[1] = -1.0
                    direct_idx = int(np.argmax(mp_nocomma))
                    if direct_idx >= 2:
                        if direct_idx == 4 and mp[4] < 0.50:
                            puncts[wi] = "." if mp[2] >= mp[3] else "?"
                        else:
                            puncts[wi] = punc_classes[direct_idx]
                    elif p_end >= tau_end and words[wi].lower() not in DA_NO_PROMOTE_END:
                        if best_end == "!" and mp[4] < 0.50:
                            best_end = "." if mp[2] >= mp[3] else "?"
                        puncts[wi] = best_end
                    else:
                        puncts[wi] = ""

            # Reconstruct text: preserve original proper nouns/acronyms, cap sentence-initial words
            out_words = []
            cap_next = True
            for wi, w in enumerate(words):
                w_out = safe_capitalize_first(w) if cap_next else w
                p = puncts[wi]
                out_words.append(w_out + p)
                cap_next = p in (".", "?", "!")

            results[orig_idx] = " ".join(out_words)

        if (start // batch_size) % 40 == 0 or start + batch_size >= n_total:
            done = min(start + batch_size, n_total)
            print(f"  [DA] processed {done}/{n_total} clips...", flush=True)

    return results


def restore_english_batch(
    model,
    tokenizer,
    rows_to_restore: list[dict],
    batch_size: int = 32,
    max_length: int = 256,
) -> list[str]:
    """Restore accented English punctuation & casing using oliverguhr/fullstop-punctuation-multilang-large."""
    n_total = len(rows_to_restore)
    results = [None] * n_total
    if n_total == 0:
        return results

    id2label = model.config.id2label
    indexed = sorted(enumerate(rows_to_restore), key=lambda x: len(x[1]["text"].split()))

    for start in range(0, n_total, batch_size):
        chunk = indexed[start : start + batch_size]
        orig_word_lists = [r["text"].split() for _, r in chunk]

        enc = tokenizer(
            orig_word_lists,
            is_split_into_words=True,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        with torch.no_grad():
            logits = model(**enc).logits  # [B, T, 6]: 0, ., ,, ?, -, :

        # Mask '-' (4) and ':' (5) so dictation emits crisp '.', ',', '?'
        logits[:, :, 4:] = -1e9
        preds_batch = logits.argmax(-1).tolist()

        for bi, (orig_idx, _rec) in enumerate(chunk):
            words = orig_word_lists[bi]
            n_words = len(words)
            wids = enc.word_ids(batch_index=bi)

            # Take LAST subword prediction for each word (matches deepmultilingualpunctuation)
            last_ti_for_word = {}
            for ti, wid in enumerate(wids):
                if wid is None or wid >= n_words:
                    continue
                last_ti_for_word[wid] = ti

            puncts = [""] * n_words
            for wi in range(n_words):
                if not is_attachable_token(words[wi]) or wi not in last_ti_for_word:
                    puncts[wi] = ""
                    continue
                ti = last_ti_for_word[wi]
                if wi < n_words - 1:
                    lab = id2label[preds_batch[bi][ti]]
                    puncts[wi] = "" if lab == "0" else lab
                else:
                    # Final word: disallow trailing comma (id 2)
                    l_last = logits[bi, ti].clone()
                    l_last[2] = -1e9
                    lab = id2label[int(l_last.argmax())]
                    puncts[wi] = "" if lab == "0" else lab

            # Polish: if model placed ',' right before an already-capitalized non-proper-noun
            # English sentence starter (from VoxPopuli stripped periods), upgrade ',' -> '.'
            for wi in range(n_words - 1):
                if puncts[wi] == ",":
                    nxt = words[wi + 1]
                    if nxt and nxt[0].isupper() and nxt.lower() in EN_CAP_SENTENCE_STARTERS:
                        puncts[wi] = "."

            # Reconstruct text: preserve all existing proper nouns/acronyms, cap sentence-initial words
            out_words = []
            cap_next = True
            for wi, w in enumerate(words):
                w_out = safe_capitalize_first(w) if cap_next else w
                p = puncts[wi]
                out_words.append(w_out + p)
                cap_next = p in (".", "?", "!")

            results[orig_idx] = " ".join(out_words)

        if (start // batch_size) % 20 == 0 or start + batch_size >= n_total:
            done = min(start + batch_size, n_total)
            print(f"  [EN] processed {done}/{n_total} clips...", flush=True)

    return results


def process_manifest(in_path: str, out_path: str, restore_fn, lang_tag: str) -> dict:
    assert os.path.abspath(in_path) != os.path.abspath(out_path), "Refusing to overwrite input!"
    t0 = time.time()
    rows = load_jsonl(in_path)

    unpunct_indices = [i for i, r in enumerate(rows) if not r.get("has_punctuation")]
    unpunct_rows = [rows[i] for i in unpunct_indices]

    restored_texts = restore_fn(unpunct_rows)

    pass_count = 0
    fallback_count = 0
    fallback_reasons = Counter()
    restored_map = {}

    for idx, orig_rec, cand_text in zip(unpunct_indices, unpunct_rows, restored_texts):
        orig_text = orig_rec["text"]
        ok, reason = verify_word_identity(orig_text, cand_text)
        if ok:
            pass_count += 1
            restored_map[idx] = (cand_text, True)
        else:
            fallback_count += 1
            fallback_reasons[reason] += 1
            restored_map[idx] = (orig_text, False)

    out_rows = []
    for i, r in enumerate(rows):
        new_r = dict(r)
        new_r["raw_text_orig"] = r["text"]
        if i in restored_map:
            new_text, ok = restored_map[i]
            new_r["text"] = new_text
            new_r["has_punctuation"] = bool(ok)
            new_r["punctuation_restored"] = bool(ok)
        else:
            new_r["punctuation_restored"] = False
        out_rows.append(new_r)

    # Independent re-verification pass over the entire output list before saving
    for r in out_rows:
        if r["punctuation_restored"]:
            ok, reason = verify_word_identity(r["raw_text_orig"], r["text"])
            if not ok:
                raise RuntimeError(f"Re-verification failed on {r['clip_id']}: {reason}")
        else:
            assert r["text"] == r["raw_text_orig"], f"Untouched row altered: {r['clip_id']}"

    save_jsonl_atomic(out_path, out_rows)
    elapsed = time.time() - t0

    # Gather rich summary stats
    restored_recs = [r for r in out_rows if r["punctuation_restored"]]
    with_any_punc = sum(1 for r in restored_recs if re.search(r"[.,?!]", r["text"]))
    with_end_punc = sum(1 for r in restored_recs if r["text"] and r["text"][-1] in ".?!")
    with_comma = sum(1 for r in restored_recs if "," in r["text"])
    with_qmark = sum(1 for r in restored_recs if "?" in r["text"])
    with_exclam = sum(1 for r in restored_recs if "!" in r["text"])
    with_cap_start = sum(1 for r in restored_recs if r["text"] and r["text"][0].isupper())
    by_src = Counter(r["source"] for r in restored_recs)

    stats = {
        "lang": lang_tag,
        "in_path": in_path,
        "out_path": out_path,
        "total_rows": len(out_rows),
        "untouched_rows": len(out_rows) - len(unpunct_indices),
        "target_unpunct_rows": len(unpunct_indices),
        "restored_pass": pass_count,
        "fallbacks": fallback_count,
        "fallback_reasons": dict(fallback_reasons),
        "word_identity_pass_rate": (100.0 * pass_count / len(unpunct_indices)) if unpunct_indices else 100.0,
        "with_any_punc": with_any_punc,
        "with_end_punc": with_end_punc,
        "with_comma": with_comma,
        "with_qmark": with_qmark,
        "with_exclam": with_exclam,
        "with_cap_start": with_cap_start,
        "by_source": dict(by_src),
        "elapsed_s": round(elapsed, 2),
    }

    print(
        f"[{lang_tag}] {os.path.basename(out_path)}: total={stats['total_rows']} | "
        f"restored={pass_count}/{len(unpunct_indices)} ({stats['word_identity_pass_rate']:.2f}% word-id pass, "
        f"fallbacks={fallback_count}) | any_punc={with_any_punc} ({100*with_any_punc/max(1,pass_count):.1f}%) | "
        f"end_punc={with_end_punc} ({100*with_end_punc/max(1,pass_count):.1f}%) | "
        f"comma={with_comma} | qmark={with_qmark} | exclam={with_exclam} | cap_start={with_cap_start} | {elapsed:.2f}s",
        flush=True,
    )
    return stats


def main():
    assert not torch.cuda.is_available(), "ERROR: CUDA must be disabled (CPU-ONLY constraint)!"
    torch.set_num_threads(16)
    t_all = time.time()
    all_stats = []

    # ================= PHASE 1: DANISH (syvai/danish-pnc ONNX FP32) =================
    print("=== PHASE 1: DANISH PUNCTUATION RESTORATION (syvai/danish-pnc ONNX-FP32, CPU-ONLY) ===", flush=True)
    t_da_load = time.time()
    da_repo = "syvai/danish-pnc"
    da_tok = AutoTokenizer.from_pretrained(da_repo, token=HF_TOKEN)
    da_onnx_path = hf_hub_download(da_repo, "pnc.onnx", token=HF_TOKEN)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 16
    so.inter_op_num_threads = 1
    da_sess = ort.InferenceSession(da_onnx_path, so, providers=["CPUExecutionProvider"])
    print(f"Loaded {da_repo} ONNX-FP32 on CPU in {time.time() - t_da_load:.2f}s", flush=True)

    # Sanity check: verify batched ONNX == unbatched ONNX on 16 real clips
    sample_da = [r for r in load_jsonl(DA_JOBS[0][0]) if not r.get("has_punctuation")][:16]
    b_res = restore_danish_batch(da_sess, da_tok, sample_da, batch_size=16)
    s_res = restore_danish_batch(da_sess, da_tok, sample_da, batch_size=1)
    assert b_res == s_res, "ONNX batched vs unbatched mismatch!"
    print("Verified ONNX-FP32 batched == unbatched (16/16 exact match).", flush=True)

    for in_p, out_p in DA_JOBS:
        st = process_manifest(
            in_p, out_p,
            lambda rs: restore_danish_batch(da_sess, da_tok, rs, batch_size=64),
            lang_tag="DA",
        )
        all_stats.append(st)

    # Free Danish model RAM before loading English model
    del da_sess, da_tok
    gc.collect()

    # ================= PHASE 2: ENGLISH (oliverguhr/fullstop-punctuation-multilang-large) =================
    print("\n=== PHASE 2: ACCENTED ENGLISH PUNCTUATION RESTORATION (oliverguhr/fullstop-punctuation-multilang-large, CPU-ONLY) ===", flush=True)
    t_en_load = time.time()
    en_repo = "oliverguhr/fullstop-punctuation-multilang-large"
    en_tok = AutoTokenizer.from_pretrained(en_repo, token=HF_TOKEN)
    en_model = AutoModelForTokenClassification.from_pretrained(en_repo, token=HF_TOKEN).eval()
    print(f"Loaded {en_repo} on CPU in {time.time() - t_en_load:.2f}s", flush=True)

    # Sanity check: batched == unbatched on 8 real clips
    sample_en = [r for r in load_jsonl(EN_JOBS[0][0]) if not r.get("has_punctuation")][:8]
    b_en = restore_english_batch(en_model, en_tok, sample_en, batch_size=8)
    s_en = restore_english_batch(en_model, en_tok, sample_en, batch_size=1)
    assert b_en == s_en, "English batched vs unbatched mismatch!"
    print("Verified English batched == unbatched (8/8 exact match).", flush=True)

    for in_p, out_p in EN_JOBS:
        st = process_manifest(
            in_p, out_p,
            lambda rs: restore_english_batch(en_model, en_tok, rs, batch_size=32),
            lang_tag="EN",
        )
        all_stats.append(st)

    del en_model, en_tok
    gc.collect()

    total_elapsed = time.time() - t_all
    print(f"\n=== ALL DONE IN {total_elapsed:.2f}s (CPU-ONLY) ===", flush=True)
    summary = {"total_elapsed_s": round(total_elapsed, 2), "manifests": all_stats}
    summary_path = os.path.expanduser("~/danglish-asr/logs/punctuation_restoration_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
