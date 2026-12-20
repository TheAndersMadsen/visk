#!/usr/bin/env python3
"""
Round-2 Hard-Negative Mining + 4-Teacher Super-Ensemble + LLM Judge Fusion Pipeline.

Mines the 7,296 UNUSED train podcast clips (~30.4 hours) from `train_clips.jsonl`
(strictly excluding `train_curated_6500.jsonl` and verifying 0 overlap with `val`/`test`)
through a resumable 3-stage pipeline:

  Stage 0 (`unused`):
    Extracts exact unused train clips (7,296 clips across all 20 train shows), verifies
    zero overlap with `train_curated_6500`, `val`, and `test` (clip_id, audio_path,
    episode_id, show_slug), and checks WAV existence on disk.

  Stage 1 (`scan` + `select`):
    Fast BF16 GPU scan (~5-10 min on GB10) using our trained v1 Turbo Danglish model
    (reusing encoder_outputs ONCE per batch across LID logits + <|da|> greedy decode +
    <|en|> greedy decode with token scores!), plus optional secondary `--ref-model`
    (e.g., `openai/whisper-large-v3`). Computes a composite hard-negative score combining:
      1. Confidence-gated `<|da|>` vs `<|en|>` self-disagreement (WER + clause-drop ratio)
      2. Decoder uncertainty (mean token entropy, low-confidence token fraction, avg logprob)
      3. English-term density & `<|en|>` term recovery (`en_terms(en) - en_terms(da)`) + LID p(en)
      4. Optional cross-model disagreement (`wer(v1_da, ref_auto)`)
      5. Speech quality gate (HQ duration/speech_ratio bonus; loop/boilerplate penalty)
    Selects the top 2,500 highest-value hard-negative / heavy-Danglish clips (~10.5h)
    stratified across all 20 train shows (`--min-per-show`, `--max-per-show`).

  Stage 2 (`teachers`):
    Runs a 4-Architecture Super-Ensemble via `run_teachers.py` (strictly 1 teacher on GPU at a time):
      1. `danish-foundation-models/edda-v0.2` (Whisper Turbo Danish)
      2. `openai/whisper-large-v3` (Whisper Large Multilingual + selective `whisper_v3_en`)
      3. `syvai/hviske-v6` (RoPE-Whisper + Qwen3-0.6B Audio-LLM)
      4. `syvai/hviske-v5.3` (2.0B Cohere Conformer — 4th independent architecture)

  Stage 3 (`fuse`):
    Feeds all 4 teacher hypotheses into `danish-foundation-models/munin-qwen3.5-9B` via
    `fuse_and_filter_danglish.py` to produce:
      `~/danglish-asr/data/podcasts/fused/train_hard_negatives/accepted_hard_negatives.jsonl`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fuse_and_filter_danglish import (  # noqa: E402
    DANGLISH_INFLECTION_RE,
    ENGLISH_MULTIWORD_PHRASES,
    ENGLISH_TECH_BUSINESS_TERMS,
    check_text_quality,
    detect_repetition_loop,
    score_danglish,
)
from run_teachers import (  # noqa: E402
    MAX_CLIP_SAMPLES,
    SAMPLE_RATE,
    WHISPER_IGNORE_PATTERNS,
    load_audio_16k,
    load_existing_teacher_jsonl,
    normalize_text,
    release_cuda,
    resolve_repo_dir,
    word_error_rate,
)

DEFAULT_ROOT = Path.home() / "danglish-asr"
DEFAULT_MANIFEST_DIR = DEFAULT_ROOT / "data/podcasts/manifests"
DEFAULT_WORK_DIR = DEFAULT_ROOT / "data/podcasts/hard_negatives"
DEFAULT_TEACHERS_DIR = DEFAULT_ROOT / "data/podcasts/teachers/train_hard_negatives"
DEFAULT_FUSED_DIR = DEFAULT_ROOT / "data/podcasts/fused/train_hard_negatives"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl_atomic(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def is_hq_clip(clip: Dict[str, Any]) -> bool:
    dur = float(clip.get("duration_s") or 0.0)
    sr = float(clip.get("speech_ratio") or 0.0)
    return 5.0 <= dur <= 22.0 and sr >= 0.70


def extract_unused_pool(
    *,
    train_manifest: Path,
    exclude_manifest: Path,
    val_manifest: Path,
    test_manifest: Path,
    out_manifest: Path,
    summary_path: Path,
    check_wavs: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Subtract `exclude_manifest` (train_curated_6500.jsonl) from `train_manifest` (train_clips.jsonl)
    and enforce strict zero-leakage invariants against exclude/val/test.
    """
    train_rows = load_jsonl(train_manifest)
    exclude_rows = load_jsonl(exclude_manifest)
    val_rows = load_jsonl(val_manifest)
    test_rows = load_jsonl(test_manifest)

    excl_ids = {r["clip_id"] for r in exclude_rows}
    excl_paths = {r["audio_path"] for r in exclude_rows}

    unused = [r for r in train_rows if r["clip_id"] not in excl_ids]
    unused.sort(key=lambda r: r["clip_id"])

    unused_ids = {r["clip_id"] for r in unused}
    unused_paths = {r["audio_path"] for r in unused}
    unused_eps = {r.get("episode_id") for r in unused if r.get("episode_id")}
    unused_shows = {r.get("show_slug") for r in unused if r.get("show_slug")}

    # Strict invariants
    assert len(unused_ids) == len(unused), "Duplicate clip_id in unused train pool!"
    assert len(unused_paths) == len(unused), "Duplicate audio_path in unused train pool!"
    assert not (unused_ids & excl_ids), f"Clip overlap with exclude manifest: {len(unused_ids & excl_ids)}"
    assert not (unused_paths & excl_paths), f"Audio path overlap with exclude manifest: {len(unused_paths & excl_paths)}"

    for split_name, other_rows in (("val", val_rows), ("test", test_rows)):
        o_ids = {r["clip_id"] for r in other_rows}
        o_paths = {r["audio_path"] for r in other_rows}
        o_eps = {r.get("episode_id") for r in other_rows if r.get("episode_id")}
        o_shows = {r.get("show_slug") for r in other_rows if r.get("show_slug")}
        assert not (unused_ids & o_ids), f"Clip overlap with {split_name}!"
        assert not (unused_paths & o_paths), f"Audio path overlap with {split_name}!"
        assert not (unused_eps & o_eps), f"Episode overlap with {split_name}!"
        assert not (unused_shows & o_shows), f"Show overlap with {split_name}: {unused_shows & o_shows}"

    missing_wavs: List[str] = []
    if check_wavs:
        missing_wavs = [r["audio_path"] for r in unused if not Path(r["audio_path"]).exists()]
        assert not missing_wavs, f"Missing {len(missing_wavs)} WAV files! Sample: {missing_wavs[:3]}"

    write_jsonl_atomic(out_manifest, unused)

    by_show: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in unused:
        by_show[str(r.get("show_slug") or "unknown")].append(r)

    total_hours = sum(float(r.get("duration_s") or 0.0) for r in unused) / 3600.0
    hq_count = sum(1 for r in unused if is_hq_clip(r))
    summary = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "train_total": len(train_rows),
        "excluded_curated": len(exclude_rows),
        "unused_clips": len(unused),
        "unused_hours": round(total_hours, 3),
        "unused_hq_clips": hq_count,
        "shows_count": len(by_show),
        "episodes_count": len(unused_eps),
        "overlaps": {
            "exclude_clip_id": 0,
            "exclude_audio_path": 0,
            "val_clip_id": 0,
            "val_show_slug": 0,
            "test_clip_id": 0,
            "test_show_slug": 0,
        },
        "all_wavs_exist": check_wavs and len(missing_wavs) == 0,
        "out_manifest": str(out_manifest),
        "per_show": {
            slug: {
                "clips": len(clips),
                "hq_clips": sum(1 for c in clips if is_hq_clip(c)),
                "hours": round(sum(float(c.get("duration_s") or 0.0) for c in clips) / 3600.0, 3),
            }
            for slug, clips in sorted(by_show.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return unused, summary


def _extract_en_term_set(text: str) -> Set[str]:
    norm = normalize_text(text)
    toks = norm.split()
    terms: Set[str] = set()
    padded = f" {norm} "
    for phrase in ENGLISH_MULTIWORD_PHRASES:
        if f" {phrase} " in padded:
            terms.add(phrase)
    for tok in toks:
        if len(tok) <= 1:
            continue
        if tok in ENGLISH_TECH_BUSINESS_TERMS or DANGLISH_INFLECTION_RE.match(tok):
            terms.add(tok)
    return terms


def compute_generation_token_stats(
    sequences: torch.Tensor,
    scores: Sequence[torch.Tensor],
    *,
    special_ids: Set[int],
    eot_id: Optional[int],
    pad_id: Optional[int],
) -> List[Dict[str, float]]:
    """
    Compute per-sample avg_logprob, mean_entropy, and low_conf_frac (p < 0.5) from
    greedy `model.generate(..., return_dict_in_generate=True, output_scores=True)`.
    """
    batch_size = sequences.shape[0]
    n_steps = len(scores)
    if n_steps == 0:
        return [
            {"avg_logprob": -1.5, "mean_entropy": 1.5, "low_conf_frac": 1.0, "n_tokens": 0}
            for _ in range(batch_size)
        ]

    # Align generated token IDs with the n_steps score tensors (the final n_steps tokens of sequences)
    gen_tokens = sequences[:, -n_steps:]
    logprob_sums = [0.0] * batch_size
    entropy_sums = [0.0] * batch_size
    low_conf_counts = [0] * batch_size
    tok_counts = [0] * batch_size
    finished = [False] * batch_size

    for step_idx, logits in enumerate(scores):
        logits_f32 = logits.float()
        log_probs = F.log_softmax(logits_f32, dim=-1)
        probs = log_probs.exp()
        # Numerically safe Shannon entropy per batch element
        ent = -(probs * torch.clamp(log_probs, min=-50.0)).sum(dim=-1)
        step_toks = gen_tokens[:, step_idx]
        chosen_lp = log_probs.gather(1, step_toks.unsqueeze(1)).squeeze(1)

        step_toks_cpu = step_toks.detach().cpu().tolist()
        chosen_lp_cpu = chosen_lp.detach().cpu().tolist()
        ent_cpu = ent.detach().cpu().tolist()

        for b in range(batch_size):
            if finished[b]:
                continue
            tid = int(step_toks_cpu[b])
            if (eot_id is not None and tid == eot_id) or (pad_id is not None and tid == pad_id):
                finished[b] = True
                continue
            if tid in special_ids:
                continue
            lp = float(chosen_lp_cpu[b])
            if not math.isfinite(lp):
                continue
            h = float(ent_cpu[b])
            if not math.isfinite(h):
                h = 0.0
            logprob_sums[b] += lp
            entropy_sums[b] += max(0.0, h)
            if math.exp(lp) < 0.50:
                low_conf_counts[b] += 1
            tok_counts[b] += 1

    out: List[Dict[str, float]] = []
    for b in range(batch_size):
        cnt = tok_counts[b]
        if cnt == 0:
            out.append({"avg_logprob": -1.5, "mean_entropy": 1.5, "low_conf_frac": 1.0, "n_tokens": 0})
        else:
            out.append(
                {
                    "avg_logprob": round(logprob_sums[b] / cnt, 4),
                    "mean_entropy": round(entropy_sums[b] / cnt, 4),
                    "low_conf_frac": round(low_conf_counts[b] / cnt, 4),
                    "n_tokens": cnt,
                }
            )
    return out


def extract_lid_probs_from_encoder(
    model: WhisperForConditionalGeneration,
    encoder_hidden: torch.Tensor,
    *,
    sot_id: int,
    lang_to_id: Dict[str, int],
) -> List[Dict[str, Any]]:
    """
    Single forward step from `<|startoftranscript|>` reusing `encoder_hidden` to obtain
    exact p(da), p(en), LID entropy, and top detected language without re-running encoder.
    """
    batch_size = encoder_hidden.shape[0]
    device = encoder_hidden.device
    id_to_lang = {int(v): k.strip("<|>") for k, v in lang_to_id.items()}
    lang_ids = sorted(id_to_lang.keys())
    lang_ids_tensor = torch.tensor(lang_ids, dtype=torch.long, device=device)

    dec_in = torch.full((batch_size, 1), sot_id, dtype=torch.long, device=device)
    enc_out = BaseModelOutput(last_hidden_state=encoder_hidden)
    out = model(encoder_outputs=enc_out, decoder_input_ids=dec_in, use_cache=False)
    logits = out.logits[:, 0, :].float()
    lang_logits = logits.index_select(dim=-1, index=lang_ids_tensor)
    lang_probs = F.softmax(lang_logits, dim=-1)
    lang_log_probs = F.log_softmax(lang_logits, dim=-1)
    lid_ent = -(lang_probs * torch.clamp(lang_log_probs, min=-50.0)).sum(dim=-1)

    da_tid = lang_to_id.get("<|da|>")
    en_tid = lang_to_id.get("<|en|>")
    tid_to_pos = {tid: idx for idx, tid in enumerate(lang_ids)}
    da_pos = tid_to_pos.get(int(da_tid)) if da_tid is not None else None
    en_pos = tid_to_pos.get(int(en_tid)) if en_tid is not None else None

    top_pos = lang_probs.argmax(dim=-1).detach().cpu().tolist()
    probs_cpu = lang_probs.detach().cpu()
    ent_cpu = lid_ent.detach().cpu().tolist()

    results: List[Dict[str, Any]] = []
    for b in range(batch_size):
        p_da = float(probs_cpu[b, da_pos].item()) if da_pos is not None else 0.0
        p_en = float(probs_cpu[b, en_pos].item()) if en_pos is not None else 0.0
        det_lang = id_to_lang[lang_ids[int(top_pos[b])]]
        results.append(
            {
                "detected_lang": det_lang,
                "p_da": round(p_da, 5),
                "p_en": round(p_en, 5),
                "lid_entropy": round(max(0.0, float(ent_cpu[b])), 4),
            }
        )
    return results


def compute_hard_negative_score(
    clip: Dict[str, Any],
    v1_rec: Dict[str, Any],
    ref_rec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Pure, deterministic composite hard-negative scorer for Danglish ASR mining.

    High scores correspond to clean speech clips where v1 Turbo Danglish shows:
      - genuine `<|da|>` vs `<|en|>` self-disagreement (confidence-gated so pure Danish
        where `<|en|>` hallucinates low-confidence gibberish is NOT falsely boosted),
      - high decoder uncertainty (entropy / low-confidence token rate / avg_logprob deficit),
      - dense English/Danglish vocabulary or English terms recovered by `<|en|>` that `<|da|>` missed,
      - LID ambiguity (`p_en`, `lid_entropy`),
      - optional cross-model disagreement vs `openai/whisper-large-v3`.
    """
    text_da = (v1_rec.get("text_da") or "").strip()
    text_en = (v1_rec.get("text_en") or "").strip()
    dur_s = float(clip.get("duration_s") or v1_rec.get("duration_s") or 0.0)
    speech_ratio = float(clip.get("speech_ratio") or 0.0)

    avg_lp_da = float(v1_rec.get("avg_logprob_da", -0.35))
    mean_ent_da = float(v1_rec.get("mean_entropy_da", 0.35))
    low_conf_da = float(v1_rec.get("low_conf_frac_da", 0.10))
    avg_lp_en = float(v1_rec.get("avg_logprob_en", -0.90))
    p_en = float(v1_rec.get("p_en", 0.0))
    lid_ent = float(v1_rec.get("lid_entropy", 0.0))
    det_lang = v1_rec.get("detected_lang") or "da"

    # 1. Self-disagreement between <|da|> and <|en|> (confidence-gated)
    da_en_wer = word_error_rate(text_da, text_en) if (text_da and text_en) else 0.0
    n_da = len(normalize_text(text_da).split())
    n_en = len(normalize_text(text_en).split())
    len_drop = (1.0 - min(n_da, n_en) / max(n_da, n_en)) if max(n_da, n_en) >= 5 else 0.0

    # Gate <|da|> vs <|en|> disagreement by how confident <|en|> is relative to <|da|>.
    # On pure Danish, avg_lp_en << avg_lp_da (gap ~ -0.6 to -1.2 -> plausibility ~ 0).
    # On real Danglish/code-switch, gap >= -0.35 (plausibility rises smoothly toward 1.0).
    logprob_gap = avg_lp_en - avg_lp_da
    en_plausibility = min(1.0, max(0.0, (logprob_gap + 0.45) / 0.50))
    # Also allow mild plausibility boost when LID itself sees non-trivial English probability
    if p_en >= 0.05:
        en_plausibility = max(en_plausibility, min(1.0, p_en * 3.0))

    self_disagree_signal = min(1.0, (0.75 * min(1.0, da_en_wer) + 0.25 * len_drop) * en_plausibility)

    # 2. Decoder uncertainty on <|da|>
    ent_norm = min(1.0, max(0.0, mean_ent_da / 1.40))
    lp_deficit = min(1.0, max(0.0, (-avg_lp_da - 0.15) / 0.65))
    uncertainty_signal = min(1.0, 0.45 * ent_norm + 0.35 * min(1.0, max(0.0, low_conf_da)) + 0.20 * lp_deficit)

    # 3. English-term density & <|en|> term recovery (terms <|en|> heard that <|da|> mangled!)
    da_en_terms = _extract_en_term_set(text_da)
    en_en_terms = _extract_en_term_set(text_en)
    recovered_en_terms = sorted(en_en_terms - da_en_terms)
    recovery_bonus = min(1.0, len(recovered_en_terms) / 3.0) * max(0.35, en_plausibility)

    ref_text = (ref_rec or {}).get("text", "").strip() if ref_rec else ""
    ref_lang = (ref_rec or {}).get("detected_lang") if ref_rec else None
    # Note: pass text_da (+ optional auto-detect ref_text) to score_danglish — NOT forced-English
    # text_en — because score_danglish counts Danish tokens on the longest text in its input list.
    texts_for_dg = [t for t in (text_da, ref_text) if t]
    dscore = score_danglish(
        texts_for_dg,
        wv3_lang=ref_lang or det_lang,
        wer_edda_whisper=word_error_rate(text_da, ref_text) if (text_da and ref_text) else None,
    )
    # Treat clip as likely Danglish if score_danglish fires OR if <|en|> confidently recovers EN terms on Danish speech
    is_likely_dg = bool(
        dscore["is_likely_danglish"]
        or (dscore["da_token_count"] >= 2 and len(recovered_en_terms) >= 1 and en_plausibility >= 0.35)
    )
    danglish_signal = min(
        1.0,
        0.55 * float(dscore["danglish_score"])
        + 0.30 * recovery_bonus
        + 0.15 * min(1.0, len(da_en_terms) / 4.0),
    )

    # 4. LID ambiguity / English detection
    lid_signal = min(1.0, 0.65 * min(1.0, p_en / 0.25) + 0.35 * min(1.0, lid_ent / 0.70))

    # 5. Optional cross-model disagreement vs whisper-large-v3
    ref_wer: Optional[float] = None
    ref_signal = 0.0
    if ref_text and text_da:
        ref_wer = word_error_rate(text_da, ref_text)
        ref_lang_bonus = 1.0 if (ref_lang and ref_lang != "da") else 0.0
        ref_signal = min(1.0, 0.78 * min(1.0, ref_wer / 0.45) + 0.22 * ref_lang_bonus)

    if ref_rec is not None and ref_text:
        raw_score = (
            0.24 * self_disagree_signal
            + 0.22 * uncertainty_signal
            + 0.26 * danglish_signal
            + 0.10 * lid_signal
            + 0.18 * ref_signal
        )
    else:
        raw_score = (
            0.30 * self_disagree_signal
            + 0.26 * uncertainty_signal
            + 0.32 * danglish_signal
            + 0.12 * lid_signal
        )

    # 6. Speech & transcript quality gate (avoid mining silence/jingles/looping garbage)
    q_err = check_text_quality(text_da, dur_s if dur_s > 0 else None) if text_da else "empty_transcript"
    rep_da = detect_repetition_loop(text_da) if text_da else []
    if not text_da or rep_da or (q_err and q_err.startswith(("hallucination_boilerplate", "runaway_rate", "empty"))):
        quality_mult = 0.10
    elif is_hq_clip(clip):
        quality_mult = 1.0
    elif 3.0 <= dur_s <= 28.0 and speech_ratio >= 0.50:
        quality_mult = 0.70
    else:
        quality_mult = 0.25

    final_score = round(raw_score * quality_mult, 5)
    return {
        "hard_negative_score": final_score,
        "raw_score": round(raw_score, 5),
        "quality_mult": quality_mult,
        "quality_issue": q_err,
        "signals": {
            "self_disagree": round(self_disagree_signal, 4),
            "uncertainty": round(uncertainty_signal, 4),
            "danglish": round(danglish_signal, 4),
            "lid": round(lid_signal, 4),
            "ref_disagree": round(ref_signal, 4) if ref_wer is not None else None,
            "da_en_wer": round(da_en_wer, 4),
            "da_en_len_drop": round(len_drop, 4),
            "logprob_gap": round(logprob_gap, 4),
            "en_plausibility": round(en_plausibility, 4),
            "ref_wer": round(ref_wer, 4) if ref_wer is not None else None,
            "en_terms_da": sorted(da_en_terms)[:15],
            "en_terms_recovered_by_en": recovered_en_terms[:15],
            "danglish_score": dscore["danglish_score"],
            "is_likely_danglish": is_likely_dg,
        },
    }


def run_stage1_v1_scan(
    rows: List[Dict[str, Any]],
    *,
    v1_model_id: str,
    out_jsonl: Path,
    batch_size: int = 32,
    max_new_tokens: int = 224,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Dict[str, Any]]:
    """
    Fast resumable BF16 scan of unused clips with trained v1 Turbo Danglish model.
    Runs the encoder ONCE per batch and shares encoder_outputs across LID + <|da|> + <|en|>.
    """
    done = load_existing_teacher_jsonl(out_jsonl)
    todo = sorted([r for r in rows if r["clip_id"] not in done], key=lambda r: float(r.get("duration_s") or 15.0))
    print(
        f"[stage1:v1_scan] total={len(rows)}, cached={len(rows) - len(todo)}, todo={len(todo)} "
        f"(model={v1_model_id}, bs={batch_size}, device={device}, dtype={dtype})",
        flush=True,
    )
    if not todo:
        return done

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model_dir = resolve_repo_dir(v1_model_id, ignore_patterns=WHISPER_IGNORE_PATTERNS)
    processor = WhisperProcessor.from_pretrained(str(model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(
        str(model_dir),
        dtype=dtype,
        attn_implementation="sdpa",
    )
    model.eval()
    model.generation_config.forced_decoder_ids = None
    model.generation_config.max_length = None
    model.to(device)

    lang_to_id = getattr(model.generation_config, "lang_to_id", None) or {}
    sot_id = int(
        getattr(model.generation_config, "decoder_start_token_id", None)
        or processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    )
    eot_id = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(eot_id, list):
        eot_id = eot_id[0]
    pad_id = getattr(model.generation_config, "pad_token_id", None)
    special_ids = set(processor.tokenizer.all_special_ids)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_processed = 0
    total_audio_s = 0.0

    with out_jsonl.open("a", encoding="utf-8") as fout:
        pbar = tqdm(range(0, len(todo), batch_size), desc="stage1:v1_scan", unit="batch")
        for start in pbar:
            batch_rows = todo[start : start + batch_size]
            valid_rows: List[Dict[str, Any]] = []
            waves: List[np.ndarray] = []
            durs: List[float] = []

            for r in batch_rows:
                try:
                    w, dur_s = load_audio_16k(r["audio_path"], max_samples=MAX_CLIP_SAMPLES)
                    if len(w) == 0:
                        raise ValueError("empty audio")
                    valid_rows.append(r)
                    waves.append(w)
                    durs.append(dur_s)
                    total_audio_s += dur_s
                except Exception as exc:
                    rec = {
                        "clip_id": r["clip_id"],
                        "duration_s": r.get("duration_s"),
                        "text_da": "",
                        "text_en": "",
                        "error": str(exc),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[r["clip_id"]] = rec
                    n_processed += 1

            if not valid_rows:
                fout.flush()
                continue

            fe_out = processor.feature_extractor(
                waves,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
            )
            feats = fe_out.input_features.to(device=device, dtype=dtype)
            attn_mask = fe_out.attention_mask.to(device=device)

            with torch.inference_mode():
                # 1. Run encoder ONCE per batch
                enc_out = model.get_encoder()(input_features=feats)
                enc_hidden = enc_out.last_hidden_state

                # 2. Extract exact LID probabilities (p_da, p_en, lid_entropy)
                lid_stats = extract_lid_probs_from_encoder(
                    model,
                    enc_hidden,
                    sot_id=sot_id,
                    lang_to_id=lang_to_id,
                )

                # 3. Greedy <|da|> decode with token scores (reusing encoder_outputs!)
                out_da = model.generate(
                    encoder_outputs=BaseModelOutput(last_hidden_state=enc_hidden),
                    attention_mask=attn_mask,
                    language="da",
                    task="transcribe",
                    num_beams=1,
                    do_sample=False,
                    return_timestamps=False,
                    max_new_tokens=max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

                # 4. Greedy <|en|> decode with token scores (reusing SAME encoder_outputs!)
                out_en = model.generate(
                    encoder_outputs=BaseModelOutput(last_hidden_state=enc_hidden),
                    attention_mask=attn_mask,
                    language="en",
                    task="transcribe",
                    num_beams=1,
                    do_sample=False,
                    return_timestamps=False,
                    max_new_tokens=max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            texts_da = processor.tokenizer.batch_decode(
                out_da.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            texts_en = processor.tokenizer.batch_decode(
                out_en.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            stats_da = compute_generation_token_stats(
                out_da.sequences, out_da.scores, special_ids=special_ids, eot_id=eot_id, pad_id=pad_id
            )
            stats_en = compute_generation_token_stats(
                out_en.sequences, out_en.scores, special_ids=special_ids, eot_id=eot_id, pad_id=pad_id
            )

            for r, dur_s, lid, t_da, t_en, s_da, s_en in zip(
                valid_rows, durs, lid_stats, texts_da, texts_en, stats_da, stats_en
            ):
                rec = {
                    "clip_id": r["clip_id"],
                    "duration_s": round(dur_s, 3),
                    "detected_lang": lid["detected_lang"],
                    "p_da": lid["p_da"],
                    "p_en": lid["p_en"],
                    "lid_entropy": lid["lid_entropy"],
                    "text_da": t_da.strip(),
                    "avg_logprob_da": s_da["avg_logprob"],
                    "mean_entropy_da": s_da["mean_entropy"],
                    "low_conf_frac_da": s_da["low_conf_frac"],
                    "n_tokens_da": s_da["n_tokens"],
                    "text_en": t_en.strip(),
                    "avg_logprob_en": s_en["avg_logprob"],
                    "mean_entropy_en": s_en["mean_entropy"],
                    "low_conf_frac_en": s_en["low_conf_frac"],
                    "n_tokens_en": s_en["n_tokens"],
                    "error": None,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[r["clip_id"]] = rec
                n_processed += 1

            fout.flush()
            del feats, attn_mask, enc_out, enc_hidden, out_da, out_en

    elapsed = time.time() - t0
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else None
    )
    print(
        f"[stage1:v1_scan] finished {n_processed} clips ({total_audio_s:.1f}s audio) in {elapsed:.1f}s "
        f"({total_audio_s / max(elapsed, 1e-6):.1f}x RTFx, peak_vram={peak_vram_gb} GB)",
        flush=True,
    )
    release_cuda(model, processor)
    return done


def run_stage1_ref_scan(
    rows: List[Dict[str, Any]],
    *,
    ref_model_id: str,
    out_jsonl: Path,
    batch_size: int = 24,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Dict[str, Any]]:
    """Optional secondary cross-model scan (e.g., openai/whisper-large-v3 auto-detect greedy)."""
    from run_teachers import run_whisper_teacher

    done, _ = run_whisper_teacher(
        "ref_scan",
        ref_model_id,
        rows,
        out_jsonl,
        language=None,
        batch_size=batch_size,
        num_beams=1,
        device=device,
        dtype=dtype,
    )
    return done


def select_top_hard_negatives(
    unused_rows: List[Dict[str, Any]],
    v1_scan_map: Dict[str, Dict[str, Any]],
    *,
    ref_scan_map: Optional[Dict[str, Dict[str, Any]]] = None,
    top_k: int = 2500,
    min_per_show: int = 25,
    max_per_show: int = 260,
    exclude_ids: Optional[Set[str]] = None,
    val_ids: Optional[Set[str]] = None,
    test_ids: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Score all unused clips and select top-K highest-value hard negatives balanced across all 20 shows.
    """
    scored: List[Dict[str, Any]] = []
    for r in unused_rows:
        cid = r["clip_id"]
        v1_rec = v1_scan_map.get(cid)
        if not v1_rec:
            continue
        ref_rec = (ref_scan_map or {}).get(cid)
        score_info = compute_hard_negative_score(r, v1_rec, ref_rec)
        rec = dict(r)
        rec["hard_negative"] = score_info
        rec["hard_negative_score"] = score_info["hard_negative_score"]
        rec["v1_scan_preview"] = {
            "detected_lang": v1_rec.get("detected_lang"),
            "p_en": v1_rec.get("p_en"),
            "avg_logprob_da": v1_rec.get("avg_logprob_da"),
            "mean_entropy_da": v1_rec.get("mean_entropy_da"),
            "text_da": (v1_rec.get("text_da") or "")[:300],
            "text_en": (v1_rec.get("text_en") or "")[:300],
        }
        scored.append(rec)

    by_show: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in scored:
        by_show[str(rec.get("show_slug") or "unknown")].append(rec)

    for slug in by_show:
        by_show[slug].sort(
            key=lambda x: (
                0 if is_hq_clip(x) else 1,
                -float(x["hard_negative_score"]),
                x["clip_id"],
            )
        )

    target_k = min(top_k, len(scored))
    selected: List[Dict[str, Any]] = []
    selected_ids: Set[str] = set()
    show_counts: Counter = Counter()

    # Phase A: Guarantee floor coverage across every show
    for slug in sorted(by_show.keys()):
        pool = by_show[slug]
        floor = min(min_per_show, max_per_show, len(pool))
        for rec in pool[:floor]:
            if len(selected) >= target_k:
                break
            selected.append(rec)
            selected_ids.add(rec["clip_id"])
            show_counts[slug] += 1

    # Phase B: Fill remaining budget globally by highest hard_negative_score respecting max_per_show
    remaining_pool = [rec for rec in scored if rec["clip_id"] not in selected_ids]
    remaining_pool.sort(key=lambda x: (-float(x["hard_negative_score"]), x["clip_id"]))

    for rec in remaining_pool:
        if len(selected) >= target_k:
            break
        slug = str(rec.get("show_slug") or "unknown")
        if show_counts[slug] >= max_per_show:
            continue
        selected.append(rec)
        selected_ids.add(rec["clip_id"])
        show_counts[slug] += 1

    # Phase C: Fallback if max_per_show prevented reaching target_k
    if len(selected) < target_k:
        for rec in remaining_pool:
            if len(selected) >= target_k:
                break
            if rec["clip_id"] in selected_ids:
                continue
            slug = str(rec.get("show_slug") or "unknown")
            selected.append(rec)
            selected_ids.add(rec["clip_id"])
            show_counts[slug] += 1

    # Sort deterministically by descending hard_negative_score then clip_id
    selected.sort(key=lambda x: (-float(x["hard_negative_score"]), x["clip_id"]))

    # Final leakage assertions
    assert len(selected_ids) == len(selected), "Duplicate clip_id in selected top-K!"
    if exclude_ids:
        assert not (selected_ids & exclude_ids), "Selected top-K overlaps train_curated_6500!"
    if val_ids:
        assert not (selected_ids & val_ids), "Selected top-K overlaps val!"
    if test_ids:
        assert not (selected_ids & test_ids), "Selected top-K overlaps test!"

    scores_arr = sorted(float(x["hard_negative_score"]) for x in selected)
    total_hours = sum(float(x.get("duration_s") or 0.0) for x in selected) / 3600.0
    hq_sel = sum(1 for x in selected if is_hq_clip(x))
    dg_sel = sum(1 for x in selected if x["hard_negative"]["signals"]["is_likely_danglish"])
    en_term_freq: Counter = Counter()
    for x in selected:
        for t in x["hard_negative"]["signals"]["en_terms_da"]:
            en_term_freq[t] += 1
        for t in x["hard_negative"]["signals"]["en_terms_recovered_by_en"]:
            en_term_freq[t] += 1

    def _pct(arr: List[float], q: float) -> float:
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, max(0, int(round(q * (len(arr) - 1)))))
        return round(arr[idx], 4)

    summary = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "scored_pool": len(scored),
        "selected_clips": len(selected),
        "selected_hours": round(total_hours, 3),
        "selected_hq_clips": hq_sel,
        "selected_hq_pct": round(100.0 * hq_sel / max(len(selected), 1), 2),
        "selected_likely_danglish": dg_sel,
        "selected_likely_danglish_pct": round(100.0 * dg_sel / max(len(selected), 1), 2),
        "shows_covered": len(show_counts),
        "score_quantiles": {
            "min": _pct(scores_arr, 0.0),
            "p25": _pct(scores_arr, 0.25),
            "median": _pct(scores_arr, 0.50),
            "p75": _pct(scores_arr, 0.75),
            "max": _pct(scores_arr, 1.0),
        },
        "top_english_terms": en_term_freq.most_common(30),
        "per_show": {
            slug: {
                "selected": show_counts[slug],
                "available": len(by_show[slug]),
                "hours": round(
                    sum(float(x.get("duration_s") or 0.0) for x in selected if x.get("show_slug") == slug) / 3600.0, 3
                ),
            }
            for slug in sorted(by_show.keys(), key=lambda s: (-show_counts[s], s))
        },
    }
    return selected, scored, summary


def run_subprocess_checked(cmd: List[str], label: str) -> None:
    print(f"[{label}] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] Command failed with exit code {proc.returncode}")


def run_cpu_dry_run(args: argparse.Namespace) -> None:
    """
    Comprehensive CPU-only verification (0 GPU VRAM touched):
      1. Extracts real unused pool from train_clips.jsonl - train_curated_6500.jsonl,
         asserting exact 7,296 clips, 20 shows, 0 overlap with curated_6500/val/test, and WAV existence.
      2. Unit-tests `compute_hard_negative_score` on realistic Danglish vs Pure-Danish vs Loop cases.
      3. Unit-tests `select_top_hard_negatives` across all 7,296 real unused clips with deterministic
         synthetic scan records -> verifies exact K=2,500 selection across all 20 shows & 0 leakage.
      4. Unit-tests 4-teacher (`edda`, `whisper_v3`, `hviske_v6`, `hviske_v5_3`) fusion via
         `fuse_and_filter_danglish.py --skip-llm --accepted-filename accepted_hard_negatives.jsonl`
         in a temporary directory, plus verifies `hviske_v5_3` registration in `run_teachers.py`.
    """
    print("=== [DRY-RUN] CPU-Only End-to-End Verification (0 GPU VRAM) ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="hn_dryrun_") as td:
        tmp_dir = Path(td)
        unused_path = tmp_dir / "unused_train_clips.jsonl"
        unused_sum_path = tmp_dir / "unused_summary.json"

        unused, u_sum = extract_unused_pool(
            train_manifest=Path(args.train_manifest).expanduser().resolve(),
            exclude_manifest=Path(args.exclude_manifest).expanduser().resolve(),
            val_manifest=Path(args.val_manifest).expanduser().resolve(),
            test_manifest=Path(args.test_manifest).expanduser().resolve(),
            out_manifest=unused_path,
            summary_path=unused_sum_path,
            check_wavs=not args.skip_wav_check,
        )
        print(
            f"[DRY-RUN 1/4] Unused pool OK: train_total={u_sum['train_total']}, "
            f"excluded={u_sum['excluded_curated']}, unused={u_sum['unused_clips']} "
            f"({u_sum['unused_hours']}h, {u_sum['unused_hq_clips']} HQ, {u_sum['shows_count']} shows), "
            f"overlaps=0, all_wavs_exist={u_sum['all_wavs_exist']}",
            flush=True,
        )
        assert u_sum["unused_clips"] == 7296, f"Expected 7296 unused clips, got {u_sum['unused_clips']}"
        assert u_sum["shows_count"] == 20, f"Expected 20 train shows, got {u_sum['shows_count']}"

        # 2. Scorer ranking unit test
        sample_clip = {"duration_s": 14.0, "speech_ratio": 0.92, "show_slug": "verbos"}
        s_pure_da = compute_hard_negative_score(
            sample_clip,
            {
                "detected_lang": "da",
                "p_da": 0.999,
                "p_en": 0.0005,
                "lid_entropy": 0.01,
                "text_da": "Vi mødes i morgen klokken ti på kontoret og snakker om planen.",
                "avg_logprob_da": -0.10,
                "mean_entropy_da": 0.12,
                "low_conf_frac_da": 0.02,
                "text_en": "We met tomorrow clock ten on contour and snack about plan.",
                "avg_logprob_en": -0.95,
                "mean_entropy_en": 1.40,
            },
        )
        s_hard_dg = compute_hard_negative_score(
            sample_clip,
            {
                "detected_lang": "da",
                "p_da": 0.82,
                "p_en": 0.17,
                "lid_entropy": 0.48,
                "text_da": "Jeg skal lige pushe min branch til GitHub og lave en pulverikvast før staging deployment.",
                "avg_logprob_da": -0.42,
                "mean_entropy_da": 0.85,
                "low_conf_frac_da": 0.28,
                "text_en": "I just need to push my branch to GitHub and make a pull request before staging deployment.",
                "avg_logprob_en": -0.36,
                "mean_entropy_en": 0.65,
            },
        )
        s_loop = compute_hard_negative_score(
            sample_clip,
            {
                "detected_lang": "da",
                "p_da": 0.70,
                "p_en": 0.25,
                "lid_entropy": 0.60,
                "text_da": "tak for det tak for det tak for det tak for det tak for det",
                "avg_logprob_da": -0.60,
                "mean_entropy_da": 1.10,
                "low_conf_frac_da": 0.50,
                "text_en": "thanks thanks thanks",
                "avg_logprob_en": -0.50,
                "mean_entropy_en": 1.00,
            },
        )
        assert s_hard_dg["hard_negative_score"] > s_pure_da["hard_negative_score"] * 2.5, (
            f"Hard Danglish should strongly outrank pure Danish: {s_hard_dg} vs {s_pure_da}"
        )
        assert s_hard_dg["hard_negative_score"] > s_loop["hard_negative_score"] * 3.0, (
            f"Hard Danglish should strongly outrank repetition loop: {s_hard_dg} vs {s_loop}"
        )
        assert "pull request" in s_hard_dg["signals"]["en_terms_recovered_by_en"], (
            f"Expected 'pull request' in recovered EN terms: {s_hard_dg['signals']}"
        )
        print(
            f"[DRY-RUN 2/4] Scorer ranking OK: hard_danglish={s_hard_dg['hard_negative_score']:.4f} "
            f"(recovered={s_hard_dg['signals']['en_terms_recovered_by_en']}) >> "
            f"pure_da={s_pure_da['hard_negative_score']:.4f}, loop={s_loop['hard_negative_score']:.4f}",
            flush=True,
        )

        # 3. Balanced top-2500 selection across all 7,296 real unused clips
        rng = np.random.default_rng(42)
        synth_scan: Dict[str, Dict[str, Any]] = {}
        for idx, r in enumerate(unused):
            is_hard = (idx % 3 == 0)
            synth_scan[r["clip_id"]] = {
                "clip_id": r["clip_id"],
                "duration_s": r["duration_s"],
                "detected_lang": "da",
                "p_da": 0.85 if is_hard else 0.99,
                "p_en": float(rng.uniform(0.08, 0.25)) if is_hard else 0.005,
                "lid_entropy": 0.40 if is_hard else 0.05,
                "text_da": (
                    "Vi skal deploye vores Kubernetes cluster og lave en pulverikvast i GitHub."
                    if is_hard
                    else "Vi snakkede om hvordan det gik med mødet i går formiddags."
                ),
                "avg_logprob_da": float(rng.uniform(-0.55, -0.25)) if is_hard else -0.12,
                "mean_entropy_da": float(rng.uniform(0.55, 1.10)) if is_hard else 0.15,
                "low_conf_frac_da": 0.25 if is_hard else 0.03,
                "text_en": (
                    "We should deploy our Kubernetes cluster and make a pull request in GitHub."
                    if is_hard
                    else "We talked about how it went with the meeting yesterday morning."
                ),
                "avg_logprob_en": -0.35 if is_hard else -0.90,
                "mean_entropy_en": 0.60 if is_hard else 1.20,
            }

        excl_ids = {r["clip_id"] for r in load_jsonl(Path(args.exclude_manifest).expanduser().resolve())}
        val_ids = {r["clip_id"] for r in load_jsonl(Path(args.val_manifest).expanduser().resolve())}
        test_ids = {r["clip_id"] for r in load_jsonl(Path(args.test_manifest).expanduser().resolve())}

        selected, _, sel_sum = select_top_hard_negatives(
            unused,
            synth_scan,
            top_k=args.top_k,
            min_per_show=args.min_per_show,
            max_per_show=args.max_per_show,
            exclude_ids=excl_ids,
            val_ids=val_ids,
            test_ids=test_ids,
        )
        assert len(selected) == args.top_k, f"Expected {args.top_k} selected, got {len(selected)}"
        assert sel_sum["shows_covered"] == 20, f"Expected all 20 shows covered, got {sel_sum['shows_covered']}"
        print(
            f"[DRY-RUN 3/4] Top-{args.top_k} selection OK: clips={sel_sum['selected_clips']}, "
            f"hours={sel_sum['selected_hours']}h, shows={sel_sum['shows_covered']}/20, "
            f"hq={sel_sum['selected_hq_pct']}%, likely_danglish={sel_sum['selected_likely_danglish_pct']}%",
            flush=True,
        )

        # 4. 4-Teacher (including hviske_v5_3) integration & fusion smoke test (CPU-only, --skip-llm)
        from fuse_and_filter_danglish import JUDGE_SYSTEM_PROMPT_4T, build_judge_user_prompt
        from run_teachers import TEACHER_REPOS

        assert "hviske_v5_3" in TEACHER_REPOS and TEACHER_REPOS["hviske_v5_3"] == "syvai/hviske-v5.3"
        assert "Hviske-v5.3" in JUDGE_SYSTEM_PROMPT_4T

        mock_merged = tmp_dir / "teachers_merged_4t.jsonl"
        mock_rows = [
            {
                "clip_id": "mock_da_consensus",
                "audio_path": unused[0]["audio_path"],
                "duration_s": 8.5,
                "show_slug": unused[0]["show_slug"],
                "teachers": {
                    "edda": {"text": "Vi mødes i morgen klokken ti på kontoret.", "detected_lang": "da", "error": None},
                    "hviske_v6": {"text": "Vi mødes i morgen klokken ti på kontoret.", "detected_lang": "da", "error": None},
                    "hviske_v5_3": {"text": "Vi mødes i morgen klokken ti på kontoret.", "detected_lang": "da", "error": None},
                    "whisper_v3": {"text": "Vi mødes i morgen klokken ti på kontoret.", "detected_lang": "da", "error": None},
                },
            },
            {
                "clip_id": "mock_danglish_4t",
                "audio_path": unused[1]["audio_path"],
                "duration_s": 11.2,
                "show_slug": unused[1]["show_slug"],
                "teachers": {
                    "edda": {"text": "Jeg skal lige pushe mit branch og lave en pulverikvast.", "detected_lang": "da", "error": None},
                    "hviske_v6": {"text": "Jeg skal lige pushe mit branch og lave en pull rikvest.", "detected_lang": "da", "error": None},
                    "hviske_v5_3": {"text": "Jeg skal lige pushe mit branch og lave en pull request.", "detected_lang": "da", "error": None},
                    "whisper_v3": {"text": "Jeg skal lige pushe mit branch og lave en pull request.", "detected_lang": "da", "error": None},
                    "whisper_v3_en": {"text": "I just need to push my branch and make a pull request.", "detected_lang": "en", "error": None},
                },
            },
        ]
        write_jsonl_atomic(mock_merged, mock_rows)

        uprompt = build_judge_user_prompt(mock_rows[1]["teachers"], 11.2)
        assert "[Hviske-v5.3 (Cohere Conformer 2.0B Danish expert)]:" in uprompt

        fused_tmp = tmp_dir / "fused_4t"
        run_subprocess_checked(
            [
                sys.executable,
                str(SCRIPTS_DIR / "fuse_and_filter_danglish.py"),
                "--input",
                str(mock_merged),
                "--out-dir",
                str(fused_tmp),
                "--skip-llm",
                "--device",
                "cpu",
                "--accepted-filename",
                "accepted_hard_negatives.jsonl",
            ],
            label="dryrun:fuse_4t",
        )
        f_all = load_jsonl(fused_tmp / "fused_all.jsonl")
        f_acc = load_jsonl(fused_tmp / "accepted_hard_negatives.jsonl")
        assert len(f_all) == 2 and len(f_acc) == 1
        assert "wer_hviske_v6_hviske_v5_3" in f_all[1]["metrics"]
        assert f_all[0]["fusion"]["decision"] == "accepted_fast"
        assert f_all[1]["fusion"]["drop_reason"] == "llm_skipped"
        print(
            "[DRY-RUN 4/4] 4-Teacher (edda + whisper_v3 + hviske_v6 + hviske_v5_3) integration & fusion OK!",
            flush=True,
        )
    print("=== [DRY-RUN] ALL 4 CPU VERIFICATION CHECKS PASSED (0 GPU VRAM USED) ===", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Round-2 Hard-Negative Mining + 4-Teacher Super-Ensemble (including syvai/hviske-v5.3 Conformer) "
            "+ munin-qwen3.5-9B LLM Judge pipeline."
        )
    )
    p.add_argument(
        "--stage",
        choices=["all", "unused", "scan", "select", "teachers", "fuse"],
        default="all",
        help="Pipeline stage to execute (default: all)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run CPU-only end-to-end verification (0 GPU VRAM): unused pool, scorer, top-2500 selection, 4-teacher fusion",
    )
    p.add_argument("--train-manifest", default=str(DEFAULT_MANIFEST_DIR / "train_clips.jsonl"))
    p.add_argument("--exclude-manifest", default=str(DEFAULT_MANIFEST_DIR / "train_curated_6500.jsonl"))
    p.add_argument("--val-manifest", default=str(DEFAULT_MANIFEST_DIR / "val_clips.jsonl"))
    p.add_argument("--test-manifest", default=str(DEFAULT_MANIFEST_DIR / "test_clips.jsonl"))
    p.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR), help="Working directory for unused pool & stage1 scan")
    p.add_argument("--teachers-dir", default=str(DEFAULT_TEACHERS_DIR), help="Output dir for Stage-2 4-teacher transcripts")
    p.add_argument("--fused-dir", default=str(DEFAULT_FUSED_DIR), help="Output dir for Stage-3 fused accepted_hard_negatives.jsonl")

    # Stage 1 (Fast GPU scan + selection)
    p.add_argument(
        "--v1-model",
        default="",
        help="Path or HF repo for trained v1 Turbo Danglish Whisper model (required for --stage scan|all)",
    )
    p.add_argument(
        "--ref-model",
        default=None,
        help="Optional secondary reference Whisper model for cross-model disagreement (e.g. openai/whisper-large-v3)",
    )
    p.add_argument("--scan-batch-size", type=int, default=32, help="Batch size for Stage-1 v1 Turbo scan (default: 32)")
    p.add_argument("--ref-batch-size", type=int, default=24, help="Batch size for optional Stage-1 ref scan (default: 24)")
    p.add_argument("--top-k", type=int, default=2500, help="Number of hard-negative clips to mine (default: 2500)")
    p.add_argument("--min-per-show", type=int, default=25, help="Minimum clips per show floor across all 20 shows (default: 25)")
    p.add_argument("--max-per-show", type=int, default=260, help="Maximum clips per show cap (default: 260)")

    # Stage 2 (4-Teacher Super-Ensemble)
    p.add_argument("--edda-model", default="danish-foundation-models/edda-v0.2", help="Edda model repo for Stage 2")
    p.add_argument(
        "--teachers",
        default="edda,whisper_v3,hviske_v6,hviske_v5_3,whisper_v3_en",
        help="Stage-2 comma-separated teachers (default: 4 architectures + selective whisper_v3_en)",
    )
    p.add_argument("--teacher-batch-size", type=int, default=24, help="Batch size for Stage-2 teachers (default: 24)")
    p.add_argument("--teacher-beams", type=int, default=1, help="Beam size for Stage-2 Whisper teachers (default: 1)")
    p.add_argument("--hviske-v5-beams", type=int, default=1, help="Beam size for hviske_v5_3 (default: 1; use 5 for max acc)")

    # Stage 3 (LLM Judge Fusion)
    p.add_argument("--judge-model", default="danish-foundation-models/munin-qwen3.5-9B", help="Stage-3 LLM Judge model")
    p.add_argument("--judge-batch-size", type=int, default=16, help="Batch size for Stage-3 LLM judge (default: 16)")
    p.add_argument("--judge-max-new-tokens", type=int, default=256, help="Max new tokens for LLM judge (default: 256)")
    p.add_argument(
        "--accepted-filename",
        default="accepted_hard_negatives.jsonl",
        help="Output accepted filename inside --fused-dir (default: accepted_hard_negatives.jsonl)",
    )

    # Misc
    p.add_argument("--device", default="cuda", help="Device for GPU stages: cuda or cpu (default: cuda)")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Precision (default: bf16)")
    p.add_argument("--limit", type=int, default=None, help="Limit unused clips for smoke testing")
    p.add_argument("--skip-wav-check", action="store_true", help="Skip on-disk WAV existence assertions")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        run_cpu_dry_run(args)
        return

    work_dir = Path(args.work_dir).expanduser().resolve()
    teachers_dir = Path(args.teachers_dir).expanduser().resolve()
    fused_dir = Path(args.fused_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    unused_manifest = work_dir / "unused_train_clips.jsonl"
    unused_summary_path = work_dir / "unused_summary.json"
    v1_scan_path = work_dir / "stage1_v1_scan.jsonl"
    ref_scan_path = work_dir / "stage1_ref_scan.jsonl"
    scored_all_path = work_dir / "stage1_scored_all.jsonl"
    top_k_manifest = work_dir / f"hard_negatives_top{args.top_k}.jsonl"
    selection_summary_path = work_dir / "selection_summary.json"

    stage = args.stage
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    if args.device == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    # Stage 0: Unused pool extraction
    if stage in ("all", "unused") or not unused_manifest.exists():
        unused_rows, u_sum = extract_unused_pool(
            train_manifest=Path(args.train_manifest).expanduser().resolve(),
            exclude_manifest=Path(args.exclude_manifest).expanduser().resolve(),
            val_manifest=Path(args.val_manifest).expanduser().resolve(),
            test_manifest=Path(args.test_manifest).expanduser().resolve(),
            out_manifest=unused_manifest,
            summary_path=unused_summary_path,
            check_wavs=not args.skip_wav_check,
        )
        print(
            f"[stage0:unused] Extracted {u_sum['unused_clips']} unused clips ({u_sum['unused_hours']}h) "
            f"across {u_sum['shows_count']} shows -> {unused_manifest}",
            flush=True,
        )
        if stage == "unused":
            return
    else:
        unused_rows = load_jsonl(unused_manifest)

    if args.limit is not None:
        unused_rows = unused_rows[: args.limit]

    # Stage 1: Fast GPU Hard-Negative Scan
    if stage in ("all", "scan"):
        if not args.v1_model:
            raise ValueError("--v1-model is required for --stage scan|all (path to trained v1 Turbo Danglish HF model)")
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")

        v1_scan_map = run_stage1_v1_scan(
            unused_rows,
            v1_model_id=args.v1_model,
            out_jsonl=v1_scan_path,
            batch_size=args.scan_batch_size,
            device=args.device,
            dtype=dtype,
        )
        ref_scan_map: Optional[Dict[str, Dict[str, Any]]] = None
        if args.ref_model:
            ref_scan_map = run_stage1_ref_scan(
                unused_rows,
                ref_model_id=args.ref_model,
                out_jsonl=ref_scan_path,
                batch_size=args.ref_batch_size,
                device=args.device,
                dtype=dtype,
            )
        if stage == "scan":
            return
    else:
        v1_scan_map = load_existing_teacher_jsonl(v1_scan_path)
        ref_scan_map = load_existing_teacher_jsonl(ref_scan_path) if ref_scan_path.exists() else None

    # Stage 1b: Score & Select Top-K Hard Negatives across all 20 train shows
    if stage in ("all", "select"):
        if not v1_scan_map:
            raise FileNotFoundError(f"Missing Stage-1 scan outputs at {v1_scan_path}. Run --stage scan first.")
        excl_ids = {r["clip_id"] for r in load_jsonl(Path(args.exclude_manifest).expanduser().resolve())}
        val_ids = {r["clip_id"] for r in load_jsonl(Path(args.val_manifest).expanduser().resolve())}
        test_ids = {r["clip_id"] for r in load_jsonl(Path(args.test_manifest).expanduser().resolve())}

        selected, scored_all, sel_sum = select_top_hard_negatives(
            unused_rows,
            v1_scan_map,
            ref_scan_map=ref_scan_map,
            top_k=args.top_k,
            min_per_show=args.min_per_show,
            max_per_show=args.max_per_show,
            exclude_ids=excl_ids,
            val_ids=val_ids,
            test_ids=test_ids,
        )
        write_jsonl_atomic(scored_all_path, scored_all)
        write_jsonl_atomic(top_k_manifest, selected)
        selection_summary_path.write_text(json.dumps(sel_sum, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[stage1b:select] Selected {sel_sum['selected_clips']} hard-negative clips "
            f"({sel_sum['selected_hours']}h, {sel_sum['shows_covered']} shows, "
            f"{sel_sum['selected_likely_danglish_pct']}% likely Danglish) -> {top_k_manifest}",
            flush=True,
        )
        if stage == "select":
            return

    # Stage 2: 4-Teacher Super-Ensemble (edda + whisper_v3 + hviske_v6 + hviske_v5_3 + selective whisper_v3_en)
    if stage in ("all", "teachers"):
        if not top_k_manifest.exists():
            raise FileNotFoundError(f"Missing selected hard-negative manifest: {top_k_manifest}")
        cmd_teachers = [
            sys.executable,
            str(SCRIPTS_DIR / "run_teachers.py"),
            "--manifest",
            str(top_k_manifest),
            "--out-dir",
            str(teachers_dir),
            "--edda-model",
            args.edda_model,
            "--teachers",
            args.teachers,
            "--batch-size",
            str(args.teacher_batch_size),
            "--num-beams",
            str(args.teacher_beams),
            "--hviske-v5-beams",
            str(args.hviske_v5_beams),
            "--device",
            args.device,
            "--dtype",
            args.dtype,
        ]
        run_subprocess_checked(cmd_teachers, label="stage2:4teachers")
        if stage == "teachers":
            return

    # Stage 3: 4-Teacher LLM Judge Reconciliation -> accepted_hard_negatives.jsonl
    if stage in ("all", "fuse"):
        merged_jsonl = teachers_dir / "teachers_merged.jsonl"
        if not merged_jsonl.exists():
            raise FileNotFoundError(f"Missing 4-teacher merged JSONL: {merged_jsonl}")
        cmd_fuse = [
            sys.executable,
            str(SCRIPTS_DIR / "fuse_and_filter_danglish.py"),
            "--input",
            str(merged_jsonl),
            "--out-dir",
            str(fused_dir),
            "--judge-model",
            args.judge_model,
            "--batch-size",
            str(args.judge_batch_size),
            "--max-new-tokens",
            str(args.judge_max_new_tokens),
            "--device",
            args.device,
            "--dtype",
            args.dtype,
            "--accepted-filename",
            args.accepted_filename,
        ]
        run_subprocess_checked(cmd_fuse, label="stage3:llm_judge_4t")
        print(
            f"[stage3:fuse] Final Round-2 hard negatives ready -> {fused_dir / args.accepted_filename}",
            flush=True,
        )


if __name__ == "__main__":
    main()
