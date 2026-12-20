#!/usr/bin/env python3
"""
Comprehensive CPU-ONLY unit tests for:
  1. ~/danglish-asr/scripts/assemble_dataset.py  (incl. Symmetric Dual-Language Conditioning & effective <=15% synth cap)
  2. ~/danglish-asr/scripts/eval_hf_gpu.py       (incl. DTPR, en_to_da subset, & Bidirectional Symmetry summary)
  3. ~/danglish-asr/scripts/train_whisper_danglish.py (incl. Collator alignment, LoRA, Merge, & Bidirectional DTPR/ETPR val eval)

Guaranteed ZERO GPU VRAM usage (asserts CUDA_VISIBLE_DEVICES == "" and not torch.cuda.is_available()).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import soundfile as sf
import torch
from transformers import GenerationConfig, WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import assemble_dataset as ad
import eval_hf_gpu as eh
import train_whisper_danglish as tw

REAL_TOKENIZER_DIR = Path.home() / "danglish-asr/models/merges/turbo_wise_asym_65_35_lang0"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_dummy_wav(path: Path, dur_s: float = 3.0, freq_hz: float = 220.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, dur_s, int(round(dur_s * sr)), endpoint=False, dtype=np.float32)
    wav = (0.15 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), wav, sr, subtype="PCM_16")


def build_tiny_whisper_dir(tmp_dir: Path) -> Path:
    model_dir = tmp_dir / "tiny_whisper_base"
    model_dir.mkdir(parents=True, exist_ok=True)

    cfg = WhisperConfig(
        vocab_size=51866,
        num_mel_bins=128,
        d_model=64,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        max_source_positions=1500,
        max_target_positions=448,
        pad_token_id=50257,
        bos_token_id=50257,
        eos_token_id=50257,
        decoder_start_token_id=50258,
        apply_spec_augment=False,
        mask_time_prob=0.05,
        mask_feature_prob=0.0,
        use_cache=True,
    )
    torch.manual_seed(123)
    model = WhisperForConditionalGeneration(cfg)
    model.generation_config = GenerationConfig.from_pretrained(str(REAL_TOKENIZER_DIR))
    model.save_pretrained(str(model_dir), safe_serialization=True)

    for fname in [
        "vocab.json",
        "added_tokens.json",
        "merges.txt",
        "normalizer.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "generation_config.json",
    ]:
        src = REAL_TOKENIZER_DIR / fname
        if src.exists():
            shutil.copy2(src, model_dir / fname)

    return model_dir


# ===========================================================================
# TEST SUITE 1: assemble_dataset.py (Incl. Symmetric Dual-Language Conditioning)
# ===========================================================================

def test_assemble_dataset_suite() -> None:
    print("\n" + "=" * 78)
    print("TEST SUITE 1: assemble_dataset.py (Balancing, Dual-Cond, Prompts, Leakage)")
    print("=" * 78)

    with tempfile.TemporaryDirectory(prefix="test_assemble_") as td:
        root = Path(td)

        pod_train_all = []
        pod_train_dg_only = []
        for i in range(60):
            en_lead = (i % 6 == 0)
            if en_lead:
                txt = f"We need to deploy the Docker container nummer {i} til vores staging cluster inden frokost."
                en_terms = ["deploy", "Docker container", "staging cluster"]
                dom = "en"
                cat = "cat3b_en_to_da"
            else:
                txt = f"Vi skal lige tjekke pull request nummer {i} og køre vores unit test i pipeline."
                en_terms = ["pull request", "unit test", "pipeline"]
                dom = "da"
                cat = "cat1_tech"
            rec = {
                "clip_id": f"pod_dg_tr_{i:04d}",
                "audio_path": str(root / f"wav/pod_dg_tr_{i:04d}.wav"),
                "duration_s": 12.0,
                "text": txt,
                "dominant_lang": dom,
                "is_danglish": True,
                "category": cat,
                "english_terms": en_terms,
                "confidence": "high",
                "danglish_score": 4.5 if i < 30 else 2.5,
                "show_slug": f"show_tr_{i % 4}",
                "speaker_or_show_id": f"show_tr_{i % 4}",
                "episode_id": f"ep_tr_{i % 4}",
                "start_s": float(i * 15),
                "source": "danish_podcast_rss",
            }
            pod_train_all.append(rec)
            pod_train_dg_only.append(rec)

        for i in range(180):
            pod_train_all.append({
                "clip_id": f"pod_da_tr_{i:04d}",
                "audio_path": str(root / f"wav/pod_da_tr_{i:04d}.wav"),
                "duration_s": 12.0,
                "text": f"I dag snakker vi om dansk teknologi og nye muligheder i kapitel {i}.",
                "dominant_lang": "da",
                "is_danglish": False,
                "english_terms": [],
                "confidence": "high",
                "show_slug": f"show_tr_{i % 4}",
                "speaker_or_show_id": f"show_tr_{i % 4}",
                "episode_id": f"ep_da_{i % 4}",
                "start_s": float(i * 15),
                "source": "danish_podcast_rss",
            })

        da_train = []
        idx = 0
        for src, cnt in [("coral_conversation", 160), ("coral_read_aloud", 80), ("voxpopuli_da", 80), ("nota", 25)]:
            for j in range(cnt):
                da_train.append({
                    "clip_id": f"da_tr_{idx:04d}",
                    "audio_path": str(root / f"wav/da_tr_{idx:04d}.wav"),
                    "duration_s": 12.0,
                    "text": f"Dette er en ren dansk træningssætning fra {src} nummer {j}.",
                    "source": src,
                    "language": "da",
                    "speaker_id": f"da_spk_tr_{src}_{j % 10}",
                })
                idx += 1

        en_train = []
        idx = 0
        for src, cnt in [
            ("voxpopuli_en_de", 50), ("voxpopuli_en_nl", 50), ("voxpopuli_en_fi", 50),
            ("earnings22", 100), ("voxpopuli_en", 80), ("cv17_en", 80),
        ]:
            for j in range(cnt):
                en_train.append({
                    "clip_id": f"en_tr_{idx:04d}",
                    "audio_path": str(root / f"wav/en_tr_{idx:04d}.wav"),
                    "duration_s": 12.0,
                    "text": f"This is a pure English training utterance from {src} number {j}.",
                    "source": src,
                    "language": "en",
                    "speaker_id": f"en_spk_tr_{src}_{j % 10}",
                })
                idx += 1

        synth_train = []
        cats = ["cat1_tech", "cat2_clause_switch", "cat3a_da_to_en", "cat3b_en_to_da"]
        for i in range(240):
            cat = cats[i % len(cats)]
            is_en2da = (cat == "cat3b_en_to_da")
            txt = (
                f"Actually we should fix the latency spike {i}, ellers får vi problemer med leveringen i morgen."
                if is_en2da
                else f"Kan du lige reviewe min feature branch {i} på GitHub inden frokost?"
            )
            synth_train.append({
                "clip_id": f"synth_tr_{i:04d}",
                "audio_path": str(root / f"wav/synth_tr_{i:04d}.wav"),
                "duration_s": 12.0,
                "text": txt,
                "category": cat,
                "lang_label": "en" if is_en2da else "da",
                "english_terms": ["latency spike"] if is_en2da else ["feature branch", "GitHub"],
                "speaker_id": f"synth_spk_tr_{i % 15}",
                "source": "synth_qwen_tts",
            })

        pod_val = [
            {
                "clip_id": f"pod_dg_val_{i:04d}",
                "audio_path": str(root / f"wav/pod_dg_val_{i:04d}.wav"),
                "duration_s": 10.0,
                "text": (
                    f"Honestly we need to check backend endpoint {i}, så vi ikke får problemer i morgen."
                    if i < 12
                    else f"Validering af vores backend endpoint {i} med hurtig caching."
                ),
                "dominant_lang": "en" if i < 12 else "da",
                "category": "cat3b_en_to_da" if i < 12 else "cat1_tech",
                "is_danglish": True,
                "english_terms": ["backend endpoint"] if i < 12 else ["backend endpoint", "caching"],
                "confidence": "high",
                "show_slug": f"show_val_{i % 3}",
                "speaker_or_show_id": f"show_val_{i % 3}",
                "episode_id": f"ep_val_{i % 3}",
                "start_s": float(i * 12),
                "source": "danish_podcast_rss",
            }
            for i in range(70)
        ]
        da_val = [
            {
                "clip_id": f"da_val_{i:04d}",
                "audio_path": str(root / f"wav/da_val_{i:04d}.wav"),
                "duration_s": 8.0,
                "text": f"Ren dansk valideringssætning nummer {i} uden engelske låneord.",
                "source": "coral_conversation" if i < 40 else "voxpopuli_da",
                "language": "da",
                "speaker_id": f"da_spk_val_{i % 8}",
            }
            for i in range(60)
        ]
        en_val = [
            {
                "clip_id": f"en_val_{i:04d}",
                "audio_path": str(root / f"wav/en_val_{i:04d}.wav"),
                "duration_s": 8.0,
                "text": f"Pure English validation sentence number {i} for checking WER.",
                "source": "voxpopuli_en_de" if i < 30 else "earnings22",
                "language": "en",
                "speaker_id": f"en_spk_val_{i % 8}",
            }
            for i in range(60)
        ]
        synth_val = []
        for i in range(48):
            cat = cats[i % len(cats)]
            is_en2da = (cat == "cat3b_en_to_da")
            txt = (
                f"We should update the staging pipeline {i}, før holdet holder møde i morgen tidlig."
                if is_en2da
                else f"Vi merger vores pull request {i} ind i main når tests er grønne."
            )
            synth_val.append({
                "clip_id": f"synth_val_{i:04d}",
                "audio_path": str(root / f"wav/synth_val_{i:04d}.wav"),
                "duration_s": 8.0,
                "text": txt,
                "category": cat,
                "lang_label": "en" if is_en2da else "da",
                "english_terms": ["staging pipeline"] if is_en2da else ["pull request", "main", "tests"],
                "speaker_id": f"synth_spk_val_{i % 5}",
                "source": "synth_qwen_tts",
            })

        eval_clean = [
            {
                "clip_id": f"eval_clean_{i:04d}",
                "audio_path": str(root / f"wav/eval_clean_{i:04d}.wav"),
                "duration_s": 7.0,
                "text": f"Helt separat eval sætning nummer {i} til endelig test.",
                "speaker_id": f"eval_spk_{i}",
                "show_slug": f"eval_show_{i}",
            }
            for i in range(20)
        ]

        p_pod_tr = root / "pod_accepted.jsonl"
        p_pod_tr_dg = root / "pod_accepted_danglish.jsonl"
        p_pod_val = root / "pod_val.jsonl"
        p_da_tr = root / "da_train.jsonl"
        p_da_val = root / "da_val.jsonl"
        p_en_tr = root / "en_train.jsonl"
        p_en_val = root / "en_val.jsonl"
        p_sy_tr = root / "synth_train.jsonl"
        p_sy_val = root / "synth_val.jsonl"
        p_ev_clean = root / "eval_clean.jsonl"

        write_jsonl(p_pod_tr, pod_train_all)
        write_jsonl(p_pod_tr_dg, pod_train_dg_only)
        write_jsonl(p_pod_val, pod_val)
        write_jsonl(p_da_tr, da_train)
        write_jsonl(p_da_val, da_val)
        write_jsonl(p_en_tr, en_train)
        write_jsonl(p_en_val, en_val)
        write_jsonl(p_sy_tr, synth_train)
        write_jsonl(p_sy_val, synth_val)
        write_jsonl(p_ev_clean, eval_clean)

        out_dir = root / "merged"
        summary = ad.main([
            "--podcast-train", str(p_pod_tr), str(p_pod_tr_dg),
            "--podcast-val", str(p_pod_val),
            "--danish-train", str(p_da_tr),
            "--danish-val", str(p_da_val),
            "--english-train", str(p_en_tr),
            "--english-val", str(p_en_val),
            "--synth-train", str(p_sy_tr),
            "--synth-val", str(p_sy_val),
            "--eval-manifests", str(p_ev_clean),
            "--out-dir", str(out_dir),
            "--target-hours", "2.0",
            "--dual-cond-da-to-en", "0.30",
            "--dual-cond-en-to-da", "0.50",
            "--stitch-ratio", "0.0",
            "--silence-ratio", "0.0",
            "--skip-audio-check",
        ])

        train_rows = ad.load_jsonl_records(out_dir / "train_final.jsonl")
        val_rows = ad.load_jsonl_records(out_dir / "val_final.jsonl")
        val_eval_rows = ad.load_jsonl_records(out_dir / "val_eval_subset.jsonl")

        # 1. Verify ratios & effective <= 15% synthetic cap (including dual-cond!)
        ts = summary["train"]
        pod_pct = ts["buckets"].get("podcast_danglish", {}).get("hour_pct", 0.0) + ts["buckets"].get("podcast_da", {}).get("hour_pct", 0.0)
        da_pct = ts["buckets"]["pure_da"]["hour_pct"]
        en_pct = ts["buckets"]["pure_en"]["hour_pct"]
        sy_pct = ts["buckets"]["synth_danglish"]["hour_pct"]
        print(f"[Check 1.1] Effective bucket %: podcast={pod_pct:.1f}%, pure_da={da_pct:.1f}%, pure_en={en_pct:.1f}%, synth={sy_pct:.1f}%")
        assert 26.0 <= pod_pct <= 38.0
        assert 26.0 <= da_pct <= 34.0
        assert 21.0 <= en_pct <= 29.0
        assert sy_pct <= 15.0 + 1e-4, f"Effective synth exceeded 15% cap: {sy_pct}%"

        # 2. Verify Symmetric Dual-Language Conditioning & unique sample_id per (clip_id, whisper_lang, rep)
        sample_ids = [r["sample_id"] for r in train_rows]
        assert len(set(sample_ids)) == len(sample_ids), "Duplicate sample_id found!"
        dual_da2en = [r for r in train_rows if r.get("is_dual_conditioned") and r.get("dual_cond_direction") == "da_to_en"]
        dual_en2da = [r for r in train_rows if r.get("is_dual_conditioned") and r.get("dual_cond_direction") == "en_to_da"]
        assert len(dual_da2en) > 0, "Expected da_to_en dual-conditioned entries!"
        assert len(dual_en2da) > 0, "Expected en_to_da dual-conditioned entries!"
        assert all(r["whisper_lang"] == "en" for r in dual_da2en), "da_to_en twins MUST have whisper_lang='en'!"
        assert all(r["whisper_lang"] == "da" for r in dual_en2da), "en_to_da twins MUST have whisper_lang='da'!"

        by_cid_langs: dict[str, set[str]] = {}
        for r in train_rows:
            by_cid_langs.setdefault(r["clip_id"], set()).add(r["whisper_lang"])
            if r["prompt_mode"] == "codictate_prompt":
                assert r["prompt_text"] == ad.DICTATION_PROMPT[r["whisper_lang"]]
        for r in dual_da2en + dual_en2da:
            assert by_cid_langs[r["clip_id"]] == {"da", "en"}, f"Dual clip {r['clip_id']} missing twin lang!"
        assert all(not r.get("is_dual_conditioned") for r in val_rows), "val_final must NOT contain training dual-cond copies!"
        print(
            f"[Check 1.2] Symmetric dual-conditioning: da_to_en={len(dual_da2en)}, en_to_da={len(dual_en2da)}, "
            f"all sample_ids unique ({len(sample_ids)}) & paired {{da, en}} -> PASS"
        )

        # 3. Verify val_eval_subset preserves category / danish_terms / english_terms & dedicated en_to_da clips!
        ve_buckets = Counter(r["bucket"] for r in val_eval_rows)
        ve_synth_en2da = [r for r in val_eval_rows if r["bucket"] == "synth_danglish" and r.get("is_en_to_da")]
        ve_real_en2da = [r for r in val_eval_rows if r["bucket"] == "podcast_danglish" and r.get("is_en_to_da")]
        assert len(val_eval_rows) == 180
        assert ve_buckets == {"podcast_danglish": 60, "synth_danglish": 30, "pure_da": 45, "pure_en": 45}
        assert len(ve_synth_en2da) >= 10, f"Expected >=10 dedicated en_to_da clips in synth val_eval_subset, got {len(ve_synth_en2da)}"
        assert len(ve_real_en2da) >= 10, f"Expected real en_to_da clips prioritized in podcast val_eval_subset, got {len(ve_real_en2da)}"
        for r in ve_synth_en2da + ve_real_en2da:
            assert r.get("category") == "cat3b_en_to_da"
            assert len(r.get("danish_terms") or []) >= 2, f"Missing danish_terms on en_to_da clip: {r['text']}"
            assert len(r.get("english_terms") or []) >= 1
        print(
            f"[Check 1.3] val_eval_subset=180 | synth en_to_da={len(ve_synth_en2da)}, real en_to_da={len(ve_real_en2da)}, "
            f"danish_terms & category preserved -> PASS"
        )

        # 4. Stress-test hard <=15% effective synthetic cap under aggressive dual-cond (80%/90%) + 40% synth request!
        summary_cap = ad.main([
            "--danish-train", str(p_da_tr),
            "--danish-val", str(p_da_val),
            "--english-train", "",
            "--english-val", "",
            "--synth-train", str(p_sy_tr),
            "--synth-val", str(p_sy_val),
            "--eval-manifests", str(p_ev_clean),
            "--out-dir", str(root / "merged_cap"),
            "--target-hours", "5.0",
            "--ratio-synth", "0.40",
            "--max-synth-ratio", "0.15",
            "--dual-cond-da-to-en", "0.80",
            "--dual-cond-en-to-da", "0.90",
            "--skip-audio-check",
        ])
        cap_pct = summary_cap["train"]["buckets"]["synth_danglish"]["hour_pct"]
        assert cap_pct <= 15.0 + 1e-4, f"Hard effective synth cap violated: {cap_pct}%"
        print(f"[Check 1.4] Hard effective synth <=15% cap under 80%/90% dual-cond stress: actual={cap_pct:.2f}% -> PASS")

        # 5. Verify ALL 4 deliberate leak injections FAIL LOUDLY!
        sample_tr = train_rows[0]
        for expected_substr, bad_row in [
            ("clip_id LEAK", {"clip_id": sample_tr["clip_id"], "audio_path": str(root / "wav/other1.wav"), "text": "Unik tekst et", "speaker_id": "spk_u1"}),
            ("audio_path LEAK", {"clip_id": "unique_ev_2", "audio_path": sample_tr["audio_path"], "text": "Unik tekst to", "speaker_id": "spk_u2"}),
            ("speaker/show LEAK", {"clip_id": "unique_ev_3", "audio_path": str(root / "wav/other3.wav"), "text": "Unik tekst tre", "speaker_id": sample_tr["speaker_id"]}),
            ("normalized text LEAK", {"clip_id": "unique_ev_4", "audio_path": str(root / "wav/other4.wav"), "text": sample_tr["text"].upper() + "!!!", "speaker_id": "spk_u4"}),
        ]:
            p_leak = root / "eval_leak_test.jsonl"
            write_jsonl(p_leak, eval_clean + [bad_row])
            try:
                ad.main([
                    "--podcast-train", str(p_pod_tr),
                    "--podcast-val", str(p_pod_val),
                    "--danish-train", str(p_da_tr),
                    "--danish-val", str(p_da_val),
                    "--english-train", str(p_en_tr),
                    "--english-val", str(p_en_val),
                    "--synth-train", str(p_sy_tr),
                    "--synth-val", str(p_sy_val),
                    "--eval-manifests", str(p_leak),
                    "--out-dir", str(root / "merged_leak"),
                    "--target-hours", "2.0",
                    "--skip-audio-check",
                ])
                raise RuntimeError(f"Leak test FAILED to catch {expected_substr}!")
            except AssertionError as e:
                assert expected_substr in str(e), f"Expected '{expected_substr}', got: {e}"
                print(f"[Check 1.5] Deliberate {expected_substr:22s} -> CAUGHT loudly! PASS")

        # 5b. Dedicated REAL-WAV test of Real-Voice Cross-Language Stitching (RMS matching <1 dB, fade, dual-cond) & Silence Grounding!
        st_root = root / "stitch_sil_test"
        en_real_tr = []
        da_real_tr = []
        for i in range(16):
            dur_en = 4.0 + (i % 4)
            dur_da = 4.5 + (i % 3)
            w_en = st_root / f"src_en_{i:02d}.wav"
            w_da = st_root / f"src_da_{i:02d}.wav"
            # Deliberately huge 18 dB loudness mismatch: EN quiet (amp=0.02), DA loud (amp=0.18)!
            t_en = np.linspace(0.0, dur_en, int(dur_en * 16000), endpoint=False, dtype=np.float32)
            t_da = np.linspace(0.0, dur_da, int(dur_da * 16000), endpoint=False, dtype=np.float32)
            w_en.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(w_en), (0.02 * np.sin(2.0 * np.pi * 260.0 * t_en)).astype(np.float32), 16000, subtype="PCM_16")
            sf.write(str(w_da), (0.18 * np.sin(2.0 * np.pi * 340.0 * t_da)).astype(np.float32), 16000, subtype="PCM_16")
            en_real_tr.append({
                "clip_id": f"st_en_{i:03d}", "audio_path": str(w_en), "duration_s": dur_en,
                "text": f"We should deploy the caching update number {i} before lunch.",
                "source": "voxpopuli_en", "language": "en", "speaker_id": f"st_en_spk_{i % 4}",
            })
            da_real_tr.append({
                "clip_id": f"st_da_{i:03d}", "audio_path": str(w_da), "duration_s": dur_da,
                "text": f"Kan du lige tjekke om alle vores tests kører igennem nummer {i}?",
                "source": "coral_conversation", "language": "da", "speaker_id": f"st_da_spk_{i % 4}",
            })
        p_st_en = st_root / "en_tr.jsonl"
        p_st_da = st_root / "da_tr.jsonl"
        write_jsonl(p_st_en, en_real_tr)
        write_jsonl(p_st_da, da_real_tr)

        st_out = st_root / "merged_st"
        st_sum = ad.main([
            "--danish-train", str(p_st_da),
            "--danish-val", "",
            "--english-train", str(p_st_en),
            "--english-val", "",
            "--eval-manifests", str(p_ev_clean),
            "--out-dir", str(st_out),
            "--target-hours", "0.25",
            "--stitch-ratio", "0.20",
            "--silence-ratio", "0.10",
            "--stitch-dual-cond-ratio", "0.50",
        ])
        st_train = ad.load_jsonl_records(st_out / "train_final.jsonl")
        st_rows = [r for r in st_train if r["bucket"] == "stitched_real_danglish"]
        sil_rows = [r for r in st_train if r["bucket"] == "silence_grounding"]
        assert len(st_rows) >= 6, f"Expected stitched rows, got {len(st_rows)}"
        assert len(sil_rows) >= 10, f"Expected silence rows, got {len(sil_rows)}"

        # Check EN->DA and DA->EN both exist + 50% dual-conditioning under opposite lang!
        st_en2da = [r for r in st_rows if r["stitch_direction"] == "en_to_da"]
        st_da2en = [r for r in st_rows if r["stitch_direction"] == "da_to_en"]
        assert len(st_en2da) >= 2 and len(st_da2en) >= 2
        assert any(r["is_dual_conditioned"] and r["whisper_lang"] == "da" for r in st_en2da)
        assert any(r["is_dual_conditioned"] and r["whisper_lang"] == "en" for r in st_da2en)

        # Verify actual written stitched PCM_16 WAV DSP: 16kHz mono, <=22s, RMS matched within <1 dB despite 18 dB source gap!
        for r in st_rows[:4]:
            info = sf.info(r["audio_path"])
            assert info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"
            wav, _ = sf.read(r["audio_path"], dtype="float32")
            assert len(wav) / 16000.0 <= 22.0
            # Measure RMS in interior of first 2s vs interior of last 2s (avoiding pause & 10ms fade edges)
            rms_first = float(np.sqrt(np.mean(wav[8000:40000] ** 2)))
            rms_last = float(np.sqrt(np.mean(wav[-40000:-8000] ** 2)))
            diff_db = abs(20.0 * np.log10(max(rms_first, 1e-8) / max(rms_last, 1e-8)))
            assert diff_db < 1.0, f"Stitched RMS mismatch {diff_db:.2f} dB >= 1.0 dB!"
            # Verify smooth fade-in/out at boundaries (first & last sample near zero)
            assert abs(float(wav[0])) < 1e-3 and abs(float(wav[-1])) < 1e-3

        # Verify actual written silence PCM_16 WAVs: 3-10s, rms in [0.0001, 0.003], text=="", 50/50 da/en, Codictate prompt ~40%
        sil_langs = Counter(r["whisper_lang"] for r in sil_rows)
        sil_prompts = Counter(r["prompt_mode"] for r in sil_rows)
        assert sil_langs["da"] > 0 and sil_langs["en"] > 0
        assert sil_prompts["codictate_prompt"] > 0
        for r in sil_rows:
            assert r["is_silence"] is True and r["text"] == ""
            info = sf.info(r["audio_path"])
            assert info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"
            wav, _ = sf.read(r["audio_path"], dtype="float32")
            dur = len(wav) / 16000.0
            rms = float(np.sqrt(np.mean(wav ** 2)))
            assert 2.9 <= dur <= 10.1, f"Bad silence dur: {dur}"
            assert 0.0001 <= rms <= 0.003, f"Silence RMS out of [0.0001, 0.003]: {rms}"
            if r["prompt_mode"] == "codictate_prompt":
                assert r["prompt_text"] == ad.DICTATION_PROMPT[r["whisper_lang"]]
        print(
            f"[Check 1.5b] Real-voice stitched ({len(st_rows)} rows, RMS diff <1 dB from 18 dB gap, 50% dual-cond) & "
            f"Silence grounding ({len(sil_rows)} WAVs, rms in [0.0001, 0.003], prompts={dict(sil_prompts)}) -> PASS"
        )

        # 6. Real hf_danish + hf_english vs ALL real eval_*.jsonl
        real_da = Path.home() / "danglish-asr/data/hf_danish/train_da_punct.jsonl"
        real_en = Path.home() / "danglish-asr/data/hf_english/train_en_punct.jsonl"
        if real_da.exists() and real_en.exists():
            real_sum = ad.main([
                "--out-dir", str(root / "real_dryrun"),
                "--target-hours", "33.0",
                "--stitch-ratio", "0.0",
                "--silence-ratio", "0.0",
                "--skip-audio-check",
            ])
            assert real_sum["leakage_audit"]["status"] == "PASS"
            print(f"[Check 1.6] Real hf_danish + hf_english vs ALL {len(real_sum['leakage_audit']['checked_splits'])} real val/eval splits -> PASS")


# ===========================================================================
# TEST SUITE 2: DTPR + ETPR + eval_hf_gpu.py Bidirectional Evaluation (CPU)
# ===========================================================================

def test_dtpr_and_eval_suite() -> None:
    print("\n" + "=" * 78)
    print("TEST SUITE 2: DTPR & eval_hf_gpu.py Bidirectional Symmetry Evaluation (CPU)")
    print("=" * 78)

    assert not torch.cuda.is_available()

    ref = "Honestly I think we should fix the latency spike, ellers får vi problemer med leveringen i morgen."
    en_terms = ["latency spike"]
    da_terms_ad = ad.extract_danish_terms(ref, None, en_terms)
    da_terms_eh = eh.auto_extract_danish_terms(ref, "danglish_hard", en_terms)
    da_terms_tw = tw.auto_extract_danish_terms(ref, en_terms)
    print(f"[Check 2.1] Auto-extracted danish_terms: ad={da_terms_ad}")
    assert da_terms_ad == da_terms_eh == da_terms_tw, f"Mismatch: {da_terms_ad} vs {da_terms_eh} vs {da_terms_tw}"
    assert "får" in da_terms_ad and "leveringen" in da_terms_ad and "morgen" in da_terms_ad and "ellers" in da_terms_ad
    assert "i" not in da_terms_ad and "honestly" not in da_terms_ad and "latency" not in da_terms_ad

    # Verbatim bidirectional Danglish -> ETPR = 1.0, DTPR = 1.0
    hyp_verbatim = "Honestly I think we should fix the latency spike, ellers får vi problemer med leveringen i morgen."
    assert eh.compute_etpr(hyp_verbatim, en_terms)["etpr_exact"] == 1.0
    assert eh.compute_dtpr(hyp_verbatim, da_terms_eh)["dtpr_exact"] == 1.0
    assert tw.compute_dtpr(hyp_verbatim, da_terms_tw)["dtpr_exact"] == 1.0

    # Classic Whisper <|en|> translation failure -> DTPR = 0.0!
    hyp_translated = "Honestly I think we should fix the latency spike, otherwise we will get problems with the delivery tomorrow."
    dt_trans_eh = eh.compute_dtpr(hyp_translated, da_terms_eh)
    dt_trans_tw = tw.compute_dtpr(hyp_translated, da_terms_tw)
    assert dt_trans_eh["dtpr_exact"] == 0.0 and dt_trans_eh["dtpr_relaxed"] == 0.0
    assert dt_trans_tw["dtpr_exact"] == 0.0 and dt_trans_tw["dtpr_relaxed"] == 0.0
    assert eh.compute_etpr(hyp_translated, en_terms)["etpr_exact"] == 1.0

    # Classic Edda <|da|> Danification failure -> ETPR = 0.0, DTPR = 1.0
    hyp_danified = "Ærlig talt skal vi fikse forsinkelsen, ellers får vi problemer med leveringen i morgen."
    assert eh.compute_etpr(hyp_danified, en_terms)["etpr_exact"] == 0.0
    assert eh.compute_dtpr(hyp_danified, da_terms_eh)["dtpr_exact"] == 1.0
    print("[Check 2.1] Verbatim (ETPR=1,DTPR=1) | Translated-tail (DTPR=0) | Danified-head (ETPR=0,DTPR=1) -> PASS")

    with tempfile.TemporaryDirectory(prefix="test_eval_hf_") as td:
        root = Path(td)
        tiny_dir = build_tiny_whisper_dir(root)
        w1 = root / "w1.wav"
        w2 = root / "w2.wav"
        write_dummy_wav(w1, 2.5, 240.0)
        write_dummy_wav(w2, 2.8, 320.0)

        ev_manifest = root / "eval_hard_danglish.jsonl"
        write_jsonl(ev_manifest, [
            {
                "clip_id": "ev_en2da_1",
                "audio_path": str(w1),
                "duration_s": 2.5,
                "text": ref,
                "category": "cat3b_en_to_da",
                "dominant_lang": "en",
                "english_terms": en_terms,
                "danish_terms": da_terms_eh,
            },
            {
                "clip_id": "ev_da2en_2",
                "audio_path": str(w2),
                "duration_s": 2.8,
                "text": "Vi skal lige pushe vores pull request inden mødet i morgen.",
                "category": "cat1_tech",
                "dominant_lang": "da",
                "english_terms": ["pull request"],
            },
        ])

        items = eh.load_eval_manifest(ev_manifest, "hard_danglish")
        assert items[0]["is_en_to_da"] is True and len(items[0]["danish_terms"]) == len(da_terms_eh)
        assert items[1]["is_en_to_da"] is False and "mødet" in items[1]["danish_terms"]

        audio_cache = {it["audio_path"]: eh.load_audio_16k(it["audio_path"]) for it in items}
        pred_out = root / "preds.jsonl"
        res = eh.evaluate_model(
            model_name="tiny_dummy",
            model_ref=str(tiny_dir),
            eval_sets={"hard_danglish": items},
            audio_cache=audio_cache,
            modes=["auto_noprompt", "da_codictate_prompt", "en_codictate_prompt"],
            batch_size=2,
            num_beams=1,
            return_timestamps_opt="false",
            all_modes_all_buckets=False,
            device="cpu",
            dtype=torch.float32,
            pred_out_path=pred_out,
        )
        b_res = res["buckets"]["hard_danglish"]
        assert "da_codictate_prompt" in b_res and "en_codictate_prompt" in b_res
        assert b_res["en_codictate_prompt"]["total_da_terms"] > 0
        assert "en_to_da_subset" in b_res["en_codictate_prompt"]
        bs = res["bidirectional_summary"]["hard_danglish"]
        for k in ("da_wer", "en_wer", "wer_symmetry_gap", "da_etpr_exact", "en_etpr_exact", "da_dtpr_exact", "en_dtpr_exact", "en_to_da_en_dtpr_exact", "min_term_preservation"):
            assert k in bs, f"Missing bidirectional_summary key: {k}"

        md = eh.render_markdown_report({
            "created_utc": "2026-12-17T00:00:00Z",
            "modes": ["auto_noprompt", "da_codictate_prompt", "en_codictate_prompt"],
            "num_beams": 1,
            "dtype": "fp32",
            "bucket_names": ["hard_danglish"],
            "models": [res],
        })
        assert "DTPR (Exact)" in md
        assert "## Bidirectional Danglish Symmetry" in md
        print("[Check 2.2] eval_hf_gpu.py CPU smoke + DTPR + en_to_da_subset + Bidirectional Markdown table -> PASS")


# ===========================================================================
# TEST SUITE 3: train_whisper_danglish.py (Collator, LoRA, Merge, Bidir Eval)
# ===========================================================================

def print_alignment(name: str, dec_in: list[int], labels: list[int], tok) -> None:
    print(f"\n  --- Token-by-Token Alignment: {name} (len={len(dec_in)}) ---")
    for pos, (di, lb) in enumerate(zip(dec_in, labels)):
        di_s = repr(tok.decode([di], decode_with_timestamps=True))
        lb_s = "-100 (MASKED)" if lb == -100 else f"{lb:5d} {repr(tok.decode([lb], decode_with_timestamps=True))}"
        print(f"    t={pos:2d} | dec_in={di:5d} {di_s:24s} -> predicts label={lb_s}")


def test_trainer_suite() -> None:
    print("\n" + "=" * 78)
    print("TEST SUITE 3: train_whisper_danglish.py (Collator, LoRA, Merge, Bidir Eval)")
    print("=" * 78)

    assert not torch.cuda.is_available(), "CRITICAL: Unit test MUST run CPU-ONLY!"

    with tempfile.TemporaryDirectory(prefix="test_whisper_train_") as td:
        root = Path(td)
        tiny_dir = build_tiny_whisper_dir(root)
        processor = WhisperProcessor.from_pretrained(str(tiny_dir))
        tok = processor.tokenizer
        specials = tw.WhisperSpecialTokens.from_tokenizer(tok)

        wav1 = root / "wav/c1.wav"
        wav2 = root / "wav/c2.wav"
        wav3 = root / "wav/c3.wav"
        wav4 = root / "wav/c4.wav"
        wav_sil = root / "wav/sil_1.wav"
        write_dummy_wav(wav1, dur_s=2.40, freq_hz=220.0)
        write_dummy_wav(wav2, dur_s=3.60, freq_hz=330.0)
        write_dummy_wav(wav3, dur_s=2.00, freq_hz=440.0)
        write_dummy_wav(wav4, dur_s=3.00, freq_hz=550.0)
        sil_wav = ad._generate_colored_noise(int(4.0 * 16000), 0.0008, np.random.default_rng(7), profile="pink")
        sf.write(str(wav_sil), sil_wav, 16000, subtype="PCM_16")

        sample_rows = [
            {
                "clip_id": "c1", "sample_id": "c1__da__r1", "audio_path": str(wav1), "duration_s": 2.40,
                "text": "Vi deployer Docker i dag.", "whisper_lang": "da",
                "prompt_mode": "none", "prompt_text": "", "bucket": "podcast_danglish",
                "is_danglish": True, "is_en_to_da": False,
                "english_terms": ["Docker"], "danish_terms": ["vi", "dag"],
            },
            {
                "clip_id": "c2", "sample_id": "c2__en__r1", "audio_path": str(wav2), "duration_s": 3.60,
                "text": "Actually we should deploy Docker, ellers får vi problemer i morgen.", "whisper_lang": "en",
                "prompt_mode": "codictate_prompt",
                "prompt_text": "Hej, dette er en diktering.",
                "bucket": "synth_danglish", "category": "cat3b_en_to_da",
                "is_danglish": True, "is_en_to_da": True,
                "english_terms": ["deploy", "Docker"], "danish_terms": ["ellers", "får", "vi", "problemer", "morgen"],
            },
            {
                "clip_id": "c3", "sample_id": "c3__en__r1", "audio_path": str(wav3), "duration_s": 2.00,
                "text": "Let's ship the release.", "whisper_lang": "en",
                "prompt_mode": "none", "prompt_text": "", "bucket": "pure_en",
                "is_danglish": False, "english_terms": [], "danish_terms": [],
            },
            {
                "clip_id": "c4", "sample_id": "c4__da__r1", "audio_path": str(wav4), "duration_s": 3.00,
                "text": "Det virker helt fint.", "whisper_lang": "da",
                "prompt_mode": "codictate_prompt",
                "prompt_text": tw.DICTATION_PROMPT["da"],
                "bucket": "pure_da", "is_danglish": False,
                "english_terms": [], "danish_terms": [],
            },
        ]
        sil_row = {
            "clip_id": "sil_1", "sample_id": "sil_1__da__r1", "audio_path": str(wav_sil), "duration_s": 4.0,
            "text": "", "whisper_lang": "da", "prompt_mode": "codictate_prompt",
            "prompt_text": tw.DICTATION_PROMPT["da"], "bucket": "silence_grounding",
            "is_danglish": False, "is_silence": True, "english_terms": [], "danish_terms": [],
        }
        tr_manifest = root / "train.jsonl"
        val_manifest = root / "val.jsonl"
        write_jsonl(tr_manifest, sample_rows + [sil_row])
        write_jsonl(val_manifest, sample_rows)

        # Verify safer default LR (5e-5) & warmup_ratio (0.08) & lora_dropout (0.05)
        def_args = tw.parse_args(["--base-model", str(tiny_dir)])
        assert def_args.lr == 5e-5, f"Expected default lr=5e-5, got {def_args.lr}"
        assert def_args.warmup_ratio == 0.08, f"Expected default warmup_ratio=0.08, got {def_args.warmup_ratio}"
        assert def_args.lora_dropout == 0.05
        print(f"[Check 3.0] Safer defaults verified: lr={def_args.lr}, warmup_ratio={def_args.warmup_ratio}, lora_dropout={def_args.lora_dropout} -> PASS")

        ds = tw.WhisperDanglishDataset(tr_manifest, tok, specials, leading_space=True)
        assert len(ds) == 5 and ds[4]["is_silence"] is True and ds[4]["text_toks"] == []

        collator_nt = tw.WhisperDanglishCollator(processor, specials, timestamp_mode="notimestamps", is_train=False, seed=42)
        collator_mix = tw.WhisperDanglishCollator(processor, specials, timestamp_mode="mixed", ts_prob=0.55, is_train=True, seed=42)

        di_a, lb_a, _ = collator_nt.build_token_pair(ds[0], 2.40, force_timestamps=False)
        assert di_a[:4] == [specials.sot_id, specials.da_id, specials.transcribe_id, specials.notimestamps_id]
        assert lb_a[:3] == [-100, -100, -100] and lb_a[3] == ds[0]["text_toks"][0] and lb_a[-1] == specials.eot_id

        di_d, lb_d, _ = collator_mix.build_token_pair(ds[1], 3.60, force_timestamps=True)
        print_alignment("timestamps | WITH <|startofprev|> & <|en|> (en_to_da, dur=3.60s)", di_d[:17], lb_d[:17], tok)
        assert di_d[0] == specials.startofprev_id
        sot_idx_d = di_d.index(specials.sot_id)
        assert di_d[sot_idx_d : sot_idx_d + 4] == [specials.sot_id, specials.en_id, specials.transcribe_id, specials.ts_0_id]
        assert all(x == -100 for x in lb_d[: sot_idx_d + 2]) and lb_d[sot_idx_d + 2] == specials.ts_0_id
        assert lb_d[-2] == specials.timestamp_id(3.60) and lb_d[-1] == specials.eot_id
        # Check silence grounding token alignment WITH Codictate prompt in BOTH notimestamps & timestamps modes!
        di_snt, lb_snt, _ = collator_nt.build_token_pair(ds[4], 4.0, force_timestamps=False)
        print_alignment("SILENCE | notimestamps | WITH Codictate prompt (last 7 tokens)", di_snt[-7:], lb_snt[-7:], tok)
        assert di_snt[0] == specials.startofprev_id
        assert di_snt[-4:] == [specials.sot_id, specials.da_id, specials.transcribe_id, specials.notimestamps_id]
        assert all(x == -100 for x in lb_snt[:-1]) and lb_snt[-1] == specials.eot_id

        di_sts, lb_sts, _ = collator_mix.build_token_pair(ds[4], 4.0, force_timestamps=True)
        print_alignment("SILENCE | timestamps   | WITH Codictate prompt (last 7 tokens)", di_sts[-7:], lb_sts[-7:], tok)
        assert di_sts[0] == specials.startofprev_id
        assert di_sts[-4:] == [specials.sot_id, specials.da_id, specials.transcribe_id, specials.notimestamps_id]
        assert all(x == -100 for x in lb_sts[:-2]) and lb_sts[-2:] == [specials.notimestamps_id, specials.eot_id]
        print("[Check 3.1] Collator token alignment (incl. en_to_da + silence grounding nt & ts with prompt) -> PASS")

        for mode_name in ("notimestamps", "mixed"):
            torch.manual_seed(99)
            base_m = WhisperForConditionalGeneration.from_pretrained(str(tiny_dir), dtype=torch.float32)
            emb_before = base_m.model.decoder.embed_tokens.weight.detach().clone()
            peft_m = tw.apply_whisper_lora(
                base_m, lora_r=8, lora_alpha=16, lora_dropout=0.0,
                spec_augment=True, mask_time_prob=0.05, mask_feature_prob=0.04, gradient_checkpointing=True,
            )
            col = tw.WhisperDanglishCollator(processor, specials, timestamp_mode=mode_name, ts_prob=0.55, is_train=True, apply_gain_jitter=False, seed=42)
            batch = col([ds[0], ds[1], ds[2], ds[3], ds[4]])
            peft_m.train()
            opt = torch.optim.AdamW([p for p in peft_m.parameters() if p.requires_grad], lr=5e-3)
            losses = []
            for step in range(4):
                opt.zero_grad(set_to_none=True)
                out = peft_m(
                    input_features=batch["input_features"],
                    decoder_input_ids=batch["decoder_input_ids"],
                    decoder_attention_mask=batch["decoder_attention_mask"],
                    labels=batch["labels"],
                )
                losses.append(float(out.loss.item()))
                out.loss.backward()
                if step == 1:
                    assert peft_m.base_model.model.model.decoder.embed_tokens.weight.grad is None
                    assert peft_m.base_model.model.proj_out.weight.grad is None
                opt.step()
            assert losses[-1] < losses[0]
            assert torch.equal(emb_before, peft_m.base_model.model.model.decoder.embed_tokens.weight.detach())
            peft_m.eval()
            with torch.no_grad():
                lp = peft_m(input_features=batch["input_features"], decoder_input_ids=batch["decoder_input_ids"], decoder_attention_mask=batch["decoder_attention_mask"]).logits.clone()
            merged = peft_m.merge_and_unload()
            merged.eval()
            with torch.no_grad():
                lm = merged(input_features=batch["input_features"], decoder_input_ids=batch["decoder_input_ids"], decoder_attention_mask=batch["decoder_attention_mask"]).logits.clone()
            assert (lp - lm).abs().max().item() < 1e-5
            print(f"[Check 3.2:{mode_name:12s}] losses={[round(x, 4) for x in losses]} | merge_diff={(lp-lm).abs().max().item():.2e} -> PASS")

        run_out = root / "cli_run"
        export_soup = root / "cli_export_soup"

        train_summary = tw.main([
            "--base-model", str(tiny_dir),
            "--train-manifest", str(tr_manifest),
            "--val-manifest", str(val_manifest),
            "--val-eval-manifest", str(val_manifest),
            "--output-dir", str(run_out),
            "--timestamp-mode", "mixed",
            "--ts-prob", "0.55",
            "--lora-r", "8",
            "--lora-alpha", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--eval-batch-size", "2",
            "--max-steps", "3",
            "--eval-steps", "2",
            "--log-steps", "1",
            "--eval-max-new-tokens", "12",
            "--lr", "5e-3",
            "--num-workers", "0",
            "--export-dir", str(export_soup),
            "--post-soup-beta", "0.85",
        ])

        fev = train_summary["final_eval"]
        assert fev["val_eval_n_decodes"] == 6, f"Expected 6 bidirectional decodes (2*2 Danglish + 1 DA + 1 EN), got {fev['val_eval_n_decodes']}"
        assert fev["bidir_danglish_eval"] is True
        for k in (
            "danglish_da_wer", "danglish_en_wer", "danglish_sym_gap_wer",
            "danglish_da_etpr_exact", "danglish_en_etpr_exact",
            "danglish_da_dtpr_exact", "danglish_en_dtpr_exact",
            "en_to_da_en_wer", "en_to_da_en_dtpr_exact", "en_to_da_da_wer", "en_to_da_da_etpr_exact",
        ):
            assert fev.get(k) is not None, f"Missing bidirectional mid-training eval metric: {k}"

        cfg_exp = json.loads((export_soup / "config.json").read_text())
        assert cfg_exp["apply_spec_augment"] is False and cfg_exp["use_cache"] is True and cfg_exp["torch_dtype"] == "float16"
        print(
            f"[Check 3.3] Full CLI bidirectional mid-training eval (decodes={fev['val_eval_n_decodes']}, "
            f"DTPR+ETPR+en_to_da tracked) + 0.85 FP16 soup export -> PASS"
        )


if __name__ == "__main__":
    test_assemble_dataset_suite()
    test_dtpr_and_eval_suite()
    test_trainer_suite()
    print("\nALL BIDIRECTIONAL CPU UNIT TESTS PASSED 100% WITH ZERO GPU VRAM USAGE!")
