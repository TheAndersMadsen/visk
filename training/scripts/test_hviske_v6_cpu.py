#!/usr/bin/env python3
"""
Comprehensive CPU-only (`CUDA_VISIBLE_DEVICES=""`) unit & integration test suite for the
Hviske-v6 (`WhisperQwenForASR`) Danglish fine-tuning, evaluation, and serving pipeline.

Tests:
  1. Tiny WhisperQwenConfig (2 encoder layers, 2 Qwen3 layers, d_model=64, hidden_size=64)
     saved in exact `syvai/hviske-v6` layout + verified `FrameRotary` non-zero buffer rebuild.
  2. Manifest `clip_id` deduplication (drops Whisper dual-conditioned twins & upsample copies,
     preserving strictly 1 primary pass per unique clip).
  3. Exact input/label alignment with token-by-token decoded prefix vs masked (-100) vs target
     printout across Danglish, `en_to_da`, and `is_silence=True` clips (verifying NO leading
     space and exact EOS=151645 `<|im_end|>` supervision).
  4. LoRA across ALL 10 encoder+LLM linear targets + full-rank audio projector (`norm`, `proj`)
     + encoder & LLM gradient checkpointing over 3 AdamW steps: strictly decreasing loss,
     non-zero grads on encoder LoRA, LLM LoRA, and projector, zero drift on frozen base weights.
  5. `save_pretrained` -> reload -> `merge_and_unload()` exact logit equivalence (`< 1e-5`) AND
     standalone `merge_and_export_hviske_v6()` loaded directly via unmodified
     `AutoModel.from_pretrained(..., trust_remote_code=True)` under `transformers 5.27.1`.
  6. `HviskeASR.from_pretrained(...).transcribe(..., cased=True, punctuated=True)` compatibility
     on waveforms and `.wav` files (single & batched).
  7. End-to-end CPU smoke tests for:
       - `train_hviske_v6_danglish.py` CLI
       - `eval_hviske_v6_gpu.py` CLI
       - `serve_danglish_hviske_v6.py` HTTP server (`/health`, `/v1/models`, `/v1/audio/transcriptions`,
         Bearer auth, and `json`/`text`/`verbose_json`/`srt`/`vtt` formats).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Enforce strictly CPU-only execution (never allocate GPU VRAM!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_hviske_v6_gpu as eval_mod  # noqa: E402
import serve_danglish_hviske_v6 as serve_mod  # noqa: E402
import train_hviske_v6_danglish as train_mod  # noqa: E402

SAMPLE_RATE = 16_000


def _make_sine_wav(path: Path, seconds: float, freq: float = 220.0, amp: float = 0.08) -> None:
    t = np.linspace(0.0, seconds, int(seconds * SAMPLE_RATE), endpoint=False, dtype=np.float32)
    wav = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wav, SAMPLE_RATE, subtype="PCM_16")


def _make_silence_wav(path: Path, seconds: float, rms: float = 0.0005, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    wav = rng.normal(0.0, rms, size=int(seconds * SAMPLE_RATE)).astype(np.float32)
    sf.write(str(path), wav, SAMPLE_RATE, subtype="PCM_16")


def build_tiny_hviske_checkpoint(out_dir: Path, source_snap: Path) -> Tuple[Path, Any]:
    """Build a tiny 2-enc / 2-llm layer WhisperQwenForASR checkpoint mirroring syvai/hviske-v6."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_cfg = get_class_from_dynamic_module("configuration_whisper_qwen.WhisperQwenConfig", str(source_snap))
    cls_model = get_class_from_dynamic_module("modeling_whisper_qwen.WhisperQwenForASR", str(source_snap))
    cls_model._tied_weights_keys = {"llm.lm_head.weight": "llm.model.embed_tokens.weight"}

    torch.manual_seed(1234)
    tiny_cfg = cls_cfg(
        whisper={
            "d_model": 64,
            "encoder_layers": 2,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 128,
            "decoder_layers": 1,
            "decoder_attention_heads": 4,
            "decoder_ffn_dim": 128,
            "num_mel_bins": 128,
            "max_source_positions": 1500,
            "vocab_size": 51866,
            "activation_function": "gelu",
        },
        qwen={
            "vocab_size": 151936,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "tie_word_embeddings": True,
            "eos_token_id": 151643,
            "bos_token_id": 151643,
            "hidden_act": "silu",
        },
        stack=4,
        partial_rotary_factor=0.875,
        rope_theta=10000.0,
        bos_token_id=151644,
        eos_token_id=151645,
        pad_token_id=151643,
        audio_token_id=151673,
        style_tokens={
            "<|cased|>": 151670,
            "<|nocase|>": 151669,
            "<|nopunc|>": 151671,
            "<|punc|>": 151672,
        },
    )
    tiny_cfg.auto_map = {
        "AutoConfig": "configuration_whisper_qwen.WhisperQwenConfig",
        "AutoModel": "modeling_whisper_qwen.WhisperQwenForASR",
    }
    model = cls_model(tiny_cfg)
    model.save_pretrained(str(out_dir), safe_serialization=True)

    # Copy exact stock syvai/hviske-v6 custom .py files + tokenizer files (unpatched!) so we test our loader fixes!
    for fname in [
        "configuration_whisper_qwen.py",
        "modeling_whisper_qwen.py",
        "processing_whisper_qwen.py",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        "NOTICE",
    ]:
        src = source_snap / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    cfg_path = out_dir / "config.json"
    cfg_d = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_d["auto_map"] = {
        "AutoConfig": "configuration_whisper_qwen.WhisperQwenConfig",
        "AutoModel": "modeling_whisper_qwen.WhisperQwenForASR",
    }
    cfg_d["architectures"] = ["WhisperQwenForASR"]
    cfg_path.write_text(json.dumps(cfg_d, indent=2) + "\n", encoding="utf-8")
    return out_dir, tiny_cfg


def encode_multipart_payload(
    fields: Dict[str, str],
    file_field: Tuple[str, str, bytes, str],
) -> Tuple[str, bytes]:
    boundary = "----HviskeUnitTestBoundary7MA4YWxkTrZu0gW"
    buf = io.BytesIO()
    for k, v in fields.items():
        buf.write(f"--{boundary}\r\n".encode("ascii"))
        buf.write(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        buf.write(v.encode("utf-8"))
        buf.write(b"\r\n")
    f_name, filename, data, ctype = file_field
    buf.write(f"--{boundary}\r\n".encode("ascii"))
    buf.write(
        f'Content-Disposition: form-data; name="{f_name}"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n".encode("utf-8")
    )
    buf.write(data)
    buf.write(b"\r\n")
    buf.write(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", buf.getvalue()


def main() -> None:
    assert not torch.cuda.is_available(), "Unit test MUST run strictly CPU-only (CUDA_VISIBLE_DEVICES='')!"
    print("=== [CPU UNIT TEST] Starting Hviske-v6 Danglish Pipeline Verification ===", flush=True)

    source_snap = train_mod.resolve_hviske_dir("syvai/hviske-v6")
    print(f"Resolved local syvai/hviske-v6 snapshot: {source_snap}", flush=True)

    tmp_root = Path(tempfile.mkdtemp(prefix="hviske_v6_cpu_test_"))
    try:
        # ------------------------------------------------------------------
        # TEST 1: Tiny Checkpoint + FrameRotary non-zero exact buffer check
        # ------------------------------------------------------------------
        print("\n--- TEST 1: Tiny WhisperQwenForASR + FrameRotary Rebuild Verification ---", flush=True)
        tiny_base_dir = tmp_root / "tiny_base"
        build_tiny_hviske_checkpoint(tiny_base_dir, source_snap)

        model, tok, _, classes = train_mod.load_hviske_v6(
            str(tiny_base_dir), dtype=torch.float32, device="cpu"
        )
        train_mod.verify_frame_rotary(model)
        cos_max = float(model.rotary.cos_cached.abs().max().item())
        sin_max = float(model.rotary.sin_cached.abs().max().item())
        rot_unit_err = float(
            (model.rotary.cos_cached ** 2 + model.rotary.sin_cached ** 2 - 1.0).abs().max().item()
        )
        assert model.llm.lm_head.weight is model.llm.model.embed_tokens.weight, "Weight tying failed!"
        assert model.encoder.embed_positions.weight.abs().max().item() == 0.0, "embed_positions must be zero!"
        print(
            f"[PASS] TEST 1: rotary_dim={model.config.rotary_dim}, cos_max={cos_max:.4f}, "
            f"sin_max={sin_max:.4f}, unit_circle_err={rot_unit_err:.2e}, lm_head_tied=True",
            flush=True,
        )

        # ------------------------------------------------------------------
        # TEST 2: Manifest Deduplication by clip_id
        # ------------------------------------------------------------------
        print("\n--- TEST 2: Whisper Dual-Conditioned Twin Deduplication ---", flush=True)
        wav_dir = tmp_root / "wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)
        _make_sine_wav(wav_dir / "dg1.wav", 2.4, freq=220.0)
        _make_sine_wav(wav_dir / "en2da.wav", 3.1, freq=330.0)
        _make_sine_wav(wav_dir / "da1.wav", 2.0, freq=260.0)
        _make_sine_wav(wav_dir / "en1.wav", 2.2, freq=300.0)
        _make_silence_wav(wav_dir / "sil1.wav", 2.0, rms=0.0004)

        raw_train_rows = [
            {
                "clip_id": "dg1", "sample_id": "dg1__da__r1", "audio_path": str(wav_dir / "dg1.wav"),
                "duration_s": 2.4, "text": "Vi skal lige deploye en ny feature til staging.",
                "bucket": "podcast_danglish", "is_danglish": True, "whisper_lang": "da",
                "is_dual_conditioned": False, "upsample_copy": 1, "english_terms": ["feature", "staging"],
                "danish_terms": ["skal", "lige"],
            },
            # Dual-conditioned twin of dg1 (should be dropped!)
            {
                "clip_id": "dg1", "sample_id": "dg1__en__r1", "audio_path": str(wav_dir / "dg1.wav"),
                "duration_s": 2.4, "text": "Vi skal lige deploye en ny feature til staging.",
                "bucket": "podcast_danglish", "is_danglish": True, "whisper_lang": "en",
                "is_dual_conditioned": True, "upsample_copy": 1, "english_terms": ["feature", "staging"],
            },
            # Upsample duplicate of dg1 (should be dropped by default!)
            {
                "clip_id": "dg1", "sample_id": "dg1__da__r2", "audio_path": str(wav_dir / "dg1.wav"),
                "duration_s": 2.4, "text": "Vi skal lige deploye en ny feature til staging.",
                "bucket": "podcast_danglish", "is_danglish": True, "whisper_lang": "da",
                "is_dual_conditioned": False, "upsample_copy": 2, "english_terms": ["feature", "staging"],
            },
            # Put dual twin BEFORE primary to test priority preference!
            {
                "clip_id": "en2da", "sample_id": "en2da__da__r1", "audio_path": str(wav_dir / "en2da.wav"),
                "duration_s": 3.1, "text": "We need to fix the pipeline. Hvis vi ikke gør det nu, fejler testen.",
                "bucket": "synth_danglish", "is_danglish": True, "is_en_to_da": True, "whisper_lang": "da",
                "is_dual_conditioned": True, "upsample_copy": 1, "english_terms": ["pipeline"],
                "danish_terms": ["hvis", "ikke", "fejler"],
            },
            {
                "clip_id": "en2da", "sample_id": "en2da__en__r1", "audio_path": str(wav_dir / "en2da.wav"),
                "duration_s": 3.1, "text": "We need to fix the pipeline. Hvis vi ikke gør det nu, fejler testen.",
                "bucket": "synth_danglish", "is_danglish": True, "is_en_to_da": True, "whisper_lang": "en",
                "is_dual_conditioned": False, "upsample_copy": 1, "english_terms": ["pipeline"],
                "danish_terms": ["hvis", "ikke", "fejler"],
            },
            {
                "clip_id": "da1", "sample_id": "da1__da__r1", "audio_path": str(wav_dir / "da1.wav"),
                "duration_s": 2.0, "text": "Vejret i København er blæsende i dag.",
                "bucket": "pure_da", "is_danglish": False, "whisper_lang": "da",
            },
            {
                "clip_id": "en1", "sample_id": "en1__en__r1", "audio_path": str(wav_dir / "en1.wav"),
                "duration_s": 2.2, "text": "Please review the pull request before noon.",
                "bucket": "pure_en", "is_danglish": False, "whisper_lang": "en",
            },
            {
                "clip_id": "sil1", "sample_id": "sil1__da__r1", "audio_path": str(wav_dir / "sil1.wav"),
                "duration_s": 2.0, "text": "", "is_silence": True,
                "bucket": "silence_grounding", "is_danglish": False, "whisper_lang": "da",
            },
        ]
        dedup_rows, dedup_stats = train_mod.deduplicate_manifest_by_clip_id(raw_train_rows)
        assert dedup_stats["raw_rows"] == 8
        assert dedup_stats["kept_rows"] == 5
        assert dedup_stats["unique_clips"] == 5
        assert dedup_stats["dropped_dual_conditioned"] == 2
        assert dedup_stats["dropped_upsample_dups"] == 1
        assert dedup_stats["silence_rows"] == 1
        assert all(not r.get("is_dual_conditioned") for r in dedup_rows), "Dual row leaked past primary!"
        print(f"[PASS] TEST 2: Dedup stats = {json.dumps(dedup_stats)}", flush=True)

        # ------------------------------------------------------------------
        # TEST 3: Exact Input / Label Alignment (Token-by-Token Printout!)
        # ------------------------------------------------------------------
        print("\n--- TEST 3: Exact Input/Label Alignment (Token-by-Token) ---", flush=True)
        ds = train_mod.HviskeDanglishDataset([dedup_rows[0], dedup_rows[1], dedup_rows[4]], is_train=False)
        collator = train_mod.HviskeDanglishCollator(
            tok, model.config, bucket_frames_fn=classes["bucket_frames"], cased=True, punctuated=True, is_train=False
        )
        batch = collator([ds[0], ds[1], ds[2]])
        mel_mod = classes["LogMel"](128)
        feats = mel_mod(batch["waveforms"])
        with torch.no_grad():
            audio, counts = model.encode_audio(feats, batch["mel_lens"])

        # Replicate WhisperQwenForASR.forward label construction explicitly and assert exact alignment!
        b_sz = feats.shape[0]
        total = counts + batch["input_lens"]
        width = int(total.max())
        labels = torch.full((b_sz, width), -100, dtype=torch.long)
        for i in range(b_sz):
            n, t = int(counts[i]), int(batch["input_lens"][i])
            ids_i = batch["input_ids"][i, :t]
            start = int((ids_i == model.config.bos_token_id).nonzero()[0]) + 1
            labels[i, n + start : n + t] = ids_i[start:t]

            prefix_ids = ids_i[:start].tolist()
            target_ids = ids_i[start:t].tolist()
            active_label_ids = labels[i][labels[i] != -100].tolist()
            assert active_label_ids == target_ids, "Active labels do not match target_ids!"
            assert prefix_ids == [151670, 151672, 151644], f"Unexpected prefix_ids: {prefix_ids}"
            assert target_ids[-1] == 151645, f"Missing EOS=151645 (<|im_end|>), got {target_ids[-1]}"
            assert (labels[i, : n + start] == -100).all(), "Prefix/audio/BOS was not masked to -100!"
            assert (labels[i, n + t :] == -100).all(), "Right padding was not masked to -100!"

            if batch["is_silence"][i]:
                assert target_ids == [151645], f"Silence target should be ONLY [151645], got {target_ids}"
            else:
                first_piece = tok.decode([target_ids[0]], skip_special_tokens=False)
                assert not first_piece.startswith(" "), f"Unexpected leading space on first token: {first_piece!r}"

            prefix_toks = [(tid, tok.decode([tid], skip_special_tokens=False)) for tid in prefix_ids]
            target_toks = [(tid, tok.decode([tid], skip_special_tokens=False)) for tid in target_ids]
            print(f"  Sample {i} ({batch['clip_ids'][i]}, is_silence={batch['is_silence'][i]}):", flush=True)
            print(f"    Audio tokens (masked -100) : {n} frames -> positions [0..{n - 1}]", flush=True)
            print(f"    Prefix tokens (masked -100): {prefix_toks} -> positions [{n}..{n + start - 1}]", flush=True)
            print(f"    Target labels (ACTIVE loss): {target_toks} -> positions [{n + start}..{n + t - 1}]", flush=True)
            print(f"    Right-pad (masked -100)    : {width - (n + t)} positions", flush=True)
        print("[PASS] TEST 3: Input/label alignment 100% exact across Danglish, EN->DA, and Silence!", flush=True)

        # ------------------------------------------------------------------
        # TEST 4: LoRA + Projector + Grad Ckpt + 3 Optimizer Steps
        # ------------------------------------------------------------------
        print("\n--- TEST 4: LoRA + Full-Rank Projector + Encoder/LLM Grad Ckpt (3 Steps) ---", flush=True)
        targets = [t.strip() for t in train_mod.DEFAULT_LORA_TARGETS.split(",")]
        mod_save = [m.strip() for m in train_mod.DEFAULT_MODULES_TO_SAVE.split(",")]
        pm, pstats = train_mod.apply_hviske_lora(
            model, r=8, alpha=16, dropout=0.0, target_modules=targets, modules_to_save=mod_save
        )
        train_mod.enable_gradient_checkpointing(pm)
        assert pm.get_base_model().encoder.gradient_checkpointing is True
        assert pm.get_base_model().llm.model.gradient_checkpointing is True
        assert pstats["encoder_lora_params"] > 0, "No encoder LoRA params!"
        assert pstats["llm_lora_params"] > 0, "No LLM LoRA params!"
        assert pstats["full_rank_params"] > 0, "No full-rank projector params!"
        print(f"  Trainable param stats: {json.dumps(pstats)}", flush=True)

        frozen_conv1_before = pm.get_base_model().encoder.conv1.weight.detach().clone()
        frozen_embed_before = pm.get_base_model().llm.model.embed_tokens.weight.detach().clone()
        frozen_pos_before = pm.get_base_model().encoder.embed_positions.weight.detach().clone()

        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=5e-3)
        pm.train()
        losses: List[float] = []
        grad_checks: Dict[str, int] = {}
        for step in range(1, 4):
            opt.zero_grad(set_to_none=True)
            out = pm(feats, batch["mel_lens"], batch["input_ids"], batch["input_lens"])
            loss_val = float(out.loss.detach().item())
            losses.append(loss_val)
            out.loss.backward()
            if step == 2:
                # After step 1 updates lora_B from zero, BOTH lora_A and lora_B must have non-zero grads!
                grad_checks["enc_lora_nonzero"] = sum(
                    1 for n, p in pm.named_parameters()
                    if p.requires_grad and ".encoder." in n and "lora_" in n and p.grad is not None and p.grad.abs().max() > 0
                )
                grad_checks["llm_lora_nonzero"] = sum(
                    1 for n, p in pm.named_parameters()
                    if p.requires_grad and ".llm." in n and "lora_" in n and p.grad is not None and p.grad.abs().max() > 0
                )
                grad_checks["proj_norm_nonzero"] = sum(
                    1 for n, p in pm.named_parameters()
                    if p.requires_grad and (".proj." in n or ".model.norm." in n or "base_model.model.norm." in n)
                    and p.grad is not None and p.grad.abs().max() > 0
                )
            opt.step()
            print(f"  Step {step}: loss = {loss_val:.5f}", flush=True)

        assert losses[2] < losses[0], f"Expected decreasing loss across 3 steps, got {losses}"
        assert grad_checks["enc_lora_nonzero"] == 24, f"Expected all 24 encoder LoRA A+B grads non-zero! {grad_checks}"
        assert grad_checks["llm_lora_nonzero"] == 28, f"Expected all 28 LLM LoRA A+B grads non-zero! {grad_checks}"
        assert grad_checks["proj_norm_nonzero"] == 3, f"Expected all 3 projector/norm grads non-zero! {grad_checks}"
        assert torch.equal(pm.get_base_model().encoder.conv1.weight, frozen_conv1_before), "Frozen conv1 mutated!"
        assert torch.equal(pm.get_base_model().llm.model.embed_tokens.weight, frozen_embed_before), "Frozen embed mutated!"
        assert torch.equal(pm.get_base_model().encoder.embed_positions.weight, frozen_pos_before), "Frozen embed_positions mutated!"
        print(f"[PASS] TEST 4: Decreasing loss {losses[0]:.4f} -> {losses[1]:.4f} -> {losses[2]:.4f}; grads={grad_checks}", flush=True)

        # ------------------------------------------------------------------
        # TEST 4B: BF16 Base + FP32 Trainable Autocast + Non-Mutating Eval
        # ------------------------------------------------------------------
        print("\n--- TEST 4B: BF16-Base / FP32-Trainable Mixed-Precision & Non-Mutating Eval ---", flush=True)
        bf_base, bf_tok, _, bf_classes = train_mod.load_hviske_v6(
            str(tiny_base_dir), dtype=torch.bfloat16, device="cpu"
        )
        bf_pm, _ = train_mod.apply_hviske_lora(
            bf_base, r=4, alpha=8, dropout=0.0, target_modules=targets, modules_to_save=mod_save
        )
        train_mod.enable_gradient_checkpointing(bf_pm)
        # Verify base frozen params are bf16 while all trainable params are fp32
        assert bf_pm.get_base_model().encoder.conv1.weight.dtype == torch.bfloat16
        assert all(p.dtype == torch.float32 for p in bf_pm.parameters() if p.requires_grad)

        bf_pm.train()
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            bf_out = bf_pm(feats, batch["mel_lens"], batch["input_ids"], batch["input_lens"])
        assert torch.isfinite(bf_out.loss), f"Non-finite BF16 autocast loss: {bf_out.loss}"
        bf_out.loss.backward()

        # Run mid-training non-mutating HviskeASR eval and verify trainable params STAY float32!
        bf_pm.eval()
        bf_asr = train_mod.build_non_mutating_asr(
            bf_pm, bf_tok, device="cpu", autocast_dtype=torch.bfloat16, use_autocast=True, classes=bf_classes
        )
        bf_hyp = bf_asr.transcribe(str(wav_dir / "dg1.wav"), cased=True, punctuated=True, max_new_tokens=6, num_beams=1)
        assert isinstance(bf_hyp, str)
        assert all(p.dtype == torch.float32 for p in bf_pm.parameters() if p.requires_grad), (
            "Mid-training eval mutated FP32 trainable parameters to BF16!"
        )
        print(
            f"[PASS] TEST 4B: BF16-base + FP32-trainable forward/backward (loss={bf_out.loss.item():.4f}) "
            f"& non-mutating HviskeASR eval preserved 100% FP32 trainable master weights!",
            flush=True,
        )

        # ------------------------------------------------------------------
        # TEST 5: save_pretrained -> merge_and_unload() Logit Equivalence + Export
        # ------------------------------------------------------------------
        print("\n--- TEST 5: merge_and_unload() Exact Logit Equivalence & Standalone Export ---", flush=True)
        pm.eval()
        with torch.no_grad():
            peft_out = pm(feats, batch["mel_lens"], batch["input_ids"], batch["input_lens"])
            peft_logits = peft_out.logits.detach().clone()

        lora_dir = tmp_root / "saved_lora"
        export_dir = tmp_root / "exported_standalone"
        pm.save_pretrained(str(lora_dir))

        export_info = train_mod.merge_and_export_hviske_v6(
            base_model_ref=str(tiny_base_dir),
            lora_dir=lora_dir,
            export_dir=export_dir,
            export_dtype=torch.float32,
            verify_reload=True,
        )
        assert export_info["reload_verification"]["verified"] is True

        # Load standalone exported dir with UNMODIFIED AutoModel.from_pretrained(..., trust_remote_code=True)
        standalone_model = AutoModel.from_pretrained(str(export_dir), trust_remote_code=True, dtype=torch.float32)
        standalone_model.eval()
        train_mod.verify_frame_rotary(standalone_model)
        assert standalone_model.llm.lm_head.weight is standalone_model.llm.model.embed_tokens.weight
        with torch.no_grad():
            merged_out = standalone_model(feats, batch["mel_lens"], batch["input_ids"], batch["input_lens"])
            merged_logits = merged_out.logits.detach()
        max_logit_diff = float((peft_logits - merged_logits).abs().max().item())
        assert max_logit_diff < 1e-5, f"Logit mismatch after merge_and_unload: {max_logit_diff}"
        print(
            f"[PASS] TEST 5: max_logit_diff(PEFT vs standalone merged AutoModel) = {max_logit_diff:.2e} (< 1e-5)!",
            flush=True,
        )

        # ------------------------------------------------------------------
        # TEST 6: HviskeASR.transcribe(..., cased=True, punctuated=True) Compatibility
        # ------------------------------------------------------------------
        print("\n--- TEST 6: HviskeASR.from_pretrained & transcribe() Compatibility ---", flush=True)
        cls_asr_export = get_class_from_dynamic_module("processing_whisper_qwen.HviskeASR", str(export_dir))
        asr = cls_asr_export.from_pretrained(str(export_dir), device="cpu", dtype=torch.float32)
        train_mod.verify_frame_rotary(asr.model)
        out_single_path = asr.transcribe(str(wav_dir / "dg1.wav"), cased=True, punctuated=True, max_new_tokens=8, num_beams=1)
        out_batch_waves = asr.transcribe(
            [sf.read(str(wav_dir / "dg1.wav"), dtype="float32")[0], sf.read(str(wav_dir / "en2da.wav"), dtype="float32")[0]],
            batch_size=2, cased=True, punctuated=True, max_new_tokens=8, num_beams=1,
        )
        assert isinstance(out_single_path, str)
        assert isinstance(out_batch_waves, list) and len(out_batch_waves) == 2 and all(isinstance(x, str) for x in out_batch_waves)
        print(
            f"[PASS] TEST 6: HviskeASR.transcribe succeeded (single len={len(out_single_path)}, batch={len(out_batch_waves)})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # TEST 7A: End-to-End CPU CLI Smoke Test of train_hviske_v6_danglish.py
        # ------------------------------------------------------------------
        print("\n--- TEST 7A: End-to-End CLI Smoke Test (train_hviske_v6_danglish.py) ---", flush=True)
        train_jsonl = tmp_root / "train_final.jsonl"
        val_jsonl = tmp_root / "val_final.jsonl"
        val_eval_jsonl = tmp_root / "val_eval_subset.jsonl"
        train_jsonl.write_text("\n".join(json.dumps(r) for r in raw_train_rows) + "\n", encoding="utf-8")
        val_jsonl.write_text("\n".join(json.dumps(r) for r in dedup_rows[:4]) + "\n", encoding="utf-8")
        val_eval_jsonl.write_text("\n".join(json.dumps(r) for r in dedup_rows) + "\n", encoding="utf-8")

        cli_out_dir = tmp_root / "cli_ckpt"
        cli_export_dir = tmp_root / "cli_export"
        summary = train_mod.main([
            "--base-model", str(tiny_base_dir),
            "--train-manifest", str(train_jsonl),
            "--val-manifest", str(val_jsonl),
            "--val-eval-manifest", str(val_eval_jsonl),
            "--output-dir", str(cli_out_dir),
            "--export-dir", str(cli_export_dir),
            "--lora-r", "4",
            "--lora-alpha", "8",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--eval-batch-size", "4",
            "--max-steps", "3",
            "--eval-steps", "2",
            "--log-steps", "1",
            "--eval-max-new-tokens", "8",
            "--eval-num-beams", "1",
            "--lr", "1e-3",
            "--no-bf16",
            "--device", "cpu",
            "--num-workers", "0",
            "--export-dtype", "fp32",
        ])
        assert (cli_out_dir / "best_lora" / "adapter_model.safetensors").exists()
        assert (cli_out_dir / "last_lora" / "adapter_model.safetensors").exists()
        assert (cli_out_dir / "eval_history.jsonl").exists()
        assert (cli_out_dir / "train_metrics.jsonl").exists()
        assert (cli_out_dir / "best_metrics.json").exists()
        assert (cli_export_dir / "model.safetensors").exists()
        assert summary["export_info"]["reload_verification"]["verified"] is True
        print("[PASS] TEST 7A: train_hviske_v6_danglish.py CLI completed & exported verified standalone checkpoint!", flush=True)

        # ------------------------------------------------------------------
        # TEST 7B: End-to-End CPU CLI Smoke Test of eval_hviske_v6_gpu.py
        # ------------------------------------------------------------------
        print("\n--- TEST 7B: End-to-End CLI Smoke Test (eval_hviske_v6_gpu.py) ---", flush=True)
        eval_hard_jsonl = tmp_root / "eval_hard_danglish.jsonl"
        eval_hard_rows = [
            {
                "clip_id": "eh_1", "audio_path": str(wav_dir / "dg1.wav"), "duration_s": 2.4,
                "text": "Vi skal lige deploye en ny feature til staging.", "bucket": "da_with_en",
                "english_terms": ["feature", "staging"], "danish_terms": ["skal", "lige"],
            },
            {
                "clip_id": "eh_2", "audio_path": str(wav_dir / "en2da.wav"), "duration_s": 3.1,
                "text": "We need to fix the pipeline. Hvis vi ikke gør det nu, fejler testen.", "bucket": "en_to_da",
                "dominant_lang": "en", "english_terms": ["pipeline"], "danish_terms": ["hvis", "ikke"],
            },
        ]
        eval_hard_jsonl.write_text("\n".join(json.dumps(r) for r in eval_hard_rows) + "\n", encoding="utf-8")
        eval_da_jsonl = tmp_root / "eval_fleurs_da.jsonl"
        eval_da_jsonl.write_text(json.dumps(dedup_rows[2]) + "\n", encoding="utf-8")

        eval_out_dir = tmp_root / "cli_eval"
        ev_res = eval_mod.main([
            "--models", f"tiny_stock={tiny_base_dir}", f"tiny_ft={cli_export_dir}",
            "--eval-sets", f"eval_hard_danglish={eval_hard_jsonl}", f"eval_fleurs_da={eval_da_jsonl}",
            "--out-dir", str(eval_out_dir),
            "--modes", "cased_punc,auto",
            "--batch-size", "2",
            "--num-beams", "1",
            "--max-new-tokens", "8",
            "--device", "cpu",
            "--dtype", "fp32",
        ])
        assert (eval_out_dir / "eval_results.json").exists()
        assert (eval_out_dir / "eval_summary.md").exists()
        assert (eval_out_dir / "predictions" / "tiny_ft.jsonl").exists()
        subbuckets = ev_res["models"][1]["buckets"]["eval_hard_danglish"]["cased_punc"]["subbuckets"]
        assert set(subbuckets.keys()) == {"da_with_en", "en_to_da"}, f"Missing subbuckets: {subbuckets.keys()}"
        print("[PASS] TEST 7B: eval_hviske_v6_gpu.py CLI wrote JSON, Markdown, predictions, and da_with_en/en_to_da slices!", flush=True)

        # ------------------------------------------------------------------
        # TEST 7C: End-to-End CPU Smoke Test of serve_danglish_hviske_v6.py
        # ------------------------------------------------------------------
        print("\n--- TEST 7C: End-to-End HTTP Smoke Test (serve_danglish_hviske_v6.py) ---", flush=True)
        transcriber = serve_mod.HviskeTranscriber(
            model_ref=str(cli_export_dir),
            model_alias="tiny-hviske-v6-test",
            device="cpu",
            dtype=torch.float32,
            num_beams=1,
            max_new_tokens=8,
        )
        server = serve_mod.create_server(
            transcriber, host="127.0.0.1", port=0, api_key="secret-test-key", quiet=True
        )
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            base_url = f"http://127.0.0.1:{port}"
            # 1. GET /health (no auth required)
            with urllib.request.urlopen(f"{base_url}/health", timeout=10) as resp:
                assert resp.status == 200
                health = json.loads(resp.read().decode("utf-8"))
                assert health["status"] == "ok" and health["model"] == "tiny-hviske-v6-test"

            # 2. Unauthorized /v1/models rejected with 401
            got_401 = False
            try:
                urllib.request.urlopen(f"{base_url}/v1/models", timeout=10)
            except urllib.error.HTTPError as err:
                got_401 = err.code == 401
            assert got_401, "Expected 401 for missing Bearer token!"

            # 3. Authorized /v1/models
            req_m = urllib.request.Request(
                f"{base_url}/v1/models", headers={"Authorization": "Bearer secret-test-key"}
            )
            with urllib.request.urlopen(req_m, timeout=10) as resp:
                models_resp = json.loads(resp.read().decode("utf-8"))
                assert models_resp["data"][0]["id"] == "tiny-hviske-v6-test"

            # 4. POST /v1/audio/transcriptions across json, text, verbose_json, srt, vtt
            wav_bytes = (wav_dir / "dg1.wav").read_bytes()
            for fmt in ("json", "text", "verbose_json", "srt", "vtt"):
                ctype, payload = encode_multipart_payload(
                    {"model": "tiny-hviske-v6-test", "response_format": fmt, "language": "da"},
                    ("file", "dg1.wav", wav_bytes, "audio/wav"),
                )
                req = urllib.request.Request(
                    f"{base_url}/v1/audio/transcriptions",
                    data=payload,
                    headers={
                        "Content-Type": ctype,
                        "Authorization": "Bearer secret-test-key",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    assert resp.status == 200
                    body = resp.read().decode("utf-8")
                    if fmt == "json":
                        obj = json.loads(body)
                        assert "text" in obj and isinstance(obj["text"], str)
                    elif fmt == "verbose_json":
                        obj = json.loads(body)
                        assert obj["task"] == "transcribe" and obj["duration"] > 2.0 and "segments" in obj
                    elif fmt == "vtt":
                        assert body.startswith("WEBVTT")
                    elif fmt == "srt":
                        assert "-->" in body
            print("[PASS] TEST 7C: HTTP server passed /health, /v1/models, Bearer auth, and all 5 response formats!", flush=True)
        finally:
            server.shutdown()
            server.server_close()
            transcriber.close()

        print("\n=== ALL 7 CPU UNIT & INTEGRATION TESTS PASSED 100%! ===", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
