#!/usr/bin/env python3
"""
Phase 1 WiSE-FT Weight Merging & GGML Export Pipeline for Danglish Whisper ASR.

Supports:
  - Uniform blending: theta = (1 - alpha) * base + alpha * danish
  - Asymmetric component blending:
      --alpha-enc             : model.encoder.* weights (Danish acoustics/phonemes)
      --alpha-dec             : model.decoder.* weights (English + code-switching LM)
      --alpha-proj            : model.decoder.embed_tokens.weight & proj_out.weight
                                (kept strictly tied; whisper.cpp uses token_embedding for both)
      --alpha-enc-pos         : model.encoder.embed_positions.weight (defaults to alpha_enc)
      --alpha-dec-pos         : model.decoder.embed_positions.weight (defaults to alpha_dec)
      --alpha-special-tokens  : optional separate alpha for ALL special + timestamp rows [50257:]
                                of embed_tokens.weight (protects EOT, langs, nospeech, timestamps)
      --alpha-lang-nospeech   : optional separate alpha for language + task/prev/nospeech rows
                                [50259:50364] (inclusive 50259..50363), keeping EOT (50257),
                                SOT (50258), notimestamps (50364), and timestamps (50365..51865)
                                aligned with alpha_proj (or alpha_special_tokens if also set)
  - Linear interpolation (LERP) or Spherical Linear Interpolation (SLERP)
  - Strict float16 safetensors export + clean OpenAI base config/tokenizer copying
    (preserves OpenAI multilingual config.json, generation_config.json, vocab.json, added_tokens.json)
  - Optional end-to-end GGML conversion (convert-h5-to-ggml.py -> whisper-quantize)

Memory footprint: streams tensors lazily via safetensors.safe_open so peak RAM stays ~4-8 GB
even for Whisper Large V3 (1.55B params).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

IGNORE_PATTERNS = ["*.msgpack", "*.bin", "*.h5", "*fp32*", "*.ot"]

# Files copied verbatim from the OpenAI base model to preserve clean multilingual
# config, generation_config, tokenizer, and whisper.cpp converter compatibility.
BASE_METADATA_FILES = [
    "config.json",
    "generation_config.json",
    "vocab.json",
    "added_tokens.json",
    "merges.txt",
    "normalizer.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
]

SPECIAL_TOKEN_START_ID = 50257   # <|endoftext|> .. <|30.00|> (51865)
LANG_NOSPEECH_START_ID = 50259   # <|en|> (50259) .. <|nospeech|> (50363) inclusive
LANG_NOSPEECH_END_EXCL = 50364   # exclusive bound (50364 is <|notimestamps|>)


class LazySafetensorsReader:
    """Memory-efficient lazy reader supporting single or sharded safetensors checkpoints."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._handles: Dict[Path, object] = {}
        self._key_to_file: Dict[str, Path] = {}
        self.metadata: Dict[str, str] = {}

        single = model_dir / "model.safetensors"
        index = model_dir / "model.safetensors.index.json"
        if single.exists():
            h = safe_open(single, framework="pt", device="cpu")
            self._handles[single] = h
            self.metadata = dict(h.metadata() or {})
            for k in h.keys():
                self._key_to_file[k] = single
        elif index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
            for k, rel_file in weight_map.items():
                shard_path = model_dir / rel_file
                if shard_path not in self._handles:
                    h = safe_open(shard_path, framework="pt", device="cpu")
                    self._handles[shard_path] = h
                    if not self.metadata and h.metadata():
                        self.metadata = dict(h.metadata())
                self._key_to_file[k] = shard_path
        else:
            raise FileNotFoundError(
                f"No model.safetensors or model.safetensors.index.json found in {model_dir}"
            )

    def keys(self) -> List[str]:
        return sorted(self._key_to_file.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._handles[self._key_to_file[key]].get_tensor(key)

    def close(self) -> None:
        self._handles.clear()
        self._key_to_file.clear()


def resolve_model_dir(model_ref: str) -> Path:
    """Resolve a local path or Hugging Face repo ID (prefers local HF cache)."""
    p = Path(model_ref).expanduser()
    if p.exists() and p.is_dir():
        return p.resolve()
    try:
        cached = snapshot_download(
            repo_id=model_ref,
            local_files_only=True,
            ignore_patterns=IGNORE_PATTERNS,
        )
        return Path(cached)
    except Exception:
        downloaded = snapshot_download(
            repo_id=model_ref,
            local_files_only=False,
            ignore_patterns=IGNORE_PATTERNS,
        )
        return Path(downloaded)


def slerp_tensor(t0: torch.Tensor, t1: torch.Tensor, alpha: float, dot_threshold: float = 0.9995) -> torch.Tensor:
    """
    Numerically stable SLERP in float32 with linear norm interpolation.

    Guarantees exact endpoints (alpha=0 -> t0, alpha=1 -> t1) and gracefully falls
    back to linear interpolation when vectors are nearly collinear or zero-norm.
    """
    if alpha <= 0.0:
        return t0.clone()
    if alpha >= 1.0:
        return t1.clone()

    v0 = t0.reshape(-1)
    v1 = t1.reshape(-1)
    n0 = torch.linalg.vector_norm(v0)
    n1 = torch.linalg.vector_norm(v1)
    if n0.item() < 1e-12 or n1.item() < 1e-12:
        return (1.0 - alpha) * t0 + alpha * t1

    u0 = v0 / n0
    u1 = v1 / n1
    dot = torch.clamp(torch.dot(u0, u1), -1.0, 1.0)

    if abs(dot.item()) > dot_threshold:
        return (1.0 - alpha) * t0 + alpha * t1

    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if abs(sin_omega.item()) < 1e-8:
        return (1.0 - alpha) * t0 + alpha * t1

    w0 = torch.sin((1.0 - alpha) * omega) / sin_omega
    w1 = torch.sin(alpha * omega) / sin_omega
    interp_dir = w0 * u0 + w1 * u1
    interp_norm = (1.0 - alpha) * n0 + alpha * n1
    return (interp_dir * interp_norm).reshape(t0.shape)


def blend_tensor(t_base: torch.Tensor, t_da: torch.Tensor, alpha: float, method: str) -> torch.Tensor:
    """Blend two tensors in float32 using linear interpolation or SLERP."""
    if alpha == 0.0:
        return t_base.float()
    if alpha == 1.0:
        return t_da.float()
    b = t_base.float()
    d = t_da.float()
    if method == "linear":
        return (1.0 - alpha) * b + alpha * d
    elif method == "slerp":
        return slerp_tensor(b, d, alpha)
    else:
        raise ValueError(f"Unsupported blend method: {method}")


def classify_key(key: str) -> str:
    """Map a Whisper state_dict key to its component group."""
    if key in ("model.decoder.embed_tokens.weight", "proj_out.weight"):
        return "proj"
    if key == "model.encoder.embed_positions.weight":
        return "enc_pos"
    if key == "model.decoder.embed_positions.weight":
        return "dec_pos"
    if key.startswith("model.encoder."):
        return "enc"
    if key.startswith("model.decoder."):
        return "dec"
    raise ValueError(f"Unrecognized Whisper state_dict key: {key}")


def copy_base_metadata(base_dir: Path, out_dir: Path) -> List[str]:
    """Copy clean multilingual config, generation_config, and tokenizer files from base model."""
    copied = []
    for fname in BASE_METADATA_FILES:
        src = base_dir / fname
        if src.exists():
            dst = out_dir / fname
            shutil.copy2(src, dst)
            copied.append(fname)

    # Verify essential files required by transformers & convert-h5-to-ggml.py
    required = ["config.json", "generation_config.json", "vocab.json", "added_tokens.json"]
    missing = [f for f in required if not (out_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Base model {base_dir} is missing required files: {missing}")

    # Guarantee config.json advertises float16 dtype cleanly without altering multilingual settings
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["torch_dtype"] = "float16"
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    return copied


def export_to_ggml(
    hf_dir: Path,
    ggml_out_dir: Path,
    model_stem: str,
    quantize_types: List[str],
    keep_f16: bool,
    convert_script: Path,
    whisper_repo: Path,
    quantize_bin: Path,
) -> Dict[str, str]:
    """Run convert-h5-to-ggml.py and optional whisper-quantize passes."""
    ggml_out_dir.mkdir(parents=True, exist_ok=True)
    if not convert_script.exists():
        raise FileNotFoundError(f"convert-h5-to-ggml.py not found at {convert_script}")
    if not (whisper_repo / "whisper/assets/mel_filters.npz").exists():
        raise FileNotFoundError(f"mel_filters.npz not found under {whisper_repo}/whisper/assets/")

    exported: Dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix=f".tmp_ggml_{model_stem}_", dir=str(ggml_out_dir)) as tmp_dir:
        tmp_path = Path(tmp_dir)
        cmd = [sys.executable, str(convert_script), str(hf_dir), str(whisper_repo), str(tmp_path)]
        print(f"[GGML] Running: {' '.join(cmd)}", flush=True)
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:], file=sys.stderr)
            print(res.stderr[-2000:], file=sys.stderr)
            raise RuntimeError(f"convert-h5-to-ggml.py failed with exit code {res.returncode}")

        raw_bin = tmp_path / "ggml-model.bin"
        if not raw_bin.exists():
            raise FileNotFoundError(f"Expected {raw_bin} was not created by convert-h5-to-ggml.py")

        f16_path = ggml_out_dir / f"{model_stem}-f16.bin"
        shutil.move(str(raw_bin), str(f16_path))
        print(
            f"[GGML] Exported f16 -> {f16_path} ({f16_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s",
            flush=True,
        )
        exported["f16"] = str(f16_path)

    for qtype in quantize_types:
        if not quantize_bin.exists():
            raise FileNotFoundError(f"whisper-quantize not found at {quantize_bin}")
        q_path = ggml_out_dir / f"{model_stem}-{qtype}.bin"
        qcmd = [str(quantize_bin), str(f16_path), str(q_path), qtype]
        print(f"[GGML] Running: {' '.join(qcmd)}", flush=True)
        t0 = time.time()
        res = subprocess.run(qcmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:], file=sys.stderr)
            print(res.stderr[-2000:], file=sys.stderr)
            raise RuntimeError(f"whisper-quantize ({qtype}) failed with exit code {res.returncode}")
        print(
            f"[GGML] Quantized {qtype} -> {q_path} ({q_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s",
            flush=True,
        )
        exported[qtype] = str(q_path)

    if quantize_types and not keep_f16:
        f16_path.unlink(missing_ok=True)
        exported.pop("f16", None)
        print(f"[GGML] Removed intermediate {f16_path} (--no-keep-f16)", flush=True)

    return exported


def parse_args() -> argparse.Namespace:
    danish_root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
    p = argparse.ArgumentParser(
        description="WiSE-FT weight merging (uniform or asymmetric enc/dec/proj, linear or SLERP) & GGML export for Whisper/Edda."
    )
    p.add_argument("--base", required=True, help="OpenAI base Whisper HF repo ID or local dir")
    p.add_argument("--danish", required=True, help="Danish fine-tuned (Edda) HF repo ID or local dir")
    p.add_argument("--output-dir", required=True, help="Output directory for merged HF checkpoint")

    # Blending alphas: theta = (1 - alpha) * base + alpha * danish
    p.add_argument("--alpha", type=float, default=None, help="Uniform alpha for all components (0=base, 1=danish)")
    p.add_argument("--alpha-enc", type=float, default=None, help="Alpha for model.encoder.* weights")
    p.add_argument("--alpha-dec", type=float, default=None, help="Alpha for model.decoder.* weights")
    p.add_argument(
        "--alpha-proj",
        type=float,
        default=None,
        help="Alpha for model.decoder.embed_tokens.weight & proj_out.weight (defaults to --alpha-dec)",
    )
    p.add_argument("--alpha-enc-pos", type=float, default=None, help="Alpha for encoder.embed_positions (defaults to --alpha-enc)")
    p.add_argument("--alpha-dec-pos", type=float, default=None, help="Alpha for decoder.embed_positions (defaults to --alpha-dec)")
    p.add_argument(
        "--alpha-special-tokens",
        type=float,
        default=None,
        help="Optional separate alpha for ALL special+timestamp embedding rows [50257:] (defaults to --alpha-proj)",
    )
    p.add_argument(
        "--alpha-lang-nospeech",
        type=float,
        default=None,
        help="Optional separate alpha for language+task+nospeech rows [50259..50363] inclusive, leaving EOT (50257), SOT (50258), notimestamps (50364), and timestamps (50365..51865) aligned with --alpha-proj",
    )
    p.add_argument("--method", choices=["linear", "slerp"], default="linear", help="Interpolation method (default: linear)")

    # GGML export options
    p.add_argument("--export-ggml", action="store_true", help="Convert merged HF checkpoint to GGML format")
    p.add_argument(
        "--ggml-out-dir",
        type=str,
        default=None,
        help="Directory for GGML outputs (default: ~/danglish-asr/models/ggml/<output_dir_name>)",
    )
    p.add_argument(
        "--quantize",
        type=str,
        default="",
        help="Comma-separated whisper.cpp quant types, e.g. 'q8_0,q5_0' (empty = f16 only)",
    )
    p.add_argument(
        "--no-keep-f16",
        action="store_true",
        help="Delete intermediate f16 GGML file after quantization succeeds",
    )
    p.add_argument(
        "--convert-script",
        type=str,
        default=str(danish_root / "tools/whisper.cpp/models/convert-h5-to-ggml.py"),
    )
    p.add_argument(
        "--whisper-repo",
        type=str,
        default=str(danish_root / "tools/openai-whisper"),
    )
    p.add_argument(
        "--quantize-bin",
        type=str,
        default=str(danish_root / "bin/whisper-quantize"),
    )
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output directory")
    return p.parse_args()


def validate_alpha(name: str, val: float) -> None:
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")


def main() -> None:
    args = parse_args()

    alpha_enc = args.alpha_enc if args.alpha_enc is not None else args.alpha
    alpha_dec = args.alpha_dec if args.alpha_dec is not None else args.alpha
    if alpha_enc is None or alpha_dec is None:
        raise ValueError("Specify --alpha OR both --alpha-enc and --alpha-dec.")

    alpha_proj = args.alpha_proj if args.alpha_proj is not None else alpha_dec
    alpha_enc_pos = args.alpha_enc_pos if args.alpha_enc_pos is not None else alpha_enc
    alpha_dec_pos = args.alpha_dec_pos if args.alpha_dec_pos is not None else alpha_dec
    alpha_special = args.alpha_special_tokens
    alpha_lang_nospeech = args.alpha_lang_nospeech

    for n, v in [
        ("alpha_enc", alpha_enc),
        ("alpha_dec", alpha_dec),
        ("alpha_proj", alpha_proj),
        ("alpha_enc_pos", alpha_enc_pos),
        ("alpha_dec_pos", alpha_dec_pos),
    ]:
        validate_alpha(n, v)
    if alpha_special is not None:
        validate_alpha("alpha_special_tokens", alpha_special)
    if alpha_lang_nospeech is not None:
        validate_alpha("alpha_lang_nospeech", alpha_lang_nospeech)

    alphas = {
        "enc": alpha_enc,
        "dec": alpha_dec,
        "proj": alpha_proj,
        "enc_pos": alpha_enc_pos,
        "dec_pos": alpha_dec_pos,
    }

    out_dir = Path(args.output_dir).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory {out_dir} is non-empty. Pass --overwrite to replace it.")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    base_dir = resolve_model_dir(args.base)
    da_dir = resolve_model_dir(args.danish)

    print(f"[WiSE-FT] Base   : {args.base} ({base_dir})", flush=True)
    print(f"[WiSE-FT] Danish : {args.danish} ({da_dir})", flush=True)
    print(f"[WiSE-FT] Output : {out_dir}", flush=True)
    extra_parts = []
    if alpha_special is not None:
        extra_parts.append(f"special_tokens={alpha_special}")
    if alpha_lang_nospeech is not None:
        extra_parts.append(f"lang_nospeech={alpha_lang_nospeech}")
    extra_str = (" | " + " | ".join(extra_parts)) if extra_parts else ""
    print(f"[WiSE-FT] Method : {args.method} | alphas={alphas}{extra_str}", flush=True)

    rb = LazySafetensorsReader(base_dir)
    rd = LazySafetensorsReader(da_dir)

    base_keys = rb.keys()
    da_keys = rd.keys()
    if base_keys != da_keys:
        only_b = sorted(set(base_keys) - set(da_keys))
        only_d = sorted(set(da_keys) - set(base_keys))
        raise ValueError(f"State dict keys mismatch! only_base={only_b}, only_danish={only_d}")

    merged_state: Dict[str, torch.Tensor] = {}
    group_stats: Dict[str, Dict[str, float]] = {}

    ordered_keys = sorted(base_keys, key=lambda k: (0 if k == "model.decoder.embed_tokens.weight" else 1, k))

    for key in ordered_keys:
        if key == "proj_out.weight" and "model.decoder.embed_tokens.weight" in merged_state:
            merged_state[key] = merged_state["model.decoder.embed_tokens.weight"].clone()
            continue

        group = classify_key(key)
        a = alphas[group]

        tb = rb.get_tensor(key)
        td = rd.get_tensor(key)
        if tb.shape != td.shape:
            raise ValueError(f"Shape mismatch for {key}: base={tuple(tb.shape)} vs danish={tuple(td.shape)}")

        if key == "model.decoder.embed_tokens.weight" and (
            alpha_special is not None or alpha_lang_nospeech is not None
        ):
            merged_f32 = blend_tensor(tb, td, a, args.method)
            if alpha_special is not None:
                merged_f32[SPECIAL_TOKEN_START_ID:] = blend_tensor(
                    tb[SPECIAL_TOKEN_START_ID:],
                    td[SPECIAL_TOKEN_START_ID:],
                    alpha_special,
                    args.method,
                )
            if alpha_lang_nospeech is not None:
                merged_f32[LANG_NOSPEECH_START_ID:LANG_NOSPEECH_END_EXCL] = blend_tensor(
                    tb[LANG_NOSPEECH_START_ID:LANG_NOSPEECH_END_EXCL],
                    td[LANG_NOSPEECH_START_ID:LANG_NOSPEECH_END_EXCL],
                    alpha_lang_nospeech,
                    args.method,
                )
        else:
            merged_f32 = blend_tensor(tb, td, a, args.method)

        if not torch.isfinite(merged_f32).all():
            raise RuntimeError(f"Non-finite values detected in merged tensor {key}!")

        merged_f16 = merged_f32.to(torch.float16).contiguous()
        if not torch.isfinite(merged_f16).all():
            raise RuntimeError(f"Overflow to Inf/NaN when casting {key} to float16!")

        merged_state[key] = merged_f16

        st = group_stats.setdefault(group, {"tensors": 0, "params": 0, "alpha": a})
        st["tensors"] += 1
        st["params"] += merged_f16.numel()

        del tb, td, merged_f32

    rb.close()
    rd.close()

    st_out = out_dir / "model.safetensors"
    save_file(merged_state, str(st_out), metadata={"format": "pt"})
    st_size_mb = st_out.stat().st_size / 1e6
    print(
        f"[WiSE-FT] Saved {len(merged_state)} float16 tensors -> {st_out} ({st_size_mb:.1f} MB) in {time.time() - t_start:.1f}s",
        flush=True,
    )

    del merged_state
    gc.collect()

    copied_files = copy_base_metadata(base_dir, out_dir)
    print(f"[WiSE-FT] Copied {len(copied_files)} clean OpenAI base metadata files: {copied_files}", flush=True)

    ggml_exports: Dict[str, str] = {}
    if args.export_ggml:
        danish_root = Path(os.environ.get("DANGLISH_ROOT", str(Path.home() / "danglish-asr")))
        ggml_dir = (
            Path(args.ggml_out_dir).expanduser().resolve()
            if args.ggml_out_dir
            else (danish_root / "models/ggml" / out_dir.name)
        )
        qtypes = [q.strip() for q in args.quantize.split(",") if q.strip() and q.strip().lower() != "none"]
        ggml_exports = export_to_ggml(
            hf_dir=out_dir,
            ggml_out_dir=ggml_dir,
            model_stem=f"ggml-{out_dir.name}",
            quantize_types=qtypes,
            keep_f16=not args.no_keep_f16,
            convert_script=Path(args.convert_script).expanduser(),
            whisper_repo=Path(args.whisper_repo).expanduser(),
            quantize_bin=Path(args.quantize_bin).expanduser(),
        )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_ref": args.base,
        "base_path": str(base_dir),
        "danish_ref": args.danish,
        "danish_path": str(da_dir),
        "output_dir": str(out_dir),
        "method": args.method,
        "dtype": "float16",
        "alphas": {
            **alphas,
            "special_tokens": alpha_special,
            "lang_nospeech": alpha_lang_nospeech,
        },
        "total_keys": len(base_keys),
        "safetensors_mb": round(st_size_mb, 2),
        "group_stats": group_stats,
        "copied_base_files": copied_files,
        "ggml_exports": ggml_exports,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    manifest_path = out_dir / "merge_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[WiSE-FT] Wrote manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
