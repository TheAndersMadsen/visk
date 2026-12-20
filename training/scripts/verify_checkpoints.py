#!/usr/bin/env python3
"""Verify exact state_dict, config, generation_config, and tokenizer alignment for Whisper/Edda pairs."""

import hashlib
import json
from pathlib import Path
import torch
from safetensors import safe_open
from huggingface_hub import snapshot_download

IGNORE_PATTERNS = ["*.msgpack", "*.bin", "*.h5", "*fp32*", "*.ot"]

PAIRS = [
    ("large-v3", "openai/whisper-large-v3", "danish-foundation-models/edda-v0.2-large"),
    ("turbo", "openai/whisper-large-v3-turbo", "danish-foundation-models/edda-v0.2"),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diff_json(a: dict, b: dict, prefix: str = "") -> dict:
    diffs = {}
    for k in sorted(set(a.keys()) | set(b.keys())):
        if k not in a:
            diffs[prefix + k] = {"base": "<MISSING>", "danish": b[k]}
        elif k not in b:
            diffs[prefix + k] = {"base": a[k], "danish": "<MISSING>"}
        elif a[k] != b[k]:
            if isinstance(a[k], dict) and isinstance(b[k], dict):
                diffs.update(diff_json(a[k], b[k], prefix + k + "."))
            else:
                diffs[prefix + k] = {"base": a[k], "danish": b[k]}
    return diffs


def main():
    report = {}
    for name, base_repo, da_repo in PAIRS:
        print(f"\n================ {name}: {base_repo} vs {da_repo} ================", flush=True)
        base_dir = Path(snapshot_download(base_repo, local_files_only=True, ignore_patterns=IGNORE_PATTERNS))
        da_dir = Path(snapshot_download(da_repo, local_files_only=True, ignore_patterns=IGNORE_PATTERNS))

        pair_rep = {
            "base_repo": base_repo,
            "base_path": str(base_dir),
            "danish_repo": da_repo,
            "danish_path": str(da_dir),
            "files": {},
        }

        for fname in [
            "vocab.json",
            "added_tokens.json",
            "merges.txt",
            "normalizer.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "processor_config.json",
        ]:
            bp, dp = base_dir / fname, da_dir / fname
            if bp.exists() and dp.exists():
                same = sha256_file(bp) == sha256_file(dp)
                print(f"  {fname:28s}: identical={same} (base={bp.stat().st_size}B, da={dp.stat().st_size}B)")
                entry = {"identical": same, "base_bytes": bp.stat().st_size, "da_bytes": dp.stat().st_size}
                if not same and fname.endswith(".json"):
                    d = diff_json(json.loads(bp.read_text()), json.loads(dp.read_text()))
                    print(f"    JSON diffs: {d}")
                    entry["diffs"] = d
                pair_rep["files"][fname] = entry
            else:
                print(f"  {fname:28s}: base_exists={bp.exists()}, da_exists={dp.exists()}")
                pair_rep["files"][fname] = {"base_exists": bp.exists(), "da_exists": dp.exists()}

        for fname in ["config.json", "generation_config.json"]:
            bj = json.loads((base_dir / fname).read_text())
            dj = json.loads((da_dir / fname).read_text())
            diffs = diff_json(bj, dj)
            print(f"  {fname} diffs ({len(diffs)} keys):")
            for k, v in diffs.items():
                vb, vd = v["base"], v["danish"]
                if isinstance(vb, list) and len(vb) > 10:
                    vb = f"<list len={len(vb)} first5={vb[:5]}>"
                if isinstance(vd, list) and len(vd) > 10:
                    vd = f"<list len={len(vd)} first5={vd[:5]}>"
                print(f"    {k}: base={vb} | da={vd}")
            pair_rep[f"diff_{fname}"] = diffs

        base_st = base_dir / "model.safetensors"
        da_st = da_dir / "model.safetensors"
        with safe_open(base_st, framework="pt", device="cpu") as fb, safe_open(da_st, framework="pt", device="cpu") as fd:
            base_keys = set(fb.keys())
            da_keys = set(fd.keys())
            only_base = sorted(base_keys - da_keys)
            only_da = sorted(da_keys - base_keys)
            common = sorted(base_keys & da_keys)
            print(f"  Safetensors metadata: base={fb.metadata()}, da={fd.metadata()}")
            print(f"  Total keys: base={len(base_keys)}, da={len(da_keys)}, common={len(common)}")
            print(f"  Only in base: {only_base}")
            print(f"  Only in da:   {only_da}")

            shape_mismatches = []
            dtype_summary_base = {}
            dtype_summary_da = {}
            dtype_mismatches = []
            groups = {}
            non_finite_base = []
            non_finite_da = []

            for k in common:
                tb = fb.get_tensor(k)
                td = fd.get_tensor(k)
                dt_b, dt_d = str(tb.dtype), str(td.dtype)
                dtype_summary_base[dt_b] = dtype_summary_base.get(dt_b, 0) + 1
                dtype_summary_da[dt_d] = dtype_summary_da.get(dt_d, 0) + 1
                if list(tb.shape) != list(td.shape):
                    shape_mismatches.append((k, list(tb.shape), list(td.shape)))
                if dt_b != dt_d:
                    dtype_mismatches.append((k, dt_b, dt_d))
                if not torch.isfinite(tb).all():
                    non_finite_base.append(k)
                if not torch.isfinite(td).all():
                    non_finite_da.append(k)

                xb = tb.float().reshape(-1)
                xd = td.float().reshape(-1)
                delta = (xd - xb).norm().item()
                nb = xb.norm().item()
                nd = xd.norm().item()
                rel = delta / (nb + 1e-12)
                cos = (torch.dot(xb, xd) / (nb * nd + 1e-12)).item()

                if "embed_tokens" in k or "proj_out" in k:
                    g = "embed_and_proj"
                elif k.startswith("model.encoder.embed_positions"):
                    g = "encoder_pos_emb"
                elif k.startswith("model.decoder.embed_positions"):
                    g = "decoder_pos_emb"
                elif k.startswith("model.encoder."):
                    g = "encoder"
                elif k.startswith("model.decoder."):
                    g = "decoder"
                else:
                    g = "other"

                st = groups.setdefault(
                    g, {"count": 0, "sum_rel": 0.0, "sum_cos": 0.0, "max_rel": 0.0, "exact_same": 0, "params": 0}
                )
                st["count"] += 1
                st["sum_rel"] += rel
                st["sum_cos"] += cos
                st["max_rel"] = max(st["max_rel"], rel)
                st["params"] += tb.numel()
                if delta == 0.0:
                    st["exact_same"] += 1

            for label, fobj, ks in [("base", fb, base_keys), ("da", fd, da_keys)]:
                has_proj = "proj_out.weight" in ks
                has_emb = "model.decoder.embed_tokens.weight" in ks
                if has_proj and has_emb:
                    eq = torch.equal(fobj.get_tensor("proj_out.weight"), fobj.get_tensor("model.decoder.embed_tokens.weight"))
                    print(f"  Weight tying ({label}): proj_out.weight present={has_proj}, equal_to_embed_tokens={eq}")
                else:
                    print(f"  Weight tying ({label}): proj_out.weight present={has_proj}, embed_tokens present={has_emb}")

            print(f"  Base dtypes: {dtype_summary_base}")
            print(f"  DA   dtypes: {dtype_summary_da}")
            print(f"  Shape mismatches: {len(shape_mismatches)}")
            print(f"  Dtype mismatches: {len(dtype_mismatches)}")
            print(f"  Non-finite tensors: base={len(non_finite_base)}, da={len(non_finite_da)}")
            print("  Component drift stats (DA vs Base):")
            comp_stats = {}
            for g, st in sorted(groups.items()):
                c = st["count"]
                mr = st["sum_rel"] / c
                mc = st["sum_cos"] / c
                print(
                    f"    {g:18s}: n={c:3d}, params={st['params']:11,d}, "
                    f"mean_rel_L2={mr:.5f}, max_rel_L2={st['max_rel']:.5f}, "
                    f"mean_cos={mc:.6f}, exact_same={st['exact_same']}"
                )
                comp_stats[g] = {
                    "count": c,
                    "params": st["params"],
                    "mean_rel_L2": round(mr, 6),
                    "max_rel_L2": round(st["max_rel"], 6),
                    "mean_cos": round(mc, 6),
                    "exact_same": st["exact_same"],
                }

            pair_rep["safetensors"] = {
                "base_key_count": len(base_keys),
                "da_key_count": len(da_keys),
                "only_base": only_base,
                "only_da": only_da,
                "shape_mismatches": shape_mismatches,
                "dtype_mismatches_count": len(dtype_mismatches),
                "base_dtypes": dtype_summary_base,
                "da_dtypes": dtype_summary_da,
                "non_finite_base": non_finite_base,
                "non_finite_da": non_finite_da,
                "base_metadata": fb.metadata(),
                "da_metadata": fd.metadata(),
                "component_drift": comp_stats,
            }

        report[name] = pair_rep

    out_path = Path.home() / "danglish-asr/logs/checkpoint_verification.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved verification report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
