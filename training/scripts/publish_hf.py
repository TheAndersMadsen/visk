#!/usr/bin/env python3
"""Publish a Visk model to the Hugging Face Hub.

Uploads an exported model folder (transformers format), extra files such as GGML/GGUF builds
(optionally renamed), and a model card. The repo is created private unless --public is given, so a
release can be checked before anyone sees it. Reads the token from HF_TOKEN; never pass it as an
argument.

  HF_TOKEN=... publish_hf.py --repo AndersdoesTech/visk-danglish-turbo \
      --model-dir models/exports/turbo_danglish_v2_whisper \
      --file models/ggml/turbo_danglish_v2_whisper/ggml-turbo_danglish_v2_whisper-q8_0.bin=ggml-visk-danglish-turbo-q8_0.bin \
      --card hf/visk-danglish-turbo/README.md --message "Danglish Turbo v2"
"""
import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

SKIP = ["export_manifest.json", "*.bak", "*.pre_*", "training_args.bin", "optimizer.pt", "trainer_state*"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="namespace/name")
    ap.add_argument("--model-dir", help="folder with config.json, model.safetensors, tokenizer files ...")
    ap.add_argument("--file", action="append", default=[], help="local_path[=name_in_repo]; repeatable")
    ap.add_argument("--card", help="model card (uploaded as README.md)")
    ap.add_argument("--message", default="Upload model")
    ap.add_argument("--public", action="store_true", help="create the repo public (default: private)")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set")
    api = HfApi(token=token)
    url = api.create_repo(args.repo, repo_type="model", private=not args.public, exist_ok=True)
    print(f"[hf] repo {url}", flush=True)

    if args.model_dir:
        print(f"[hf] uploading {args.model_dir}", flush=True)
        api.upload_folder(repo_id=args.repo, folder_path=args.model_dir, ignore_patterns=SKIP,
                          commit_message=f"{args.message}: transformers weights")
    for spec in args.file:
        local, _, name = spec.partition("=")
        name = name or Path(local).name
        print(f"[hf] uploading {local} -> {name} ({Path(local).stat().st_size / 1e9:.2f} GB)", flush=True)
        api.upload_file(repo_id=args.repo, path_or_fileobj=local, path_in_repo=name,
                        commit_message=f"{args.message}: {name}")
    if args.card:
        api.upload_file(repo_id=args.repo, path_or_fileobj=args.card, path_in_repo="README.md",
                        commit_message=f"{args.message}: model card")
    print(f"[hf] done {args.repo}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
