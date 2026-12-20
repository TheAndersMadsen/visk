---
language:
- da
- en
license: apache-2.0
base_model: Qwen/Qwen3-4B
pipeline_tag: text-generation
library_name: gguf
tags:
- gguf
- llama.cpp
- danish
- danglish
- dictation
---

# Visk Danglish Formatter

A small local language model that cleans up dictated text before Visk types it. It takes the raw
transcript from [Visk Danglish Turbo](https://huggingface.co/AndersdoesTech/visk-danglish-turbo) and the
app you are typing in, and returns text that fits that app. It does not translate, so Danish stays Danish
and English stays English.

| Raw transcript | Formatted for Slack |
|---|---|
| øh hey team kan vi lige kigge på vores kubernetes deployment inden deploy i eftermiddag | Hey team, kan vi lige kigge på vores Kubernetes deployment inden deploy i eftermiddag? |

What it fixes:
- Punctuation and capitalisation.
- Fillers ("øh", "um") and stutters.
- False full stops from speech pauses ("den der. Der model til. At fikse" → "den der model til at fikse").
- Spoken punctuation, code identifiers in backticks, and email greetings and sign-offs.

| | |
|---|---|
| Base | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |
| File | `visk-danglish-formatter-Q4_K_M.gguf` (2.5 GB) |
| Modes | `code`, `slack`, `imessage`, `email`, `document` |
| Output | JSON: `{"text": ...}`, or `{"greeting", "body", "closing"}` for email |
| Licence | Apache-2.0 |

## Use it

Visk runs it with `llama-server` from llama.cpp:

```bash
hf download AndersdoesTech/visk-danglish-formatter visk-danglish-formatter-Q4_K_M.gguf --local-dir .
llama-server -m visk-danglish-formatter-Q4_K_M.gguf -c 4096 --port 8091
```

The prompts and JSON schemas it was trained on are in
[`app-macos/crates/codictate-formatter/src/prompts.rs`](https://github.com/TheAndersMadsen/visk/blob/main/app-macos/crates/codictate-formatter/src/prompts.rs).
Use the same prompts for the best results.

## Training

LoRA (r=32, α=64, bf16) on 5,860 synthetic examples:
- 5,200 pairs built from templates covering the five modes in pure Danish, pure English and mixed
  sentences.
- 660 pairs that teach it to repair typical Whisper mistakes.

352 examples were held out for evaluation. The dataset builder is
[`training/scripts/build_formatter_dataset.py`](https://github.com/TheAndersMadsen/visk/blob/main/training/scripts/build_formatter_dataset.py).

## Limitations

- It is a 4B model at 4-bit, so very long dictations can lose a detail. Visk runs a deterministic
  clean-up pass first and keeps the raw transcript next to the formatted text.
- It was trained on synthetic examples. Unusual writing styles get normalised towards those patterns.
