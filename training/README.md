# Training

Everything that produced the Visk models. It runs on one NVIDIA DGX Spark (GB10, 128 GB unified memory)
from a project folder at `~/danglish-asr`; `source env.sh` sets `DANGLISH_ROOT` and the paths. The main
Python dependencies are `torch`, `transformers`, `peft`, `huggingface_hub`, `soundfile`, `librosa`,
`pyarrow` and `jiwer`.

These are the scripts as they ran, not a polished library: expect hyperparameters in the code and comments
written mid-experiment.

## Pipeline

| Step | Scripts |
|---|---|
| Danish and English data | `build_danish_datasets.py`, `build_english_datasets.py`, `r3_build_danish*.py`, `r3_fetch_shards.py`, `restore_punctuation.py` |
| Podcasts | `download_and_vad_podcasts.py`, `r3_download.py`: download, resample to 16 kHz, slice with Silero VAD |
| Teacher labels | `run_teachers.py`, `ensemble_asr.py` (shared-beam log-linear ensemble), `fuse_and_filter_danglish.py`, `mine_hard_negatives.py` |
| Label clean-up | `r3_style_transfer.py`, `r3_mine_terms.py`, `r3_text.py` |
| Synthetic Danglish | `generate_synth_texts.py`, `build_synth_plan.py`, `run_chatterbox.py`, `finalize_synth_manifests.py` |
| Assembly | `assemble_dataset.py`, `assemble_r2_dataset.py`, `r3_assemble.py` |
| Training | `train_whisper_danglish.py` (rounds 1 and 2), `train_whisper_r3.py` (round 3), `train_whisper_mode_lora.py` |
| Soups and export | `wise_ft_merge.py` (WiSE-FT and GGML), `publish_hf.py` |
| Evaluation | `eval_hf_gpu.py`, `score_hyps.py`, `r3_bench_pool.py`, `research/lb_*`, `eval/` |
| Formatter | `build_formatter_dataset.py`, `add_whisper_formatter_pairs.py`, `train_qwen3_formatter.py` |

[`research/`](research/) holds the shell chains that ran Round 3 unattended: data, labels, training, soups
and benchmark decodes. Each step writes a marker file (`DATA_DONE`, `TRAIN_DONE`, …) that the next one
waits for.

## Rounds

| Round | Data | Result |
|---|---|---|
| 1 | 60 h: Danish and English read and conversational speech, podcasts labelled by Whisper large-v3, Hviske and Edda, synthetic Danglish | Visk Danglish Turbo and Large v1 |
| 2 | 17 h of the podcast clips where the teachers disagreed most | Visk Danglish Turbo v2. Whisper mode was then added to Turbo and Large |
| 3 | About 700 h: 41% human-transcribed Danish, 49% podcasts labelled by our own ensemble, 9% English | Not shipped: better on conversational Danish, worse on Danglish terms and read Danish ([numbers](../docs/RESULTS.md#round-3)) |

## The benchmark

1. Four podcast shows are held out of every training set, by show and by episode.
2. Eight systems transcribe each clip. A pooled confusion network gives the reference wherever they agree.
3. Where they disagree on a name or term, an adjudicator picks the spelling blind, without seeing which
   system wrote what.
4. The clips are split by episode into a dev half, used for decisions, and a test half, scored once for a
   model that wins on the dev half.

Scores and details: [`docs/RESULTS.md`](../docs/RESULTS.md).

## Held-out data

Never train on the four benchmark shows, the FLEURS and Common Voice test splits, or the public leaderboard
test sets. The assemblers drop any clip that matches them and log how many they dropped.
