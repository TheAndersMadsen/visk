# Results

All numbers are word error rate (WER, lower is better) unless the column says otherwise. Every system was
run with beam 5, the language set to Danish and the same text normaliser.

## Benchmark v2: real Danish podcasts

**The clips.** 1,200 clips from four Danish tech and business podcasts that were held out of all training:
`ai_bros`, `noget_for_noget`, `produktland` and `prompt_dr`. They are split by episode into a dev half
(461 clips, used for every decision) and a test half (739 clips, 3.1 hours, scored once per round).

**How the references were made.** Eight systems, two from each model family, transcribed every clip. Their
outputs were aligned into a pooled confusion network, which gives the reference wherever they agree. Each
spot where they disagree on a term (English words, product names, people's names) was adjudicated blind:
the adjudicator saw the competing spellings in shuffled order with no system names. Adjudication was done by
text-only LLM adjudicators. A second, independent pass changed the scores by at most 0.08 WER points and
0.5 term-accuracy points.

**Term accuracy** is the share of adjudicated term spots a system got right.

| System | WER % | Term accuracy % |
|---|---:|---:|
| **Visk Danglish Turbo** | **2.51** | **70.1** |
| Visk Danglish Turbo, before whisper mode | 2.53 | 68.7 |
| **Visk Danglish Large** | 2.80 | 65.4 |
| Visk Danglish Large, before whisper mode | 2.82 | 65.9 |
| Hviske v6, our fine-tune (not published) | 4.11 | 54.7 |
| Hviske v6 | 4.83 | 51.0 |
| Whisper large-v3 | 5.08 | 54.7 |
| Whisper large-v3-turbo | 5.75 | 53.8 |
| Edda v0.2 | 6.79 | 33.9 |
| Edda v0.2 large | 7.02 | 36.5 |
| Hviske v5.3 | 8.44 | 43.8 |

The teacher that labels the Round 3 podcasts, a log-linear ensemble that also sees the episode's title and
description, scores 2.10% WER and 73.9% term accuracy on the same clips. The test half stays untouched until
the Round 3 student is done.

## Standard test sets

| System | FLEURS da | Common Voice 17 da | Hard Danglish | Podcast Danglish | FLEURS en |
|---|---:|---:|---:|---:|---:|
| **Visk Danglish Turbo** | **6.37** | 3.75 | **5.57** | 11.24 | **7.18** |
| **Visk Danglish Large** | – | – | 6.56 | **9.63** | – |
| Whisper large-v3-turbo | 11.63 | 13.16 | 19.32 | 12.81 | 15.64 |
| Whisper large-v3 | 9.88 | 10.39 | 22.40 | 10.75 | 70.45 |
| Hviske v6 | **6.37** | 3.92 | 31.58 | 15.09 | 29.34 |
| Hviske v5.3 | 9.40 | 6.25 | 24.99 | 20.20 | 34.98 |
| Edda v0.2 | 6.74 | 3.26 | 44.21 | 19.58 | 70.02 |
| Edda v0.2 large | 6.42 | **2.83** | 41.21 | 16.87 | 79.36 |
| *Clips* | *200* | *200* | *140* | *120* | *150* |

- **Hard Danglish** is our own set of sentences dense with English terms. Visk Danglish Turbo gets 85.4% of
  the English terms right, against 61.8% for Whisper large-v3-turbo and 53.3% for large-v3.
- **Podcast Danglish** is an older set of podcast clips whose references came from fewer teachers. Benchmark
  v2 above replaces it.
- **FLEURS en** keeps the language set to Danish, as a Danish dictation app does. Stock large-v3 and Edda
  then translate the English speech into Danish instead of transcribing it.
- With 120–200 clips per set, differences below about one WER point are within noise.
- CoRal is not in the table: our CoRal sample comes from its training split, which the models were trained
  on.

## Reproduce

- `training/scripts/r3_bench_pool.py` builds the pooled references and the adjudication queue.
- `training/scripts/score_hyps.py` scores any decode against them.
- `training/eval/visk_pipeline_eval.py` runs the same sets through the Mac app's own engine.
