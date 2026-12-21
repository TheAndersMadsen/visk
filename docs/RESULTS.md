# Results

All numbers are word error rate (WER, lower is better) unless the column says otherwise. Every system was
run with beam 5, the language set to Danish and the same text normaliser, unless a section says otherwise.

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
description, scores 2.10% WER and 73.9% term accuracy on the same clips. The Round 3 student lost to Turbo
v2 on the dev half ([Round 3](#round-3)), so the test half is still untouched.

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

## The iPhone path

The iPhone keyboard records on the phone and streams the audio to [`server/`](../server/), which runs the
whisper.cpp q8_0 build of Visk Danglish Turbo. These numbers come from that model with whisper.cpp, on
the dev half of Benchmark v2 and three short-utterance sets. The language is set to Danish, except English
for EdAcc (accented English) and automatic for whispered speech.

**Server settings.** Each row adds one change to the row above.

| Server | Benchmark v2 dev | Common Voice 17 da | CoRal conversation | EdAcc |
|---|---:|---:|---:|---:|
| Before: audio window cut to fit short clips, fixed word list as prompt, greedy | 3.54 | 4.84 | 10.27 | 16.53 |
| No word list | 3.69 | 4.89 | 10.30 | 15.25 |
| Full 30-second audio window | 3.28 | 4.13 | 6.60 | 13.67 |
| Beam 5 (now) | **2.75** | **4.02** | **6.34** | **13.46** |
| *Clips* | *460* | *200* | *200* | *150* |

- **The audio window** matters most. Whisper is trained on 30-second windows, and cutting the window down
  to fit a short clip raised the error rate on conversational Danish by more than half.
- **The word list** was a fixed set of tech terms sent as the prompt on every request. It did nothing
  measurable for Danish and made accented English (EdAcc) worse. The server now prompts only with the
  last words already in the text field.
- **The GPU** (Vulkan on an M1 Max) makes the full window and beam 5 affordable: the final text arrives
  1.4 to 1.9 seconds after you stop talking, against about 1.05 seconds before.
- The server also no longer fixes the language after the first second of audio, which had pushed some
  English sentences into Danish. That change is not in the table.

**Audio on the phone.** The test clips were resampled to 48 kHz, run through each version of the app's
audio processing, then decoded greedily with the full window.

| Phone audio | Common Voice 17 da | CoRal conversation |
|---|---:|---:|
| Before: 90 Hz high-pass, 7.2 kHz low-pass, linear resampling, limiter, automatic gain | 4.79 | 7.51 |
| Now: DC blocker and windowed-sinc resampling, no gain | **4.08** | **6.53** |
| Clean 16 kHz audio, no phone processing | 4.08 | 6.47 |

Whisper is close to indifferent to level, so normal dictation gets no gain at all: every automatic boost
for quiet speech made results worse. Whisper mode keeps its filter, limiter and gain, which it needs.

With the old phone audio and the old server against the new phone audio and the new server, CoRal
conversation went from 11.31% to 6.43% and Common Voice from 5.38% to 4.08%.

CoRal conversation is 200 clips from three conversations in CoRal's training split. No Visk model was
trained on these clips (checked by clip id and text), but other recordings from that split are in the
training data.

## Round 3

Round 3 trained Turbo for 9,051 steps (about 17 hours) on about 700 hours of audio: 41% human-transcribed
Danish, 49% podcasts labelled by the ensemble teacher and 9% English. **It is not published.** It is better
on conversational Danish but worse on Danglish terms and read Danish, and it does not have whisper mode.

Decoded like the iPhone server (whisper.cpp q8_0, beam 5, full window):

| | Turbo v2 (published) | Round 3 | Round 3 blend 0.85 | Round 3 blend 0.7 |
|---|---:|---:|---:|---:|
| Benchmark v2 dev | **2.75** | 2.88 | 2.93 | 2.77 |
| Common Voice 17 da | **4.02** | 4.40 | 4.30 | 4.30 |
| CoRal conversation | 6.34 | **5.91** | 6.11 | 6.27 |
| EdAcc | 13.46 | **13.42** | **13.42** | 13.76 |
| Whispered speech | **36.7** | 50.8 | 48.3 | 49.8 |

- The blends average Round 3's weights with the model it started from (WiSE-FT, 0.85 and 0.7).
- **Whispered speech** is 300 clips of normal speech (109 Danish, 116 English, 75 Danglish) turned into
  whispers with a vocoder. Round 3 has no whisper mode yet. Adding Turbo v2's whisper-mode adapter brings
  it to 37.7%, but then normal speech gets worse (3.10% on the benchmark).
- Decoded with transformers on the training machine, both without whisper mode, the picture is the same.
  Round 3 is better on CoRal conversation (6.11 vs 6.86) and FLEURS da (5.68 vs 6.16), level on the older
  podcast set (11.20 vs 11.06), and worse on Hard Danglish (6.35 vs 5.43) and Common Voice (4.30 vs 4.02).

## Reproduce

- `training/scripts/r3_bench_pool.py` builds the pooled references and the adjudication queue.
- `training/scripts/score_hyps.py` scores any decode against them.
- `training/eval/visk_pipeline_eval.py` runs the same sets through the Mac app's own engine.
- The iPhone-path and Round 3 numbers above were decoded with `whisper-cli` (`-bs 5`, no `-ac`, no prompt
  unless the row says so) and scored with the same two scripts.
