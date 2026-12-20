---
language:
- da
- en
license: mit
base_model: openai/whisper-large-v3-turbo
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- whisper
- whisper.cpp
- danish
- danglish
- code-switching
---

# Visk Danglish Turbo

Whisper large-v3-turbo fine-tuned for Danish and *Danglish*: Danish speech with English terms, product
names and whole phrases mixed in. This is the default model in [Visk](https://github.com/TheAndersMadsen/visk),
a dictation app for macOS and iPhone.

| | |
|---|---|
| Base | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo), 809M parameters |
| Languages | Danish, English, and both in the same sentence |
| Files | `model.safetensors` (transformers, fp16) · `ggml-visk-danglish-turbo-q8_0.bin` (874 MB) · `ggml-visk-danglish-turbo-q5_0.bin` (574 MB) |
| Licence | MIT |

## Results

**Real Danish podcasts.** 461 clips from four tech and business podcasts that were held out of training.
The references are pooled from 8 systems, and every spot where the systems disagree on a term was
adjudicated blind. All models were run with beam 5 and the language set to Danish.

| Model | Terms and names right | WER |
|---|---:|---:|
| **Visk Danglish Turbo** | **70.1%** | **2.51%** |
| Visk Danglish Large | 65.4% | 2.80% |
| Whisper large-v3 | 54.7% | 5.08% |
| Whisper large-v3-turbo | 53.8% | 5.75% |
| Hviske v6 | 51.0% | 4.83% |
| Hviske v5.3 | 43.8% | 8.44% |
| Edda v0.2 large | 36.5% | 7.02% |
| Edda v0.2 | 33.9% | 6.79% |

**Standard test sets.** WER in %, lower is better; beam 5, language set to Danish.

| Set | Visk Turbo | Whisper large-v3-turbo | Whisper large-v3 | Hviske v6 | Edda v0.2 large |
|---|---:|---:|---:|---:|---:|
| FLEURS Danish (200 clips) | **6.37** | 11.63 | 9.88 | **6.37** | 6.42 |
| Common Voice 17 Danish (200) | 3.75 | 13.16 | 10.39 | 3.92 | **2.83** |
| Hard Danglish (140) | **5.57** | 19.32 | 22.40 | 31.58 | 41.21 |
| FLEURS English (150) | **7.18** | 15.64 | 70.45 | 29.34 | 79.36 |

- Hard Danglish is our own set of dense code-switching sentences.
- On FLEURS English the language is still set to Danish, which is what a Danish dictation app does.
  Stock large-v3 and Edda then translate the English speech into Danish.

## Use it

**transformers**

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="AndersdoesTech/visk-danglish-turbo",
               torch_dtype="auto", device_map="auto")
print(asr("meeting.wav", generate_kwargs={"language": "da", "task": "transcribe"})["text"])
```

**whisper.cpp**

```bash
hf download AndersdoesTech/visk-danglish-turbo ggml-visk-danglish-turbo-q8_0.bin --local-dir .
whisper-cli -m ggml-visk-danglish-turbo-q8_0.bin -l da -f meeting.wav
```

**Tips**
- Keep the language set to `da` for mixed speech; English words still come out in English.
- An initial prompt with names and jargon helps (`--prompt "Kubernetes, Mette Frederiksen, Claude Code"`).
  Visk sends terms from the app you are typing in this way.
- Visk decodes this model greedily (beam 1). Beam 5 is slightly more accurate.

## Training

1. **Round 1.** 60 hours of training data, fine-tuned with LoRA and merged into the base, then averaged
   with the base model (WiSE-FT, 0.85) to keep its general ability.
   - Danish: CoRal conversation and read-aloud, VoxPopuli and Nota.
   - English: Common Voice, VoxPopuli and Earnings-22.
   - Danish podcasts, labelled by an ensemble of Whisper large-v3, Hviske and Edda.
   - Stitched and synthetic Danglish (Chatterbox, Edge TTS).
2. **Round 2.** 17 hours of the hardest Danglish podcast clips: the ones where the teachers disagreed
   most.
3. **Whisper mode.** A small LoRA trained on whispered speech, merged at 0.75, so it also works when you
   whisper.

The benchmark podcasts and the Common Voice and FLEURS test splits were kept out of training. The
manifests were audited for clip, speaker and text overlap with every evaluation set.

## Versions

This is Round 2. Round 3 (about 700 hours) is in training and replaces it here only if it scores better on
the untouched test half of the benchmark. Earlier versions stay available as tagged revisions.

## Limitations

- Built for dictation: one speaker, close to the microphone. Long recordings are chunked by the runtime.
- Tested mostly on podcast and read speech. Strong accents, far-field audio and noisy rooms are less
  covered.
- The podcast labels come from teacher models, so some of their mistakes carry over.

## Licence and credits

MIT, like the base model. Training data from CoRal (Alexandra Institute), Nota, VoxPopuli, Common Voice
and Earnings-22. Code and evaluation: [github.com/TheAndersMadsen/visk](https://github.com/TheAndersMadsen/visk).
