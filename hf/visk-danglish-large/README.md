---
language:
- da
- en
license: apache-2.0
base_model: openai/whisper-large-v3
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- whisper
- whisper.cpp
- danish
- danglish
- code-switching
---

# Visk Danglish Large

Whisper large-v3 fine-tuned for Danish and *Danglish*: Danish speech with English terms, product names and
whole phrases mixed in. This is the larger sibling of
[Visk Danglish Turbo](https://huggingface.co/AndersdoesTech/visk-danglish-turbo). Turbo is about three times
faster and scores better on our benchmark, so start with Turbo. Large scored better on our older set of
conversational podcast clips.

| | |
|---|---|
| Base | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3), 1.55B parameters |
| Languages | Danish, English, and both in the same sentence |
| Files | `model.safetensors` (transformers, fp16) · `ggml-visk-danglish-large-q8_0.bin` (1.66 GB) · `ggml-visk-danglish-large-q5_0.bin` (1.08 GB) |
| Licence | Apache-2.0 |

## Results

**Real Danish podcasts.** 461 clips from four tech and business podcasts that were held out of training.
Disputed terms were adjudicated blind. All models were run with beam 5 and the language set to Danish.

| Model | Terms and names right | WER |
|---|---:|---:|
| Visk Danglish Turbo | **70.1%** | **2.51%** |
| **Visk Danglish Large** | 65.4% | 2.80% |
| Whisper large-v3 | 54.7% | 5.08% |
| Hviske v6 | 51.0% | 4.83% |
| Edda v0.2 large | 36.5% | 7.02% |

**More sets.** WER in %, lower is better.

| Set | Visk Large | Visk Turbo | Whisper large-v3 |
|---|---:|---:|---:|
| Hard Danglish (140 clips) | 6.56 | **5.57** | 22.40 |
| Danglish podcast clips (120, older references) | **9.63** | 11.24 | 10.75 |

## Use it

**transformers**

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="AndersdoesTech/visk-danglish-large",
               torch_dtype="auto", device_map="auto")
print(asr("meeting.wav", generate_kwargs={"language": "da", "task": "transcribe"})["text"])
```

**whisper.cpp**

```bash
hf download AndersdoesTech/visk-danglish-large ggml-visk-danglish-large-q8_0.bin --local-dir .
whisper-cli -m ggml-visk-danglish-large-q8_0.bin -l da -f meeting.wav
```

Keep the language set to `da` for mixed speech; English words still come out in English.

## Training

60 hours of training data, fine-tuned with LoRA and merged into the base, then averaged with the base
model (WiSE-FT, 0.85).
- Danish: CoRal conversation and read-aloud, VoxPopuli and Nota.
- English: Common Voice, VoxPopuli and Earnings-22.
- Danish podcasts, labelled by an ensemble of Whisper large-v3, Hviske and Edda.
- Stitched and synthetic Danglish (Chatterbox, Edge TTS).

A whisper-mode LoRA (trained on whispered speech) is merged on top. The benchmark podcasts and the Common
Voice and FLEURS test splits were kept out of training.

## Limitations

- Built for dictation: one speaker, close to the microphone.
- Tested mostly on podcast and read speech. Accents, far-field audio and noise are less covered.
- Slower than Turbo. On Apple Silicon with whisper.cpp it is still faster than real time.

## Licence and credits

Apache-2.0, like the base model. Training data from CoRal (Alexandra Institute), Nota, VoxPopuli, Common
Voice and Earnings-22. Code and evaluation: [github.com/TheAndersMadsen/visk](https://github.com/TheAndersMadsen/visk).
