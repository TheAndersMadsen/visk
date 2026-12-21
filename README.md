<p align="center">
  <img src="docs/assets/banner.svg" alt="Visk: dictation that speaks Danglish" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/AndersdoesTech/visk-danglish-turbo"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-visk--danglish--turbo-f5a524?labelColor=1c1c1f" alt="Model on Hugging Face"></a>
  <img src="https://img.shields.io/badge/macOS-15%2B-3a3a3f?logo=apple&logoColor=white&labelColor=1c1c1f" alt="macOS 15+">
  <img src="https://img.shields.io/badge/iOS-18%2B-3a3a3f?logo=apple&logoColor=white&labelColor=1c1c1f" alt="iOS 18+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3a3a3f?labelColor=1c1c1f" alt="MIT licence"></a>
</p>

Most of us don't speak pure Danish at work. We say *"vi skal lige merge den pull request før standup"* and
move on. Speech recognition hears that as broken Danish and writes something you have to fix by hand.

Visk is a free dictation app for Mac and iPhone that writes it the way you said it. Hold <kbd>fn</kbd>,
talk, let go. The text lands in whatever app you're in. On the Mac the speech recognition runs on your
own machine, and the iPhone keyboard uses a server you run yourself.

<p align="center">
  <img src="docs/assets/mac-hud.png" alt="Visk listening: …feature branch til GitHub i T3 Code før standup…" width="620">
</p>

## How it compares

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.svg">
  <img src="docs/assets/results-light.svg" alt="On 461 held-out podcast clips, Visk Danglish Turbo gets 70.1% of English terms and names right with 2.51% WER. Whisper large-v3 gets 54.7% and 5.08%, Hviske v6 51.0% and 4.83%, Edda v0.2 large 36.5% and 7.02%." width="100%">
</picture>

Four Danish tech and business podcasts were kept out of training entirely and used as the test. Eight
systems voted on each word, and every spot where they disagreed on a term was adjudicated blind. Other
test sets and the method are in [docs/RESULTS.md](docs/RESULTS.md).

## Models

| Model | Size | Use it for | |
|---|---|---|---|
| **Visk Danglish Turbo** | 809M · 874 MB (q8_0) | Default. Fast on any Apple Silicon Mac. | [🤗 Download](https://huggingface.co/AndersdoesTech/visk-danglish-turbo) |
| **Visk Danglish Large** | 1.55B · 1.66 GB (q8_0) | Slower. A little better on some long podcast audio. | [🤗 Download](https://huggingface.co/AndersdoesTech/visk-danglish-large) |
| **Visk Danglish Formatter** | 4B · 2.5 GB (Q4_K_M) | Punctuation and per-app style; never translates | [🤗 Download](https://huggingface.co/AndersdoesTech/visk-danglish-formatter) |

All three run locally: the speech models through whisper.cpp on Metal, the formatter through llama.cpp.
They also work in plain `transformers` and `whisper-cli`; each model card has the commands.

## The apps

<table>
  <tr>
    <td width="64%"><img src="docs/assets/mac-app.png" alt="Visk for Mac: recent dictations with the raw transcript under each"></td>
    <td width="36%"><img src="docs/assets/iphone-keyboard.png" alt="Visk keyboard on iPhone while dictating"></td>
  </tr>
  <tr>
    <td><b>Mac.</b> Hold <kbd>fn</kbd> anywhere, or double-tap for hands-free. Visk sees which app you're in
    and formats for it: backticks in an editor, a greeting and sign-off in Mail. The raw transcript is
    always one click away.</td>
    <td><b>iPhone.</b> A keyboard that types like the built-in one, with Danish and English suggestions
    and a mic key. Audio streams to a small <a href="server/">server</a> you run at home, so the phone gets
    the same model.</td>
  </tr>
</table>

## Build

**Mac app.** You need Rust, CMake and the Xcode command-line tools.

```bash
cd app-macos
scripts/build_native_libs.sh   # whisper.cpp and llama-server, about a minute
scripts/package_app.sh         # builds and signs dist/Visk.app
```

Visk looks for models in `~/Library/Application Support/visk/models`:

```bash
mkdir -p ~/Library/Application\ Support/visk/models && cd "$_"
hf download AndersdoesTech/visk-danglish-turbo ggml-visk-danglish-turbo-q8_0.bin --local-dir .
hf download AndersdoesTech/visk-danglish-formatter visk-danglish-formatter-Q4_K_M.gguf --local-dir .
```

On first launch it asks for Microphone, Accessibility and Input Monitoring: to hear you, to type into
other apps, and to see the <kbd>fn</kbd> key.

**iPhone app.** Start the [server](server/) first. Then run `xcodegen generate` in `app-ios/`, open
`ViskIOS.xcodeproj`, set your Apple team, and point the app at your server.

## Repository

| | |
|---|---|
| [`app-macos/`](app-macos/) | Mac app in Rust: audio, whisper.cpp engine, formatter, AppKit UI |
| [`app-ios/`](app-ios/) | iPhone app and keyboard extension in Swift |
| [`server/`](server/) | Streaming server for the iPhone keyboard |
| [`training/`](training/) | Data, teacher labelling, training, export and evaluation |
| [`hf/`](hf/) | Model cards as published on Hugging Face |
| [`docs/`](docs/) | Benchmark details |

## Training

The models are trained on an NVIDIA DGX Spark. [`training/`](training/) has the whole pipeline:
- data collection,
- teacher labelling of podcasts with a log-linear ensemble,
- LoRA training with WiSE-FT soups,
- GGML export,
- the benchmark with blind adjudication.

Round 3 trained on about 700 hours, including 260 hours of human-transcribed Danish and about 320 hours of
Danish podcasts labelled by our best ensemble. It was better on conversational Danish but worse on Danglish
terms and read Danish, so Turbo v2 stays the published model. The numbers are in
[`docs/RESULTS.md`](docs/RESULTS.md#round-3), next to what the server and phone changes did for the iPhone
keyboard.

## Credits

- [Whisper](https://github.com/openai/whisper) (OpenAI), [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
  and [llama.cpp](https://github.com/ggml-org/llama.cpp).
- [Qwen3](https://huggingface.co/Qwen/Qwen3-4B).
- Danish speech data from [CoRal](https://huggingface.co/CoRal-project) (Alexandra Institute and
  partners), FT Speech, Nota and VoxPopuli; English from Common Voice and Earnings-22.
- Hviske and Edda, used as teachers and as baselines.
- [Dotspeak](https://github.com/ysrdevs/dotspeak), which inspired the interaction design.
- [KeyboardKit](https://github.com/KeyboardKit/KeyboardKit) (MIT): the iPhone keyboard's timings, callouts
  and accent sets follow its defaults. The emoji data comes from [EmojiKit](https://github.com/danielsaidi/EmojiKit) (MIT).
  Licence text in [`app-ios/THIRD_PARTY_NOTICES.md`](app-ios/THIRD_PARTY_NOTICES.md).

## Licence

The code is MIT. Visk Danglish Turbo is MIT; Visk Danglish Large and the Formatter are Apache-2.0, like
their base models.
