# Visk server

The iPhone keyboard doesn't run the speech model on the phone. It streams audio to this server, which
runs Visk Danglish Turbo with whisper.cpp and sends the text back while you talk. A small Linux box at
home is enough. It runs on a CPU. With a GPU it can use the most accurate settings below (full encoder
window, beam search) and still return the final text about 1.5 s after you stop talking.

## Build

```bash
cd server
git clone --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp
cmake -S whisper.cpp -B whisper.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_TESTS=OFF
cmake --build whisper.cpp/build -j
cargo build --release
```

Set `VISK_WHISPER_ROOT` if your whisper.cpp checkout lives somewhere else.

For a GPU on Linux, add `-DGGML_VULKAN=ON` to the first `cmake` line. That needs the Vulkan headers,
the SPIRV headers and `glslc`. The server links the Vulkan backend when it finds it and falls back to the
CPU if the GPU can't load the model. On a CPU-only box, `VISK_FINAL_AUDIO_CTX=dynamic` and
`VISK_BEAM_SIZE=1` keep it fast at some cost in accuracy.

## Run

```bash
mkdir -p models
hf download AndersdoesTech/visk-danglish-turbo ggml-visk-danglish-turbo-q8_0.bin --local-dir models
ln -sf ggml-visk-danglish-turbo-q8_0.bin models/active-asr.bin
cp ../app-macos/assets/ggml-silero-v6.2.0.bin models/
./target/release/visk-server
```

The first start writes a token to `server_token`. The iPhone app needs it.

| Variable | Default | |
|---|---|---|
| `VISK_BIND` | `127.0.0.1:8780` | Listen address |
| `VISK_MODEL_PATH` | `models/active-asr.bin` | GGML Whisper model |
| `VISK_VAD_PATH` | `models/ggml-silero-v6.2.0.bin` | Silero VAD model |
| `VISK_TOKEN_PATH` | `server_token` | Bearer token, created on first start |
| `VISK_DICT_PATH` | `dictionary.json` | Your own words and snippets |
| `VISK_THREADS` | `8` | CPU threads for Whisper |
| `VISK_FLASH_ATTN` | `true` | Flash attention in whisper.cpp |
| `VISK_GPU` | `true` | Use the GPU backend whisper.cpp was built with |
| `VISK_BEAM_SIZE` | `5` | Beam width for the final text. `1` is greedy: faster, less accurate |
| `VISK_FINAL_AUDIO_CTX` | `full` | `dynamic` crops the encoder window on short clips. Faster on a CPU, less accurate |

To run it in the background, copy [`visk-server.service`](visk-server.service) to
`~/.config/systemd/user/`, edit the paths, and run `systemctl --user enable --now visk-server`.

## Reach it from your phone

The server only listens on localhost. [Tailscale](https://tailscale.com) gives it HTTPS on your tailnet:

```bash
tailscale serve --bg --https=8843 http://127.0.0.1:8780
```

In the Visk app on the iPhone, set the server to `https://<machine>.<tailnet>.ts.net:8843` and paste the
token.

## API

All endpoints except `/health` need `Authorization: Bearer <token>`.

| | |
|---|---|
| `GET /health` | Status and the loaded model |
| `GET /v1/stream` | WebSocket. Send 16 kHz mono PCM16, get partial and final text back |
| `POST /v1/audio/transcriptions` | OpenAI-compatible upload, used as a fallback |
| `POST /v1/admin/reload` | Reload `active-asr.bin` after you point it at a new model |
