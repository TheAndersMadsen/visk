#!/usr/bin/env bash
# Builds the native pieces Visk links against and puts them in app-macos/native-libs:
#   include/  whisper.cpp + ggml headers
#   lib/      libwhisper and libggml* dylibs (Metal)
#   bin/      llama-server, used by the formatter
#
# Usage: app-macos/scripts/build_native_libs.sh
# Override the pinned versions with WHISPER_REF=... LLAMA_REF=...
set -euo pipefail

WHISPER_REF="${WHISPER_REF:-v1.9.6}"
LLAMA_REF="${LLAMA_REF:-v1.2.0}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/native-libs"
SRC="$OUT/.src"
JOBS="$(sysctl -n hw.ncpu)"

mkdir -p "$OUT/include" "$OUT/lib" "$OUT/bin" "$SRC"

fetch() { # <github repo> <ref> <dir>
  if [ ! -d "$3/.git" ]; then
    git clone --quiet --depth 1 --branch "$2" "https://github.com/$1.git" "$3"
  fi
}

echo "==> whisper.cpp $WHISPER_REF"
fetch ggml-org/whisper.cpp "$WHISPER_REF" "$SRC/whisper.cpp"
cmake -S "$SRC/whisper.cpp" -B "$SRC/whisper.cpp/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_SERVER=OFF >/dev/null
cmake --build "$SRC/whisper.cpp/build" --config Release -j "$JOBS" >/dev/null
cp "$SRC/whisper.cpp/include/"*.h "$SRC/whisper.cpp/ggml/include/"*.h "$OUT/include/"
find "$SRC/whisper.cpp/build" -name 'lib*.dylib' -exec cp -P {} "$OUT/lib/" \;

echo "==> llama.cpp $LLAMA_REF (llama-server)"
fetch ggml-org/llama.cpp "$LLAMA_REF" "$SRC/llama.cpp"
cmake -S "$SRC/llama.cpp" -B "$SRC/llama.cpp/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >/dev/null
cmake --build "$SRC/llama.cpp/build" --config Release -j "$JOBS" --target llama-server >/dev/null
cp "$SRC/llama.cpp/build/bin/llama-server" "$OUT/bin/"

echo "==> done"
ls "$OUT/lib" | grep -E '^lib(whisper|ggml)[^.]*\.dylib$'
"$OUT/bin/llama-server" --version 2>&1 | head -1
