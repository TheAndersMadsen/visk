#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

APP_NAME="Visk"
BUNDLE_DIR="$WORKSPACE_ROOT/dist/${APP_NAME}.app"
CONTENTS_DIR="$BUNDLE_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
FRAMEWORKS_DIR="$CONTENTS_DIR/Frameworks"
RESOURCES_DIR="$CONTENTS_DIR/Resources"

echo "==> Building release binary (visk)..."
(cd "$WORKSPACE_ROOT" && cargo build --release -p codictate-app)

BIN_SRC="$WORKSPACE_ROOT/target/release/visk"
LLAMA_SRC="$WORKSPACE_ROOT/native-libs/bin/llama-server"
NATIVE_LIB_DIR="$WORKSPACE_ROOT/native-libs/lib"
VAD_SRC="$WORKSPACE_ROOT/assets/ggml-silero-v6.2.0.bin"
ICON_SRC="$WORKSPACE_ROOT/assets/AppIcon.icns"

if [[ ! -f "$BIN_SRC" ]]; then
  echo "ERROR: Missing built binary at $BIN_SRC" >&2
  exit 1
fi
if [[ ! -f "$LLAMA_SRC" ]]; then
  echo "ERROR: Missing llama-server at $LLAMA_SRC" >&2
  exit 1
fi
if [[ ! -f "$VAD_SRC" ]]; then
  echo "ERROR: Missing Silero VAD asset at $VAD_SRC" >&2
  exit 1
fi
if [[ ! -f "$ICON_SRC" ]]; then
  echo "ERROR: Missing bespoke AppIcon.icns at $ICON_SRC" >&2
  exit 1
fi

echo "==> Assembling $BUNDLE_DIR..."
rm -rf "$BUNDLE_DIR" "$WORKSPACE_ROOT/dist/Codictate.app"
mkdir -p "$MACOS_DIR" "$FRAMEWORKS_DIR" "$RESOURCES_DIR"

# 1. Copy & strip release binary; remove dev workspace LC_RPATH so ONLY @executable_path/../Frameworks remains.
cp "$BIN_SRC" "$MACOS_DIR/Visk"
chmod 755 "$MACOS_DIR/Visk"
strip -x "$MACOS_DIR/Visk"

for rp in $(otool -l "$MACOS_DIR/Visk" | awk '/cmd LC_RPATH/{getline; getline; print $2}'); do
  if [[ "$rp" != "@executable_path/../Frameworks" ]]; then
    install_name_tool -delete_rpath "$rp" "$MACOS_DIR/Visk"
  fi
done
if ! otool -l "$MACOS_DIR/Visk" | grep -q '@executable_path/../Frameworks'; then
  install_name_tool -add_rpath '@executable_path/../Frameworks' "$MACOS_DIR/Visk"
fi

# 2. Bundle static Metal 4 llama-server sibling binary.
cp "$LLAMA_SRC" "$MACOS_DIR/llama-server"
chmod 755 "$MACOS_DIR/llama-server"

# 3. Bundle Metal 4 Whisper + GGML dylibs (preserving symlinks).
cp -a "$NATIVE_LIB_DIR"/libwhisper*.dylib "$FRAMEWORKS_DIR/"
cp -a "$NATIVE_LIB_DIR"/libggml*.dylib "$FRAMEWORKS_DIR/"

# 4. Bundle Silero VAD model and bespoke AppIcon.icns.
cp "$VAD_SRC" "$RESOURCES_DIR/ggml-silero-v6.2.0.bin"
cp "$ICON_SRC" "$RESOURCES_DIR/AppIcon.icns"

# 5. Write Info.plist.
cat > "$CONTENTS_DIR/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>Visk</string>
    <key>CFBundleExecutable</key>
    <string>Visk</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.anders.visk</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Visk</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>2.0.0</string>
    <key>CFBundleVersion</key>
    <string>200</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Visk needs microphone access to transcribe your speech locally on Apple Silicon.</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>Visk uses macOS accessibility and keyboard events to insert your dictated text into the active app.</string>
</dict>
</plist>
PLIST

# 6. Stable Apple Development inside-out code signing (binds macOS TCC to bundle ID + Team ID across rebuilds).
SIGN_ID="${VISK_SIGN_IDENTITY:-$(security find-identity -v -p codesigning | awk '/Apple Development:/ {print $2; exit}')}"
if [[ -z "$SIGN_ID" ]]; then
  echo "WARN: No Apple Development certificate found in keychain; falling back to ad-hoc signing (-)" >&2
  SIGN_ID="-"
fi

echo "==> Inside-out signing $BUNDLE_DIR with identity: $SIGN_ID..."
while IFS= read -r dylib; do
  codesign --force --sign "$SIGN_ID" --timestamp=none "$dylib"
done < <(find "$FRAMEWORKS_DIR" -type f -name '*.dylib' | sort)
codesign --force --sign "$SIGN_ID" --timestamp=none "$MACOS_DIR/llama-server"
codesign --force --sign "$SIGN_ID" --timestamp=none "$MACOS_DIR/Visk"
codesign --force --sign "$SIGN_ID" --timestamp=none "$BUNDLE_DIR"

echo "==> Verifying code signature..."
codesign --verify --deep --strict "$BUNDLE_DIR"
codesign -dvv "$BUNDLE_DIR" 2>&1 | grep -E '^(Identifier|Authority|TeamIdentifier|Signature)' || true

# 7. Strict verification: zero /tmp/, zero /opt/homebrew/, zero workspace dev paths in linkage or LC_RPATH!
echo "==> Verifying Mach-O linkage and LC_RPATH..."
for target in "$MACOS_DIR/Visk" "$MACOS_DIR/llama-server" "$FRAMEWORKS_DIR/"*.1.*.dylib; do
  echo "  Checking $(basename "$target")..."
  if otool -L "$target" | tail -n +2 | grep -E '/tmp/|/opt/homebrew/|/Users/'; then
    echo "ERROR: Forbidden absolute dylib dependency found in $target" >&2
    exit 1
  fi
  if otool -l "$target" | awk '/cmd LC_RPATH/{getline; getline; print $2}' | grep -E '/tmp/|/opt/homebrew/|/Users/'; then
    echo "ERROR: Forbidden absolute LC_RPATH found in $target" >&2
    exit 1
  fi
done

echo "==> Verifying bundled executable runs cleanly (--version)..."
"$MACOS_DIR/Visk" --version
"$MACOS_DIR/llama-server" --version

echo "==> Bundle complete:"
du -sh "$BUNDLE_DIR"
ls -lh "$MACOS_DIR" "$FRAMEWORKS_DIR" "$RESOURCES_DIR"
