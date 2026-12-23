#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
app="${1:-$here/build/拾音.app}"
if [[ "$app" != *.app ]]; then
  echo "用法：$0 [拾音.app 的路径]" >&2
  exit 2
fi
mkdir -p "$here/build/ModuleCache" "$app/Contents/MacOS" "$app/Contents/Resources"
plutil -lint "$here/Info.plist"
xcrun --sdk macosx swiftc -parse-as-library -O -swift-version 5 \
  -target arm64-apple-macosx14.0 -module-cache-path "$here/build/ModuleCache" \
  -framework AppKit -framework Foundation \
  "$here/Launcher.swift" -o "$here/build/Shiyin"
install -m 755 "$here/build/Shiyin" "$app/Contents/MacOS/Shiyin"
install -m 644 "$here/Info.plist" "$app/Contents/Info.plist"
printf '%s\n' "$app"
