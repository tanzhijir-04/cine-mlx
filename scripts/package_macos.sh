#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-0.3.1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/Cine-Upscale.app"
DIST="$ROOT/dist"
MLX_LIB="/opt/homebrew/opt/mlx/lib"

echo "=== Building Release Binaries (v${VERSION}) ==="
cd "$ROOT"
cargo build --release

echo "=== Assembling Self-Contained Cine-Upscale.app ==="
rm -rf "$APP" "$DIST"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Frameworks" "$APP/Contents/Resources" "$DIST"

cp "$ROOT/target/release/cine-upscale-desktop" "$APP/Contents/MacOS/Cine-Upscale"
cp "$ROOT/apps/desktop/src-tauri/icons/icon.icns" "$APP/Contents/Resources/icon.icns"
cp "$ROOT/apps/desktop/src-tauri/icons/icon.png" "$APP/Contents/Resources/icon.png"
cp "$ROOT/native/shaders/cine_kernels.metal" "$APP/Contents/Resources/cine_kernels.metal"
if [ -d "$ROOT/native/models" ]; then
  mkdir -p "$APP/Contents/Resources/models"
  cp -R "$ROOT/native/models/"* "$APP/Contents/Resources/models/"
fi

# Bundle MLX C++ runtime + Metal shader library for zero-dependency execution on Apple Silicon
cp "$MLX_LIB/libmlx.dylib" "$APP/Contents/Frameworks/libmlx.dylib"
cp "$MLX_LIB/libjaccl.dylib" "$APP/Contents/Frameworks/libjaccl.dylib"
cp "$MLX_LIB/mlx.metallib" "$APP/Contents/Frameworks/mlx.metallib"
chmod -R u+w "$APP"

# Rewrite dynamic library install names to @executable_path/../Frameworks
install_name_tool -change \
  "/opt/homebrew/opt/mlx/lib/libmlx.dylib" \
  "@executable_path/../Frameworks/libmlx.dylib" \
  "$APP/Contents/MacOS/Cine-Upscale"

install_name_tool -id "@rpath/libmlx.dylib" "$APP/Contents/Frameworks/libmlx.dylib"
install_name_tool -add_rpath "@loader_path" "$APP/Contents/Frameworks/libmlx.dylib" 2>/dev/null || true
install_name_tool -id "@rpath/libjaccl.dylib" "$APP/Contents/Frameworks/libjaccl.dylib"

cat > "$APP/Contents/Info.plist" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Cine-Upscale</string>
  <key>CFBundleDisplayName</key><string>Cine-Upscale</string>
  <key>CFBundleIdentifier</key><string>com.cineupscale.desktop</string>
  <key>CFBundleVersion</key><string>${VERSION}</string>
  <key>CFBundleShortVersionString</key><string>${VERSION}</string>
  <key>CFBundleExecutable</key><string>Cine-Upscale</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleIconFile</key><string>icon.icns</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
</dict>
</plist>
EOF

echo "=== Ad-Hoc Code Signing ==="
codesign --force --deep --sign - "$APP"

echo "=== Creating macOS DMG Installer ==="
STAGING="$DIST/dmg_stage"
mkdir -p "$STAGING"
cp -R "$APP" "$STAGING/"
ln -s /Applications "$STAGING/Applications"
cat > "$STAGING/首次打开若提示已损坏请点我.command" << 'FIXEOF'
#!/usr/bin/env bash
set -e
APP_PATH="/Applications/Cine-Upscale.app"
echo "=========================================="
echo "  Cine-Upscale 首次运行隔离标记修复工具"
echo "=========================================="
if [ ! -d "$APP_PATH" ]; then
  echo ""
  echo "请先把 Cine-Upscale.app 拖进「应用程序 (Applications)」文件夹，然后再双击本脚本。"
  echo ""
  read -r -p "按回车键退出..." _
  exit 1
fi
echo "正在移除 macOS 下载隔离标记 (com.apple.quarantine)..."
xattr -cr "$APP_PATH"
echo "修复完成！正在打开 Cine-Upscale..."
open -a "$APP_PATH"
sleep 1
FIXEOF
chmod +x "$STAGING/首次打开若提示已损坏请点我.command"
DMG_PATH="$DIST/Cine-Upscale-v${VERSION}-macos-arm64.dmg"
hdiutil create -volname "Cine-Upscale ${VERSION}" -srcfolder "$STAGING" -ov -format UDZO "$DMG_PATH"
rm -rf "$STAGING"

echo "=== Packaging CLI Archive ==="
CLI_STAGE="$DIST/cine-upscale-cli-v${VERSION}-macos-arm64"
mkdir -p "$CLI_STAGE"
cp "$ROOT/target/release/cine-upscale" "$CLI_STAGE/"
cp "$ROOT/native/shaders/cine_kernels.metal" "$CLI_STAGE/"
cp "$ROOT/README.md" "$CLI_STAGE/"
tar -czf "$DIST/cine-upscale-cli-v${VERSION}-macos-arm64.tar.gz" -C "$DIST" "cine-upscale-cli-v${VERSION}-macos-arm64"
rm -rf "$CLI_STAGE"

echo "=== Done ==="
ls -lh "$DIST"
