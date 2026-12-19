#!/bin/bash
# Installs the suhaanify runtime (code + fine-tuned model) outside this project folder:
#   ~/.local/share/suhaanify/{venv,model,adapter,style_scorer.joblib,names.txt,<two small meaning-check models>}
#   ~/.local/bin/suhaanify            CLI (for you and your agents)
#   ~/Applications/Suhaanify.app      desktop app
# The training data never leaves this project folder; only the model and code are installed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${SUHAANIFY_HOME:-$HOME/.local/share/suhaanify}"
BIN="$HOME/.local/bin"
APP="$HOME/Applications/Suhaanify.app"

[ -f "$HERE/artifacts/model/config.json" ] || { echo "artifacts/model is missing: run scripts/export.py first"; exit 1; }
[ -f "$HERE/artifacts/adapter/adapters.safetensors" ] || { echo "artifacts/adapter is missing: run scripts/export.py first"; exit 1; }
command -v uv >/dev/null || { echo "uv is required (brew install uv)"; exit 1; }

mkdir -p "$DEST" "$BIN" "$HOME/Applications"
[ -x "$DEST/venv/bin/python" ] || uv venv --quiet --python 3.12 "$DEST/venv"
uv pip install --quiet --python "$DEST/venv/bin/python" --reinstall-package suhaanify "$HERE"

rm -rf "$DEST/model.new" && cp -R "$HERE/artifacts/model" "$DEST/model.new"
rm -rf "$DEST/model" && mv "$DEST/model.new" "$DEST/model"
rm -rf "$DEST/adapter.new" && cp -R "$HERE/artifacts/adapter" "$DEST/adapter.new"
rm -rf "$DEST/adapter" && mv "$DEST/adapter.new" "$DEST/adapter"
cp "$HERE/artifacts/style_scorer.joblib" "$DEST/style_scorer.joblib"
# private list of names from your own writing, so the normaliser capitalises them (optional)
[ -f "$HERE/data/names.txt" ] && cp "$HERE/data/names.txt" "$DEST/names.txt"

# small meaning-check models (MiniLM embedder 90 MB, NLI 50 MB), copied so the app never needs the network
"$HERE/.venv/bin/python" - "$DEST" <<'PY'
import os, shutil, sys
from huggingface_hub import snapshot_download
dest = sys.argv[1]
for rid in ("sentence-transformers/all-MiniLM-L6-v2", "MoritzLaurer/xtremedistil-l6-h256-mnli-fever-anli-ling-binary"):
    src = snapshot_download(rid, allow_patterns=["config.json", "tokenizer.json", "model.safetensors"])
    out = os.path.join(dest, rid.split("/")[1])
    os.makedirs(out, exist_ok=True)
    for f in ("config.json", "tokenizer.json", "model.safetensors"):
        shutil.copyfile(os.path.join(src, f), os.path.join(out, f))   # follows the cache symlinks
    print("  meaning model:", out)
PY

cat > "$BIN/suhaanify" <<EOF
#!/bin/bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # everything is local; never touch the network
exec "$DEST/venv/bin/python" -m suhaanify "\$@"
EOF
chmod +x "$BIN/suhaanify"

# ---- macOS app bundle
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Suhaanify</string>
  <key>CFBundleDisplayName</key><string>Suhaanify</string>
  <key>CFBundleIdentifier</key><string>local.suhaanify.app</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleExecutable</key><string>Suhaanify</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF
cat > "$APP/Contents/MacOS/Suhaanify" <<EOF
#!/bin/bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$DEST/venv/bin/python" -m suhaanify app
EOF
chmod +x "$APP/Contents/MacOS/Suhaanify"
[ -f "$HERE/assets/AppIcon.icns" ] && cp "$HERE/assets/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"

echo "Installed:"
echo "  CLI  $BIN/suhaanify"
echo "  App  $APP"
echo "  Data $DEST"
case ":$PATH:" in *":$BIN:"*) ;; *) echo "Add $BIN to your PATH to use the CLI.";; esac
