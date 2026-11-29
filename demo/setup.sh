#!/usr/bin/env bash
# One-shot setup for the Informative Drawings demo:
#   1. create an isolated virtualenv (uv if available, otherwise python -m venv)
#   2. install torch / torchvision / gradio
#   3. download the pretrained generators from the original Hugging Face Space
#   4. run the smoke test
#
# Usage:  bash demo/setup.sh
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$DEMO_DIR/.venv"
WEIGHTS="$DEMO_DIR/weights"
SPACE="https://huggingface.co/spaces/carolineec/informativedrawings/resolve/main"
PY_VERSION="3.12"

mkdir -p "$WEIGHTS"

echo "==> virtualenv"
if command -v uv >/dev/null 2>&1; then
  [ -d "$VENV" ] || uv venv --python "$PY_VERSION" "$VENV"
  uv pip install --python "$VENV/bin/python" -r "$DEMO_DIR/requirements.txt"
else
  [ -d "$VENV" ] || python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install -r "$DEMO_DIR/requirements.txt"
fi

echo "==> weights"
for f in model.pth model2.pth; do
  if [ -s "$WEIGHTS/$f" ]; then
    echo "    $f already present ($(du -h "$WEIGHTS/$f" | cut -f1))"
  else
    echo "    downloading $f"
    curl -fL --retry 3 -o "$WEIGHTS/$f" "$SPACE/$f?download=true"
  fi
done

echo "==> smoke test"
"$VENV/bin/python" "$DEMO_DIR/smoke_test.py"

echo
echo "Done. Start the demo with:"
echo "    $VENV/bin/python $DEMO_DIR/app.py"
echo "then open http://127.0.0.1:7860"
