#!/usr/bin/env python3
"""Headless smoke test for the demo — no Gradio required.

    python demo/smoke_test.py

Generates a drawing for every image in demo/examples with both styles, saves it
to demo/output/smoke/, and fails if the output is blank (a common symptom of a
corrupt checkpoint or a broken preprocessing path).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from predictor import EXAMPLES_DIR, OUTPUT_DIR, STYLES, DrawingModel

SMOKE_DIR = OUTPUT_DIR / "smoke"
MIN_STD = 4.0  # a blank (uniform) image has ~0 std


def main() -> int:
    images = sorted(EXAMPLES_DIR.glob("*.png")) + sorted(EXAMPLES_DIR.glob("*.jpg"))
    if not images:
        print(f"FAIL: no example images in {EXAMPLES_DIR}")
        return 1

    model = DrawingModel()
    print(f"device: {model.device}")
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    failures = 0
    for path in images:
        image = Image.open(path)
        for style in STYLES:
            result = model.generate(image, style=style, size=256)
            arr = np.asarray(result.drawing, dtype=np.float32)
            ink = float((arr < 128).mean())
            out = SMOKE_DIR / f"{path.stem}_{style.replace(' ', '')}.png"
            result.drawing.save(out)
            ok = arr.std() > MIN_STD and 0.005 < ink < 0.95
            failures += 0 if ok else 1
            print(
                f"{'ok  ' if ok else 'FAIL'} {path.name:<12} {style:<8} "
                f"size={result.output_size} mean={arr.mean():6.1f} std={arr.std():5.1f} "
                f"ink={ink:5.1%} {result.elapsed_ms:6.0f}ms -> {out.name}"
            )

    print("\nPASS" if failures == 0 else f"\nFAIL: {failures} blank/suspicious output(s)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
