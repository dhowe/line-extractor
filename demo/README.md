# Informative Drawings — local demo

A recreation of the [Hugging Face Space](https://huggingface.co/spaces/carolineec/informativedrawings)
for **Informative Drawings** — *Learning to generate line drawings that convey geometry and
semantics* (Chan, Durand, Isola, CVPR 2022). Upload a photo, get a sketch-style line drawing.

| | |
|---|---|
| Project page | https://carolineec.github.io/informative_drawings/ |
| Paper | https://arxiv.org/abs/2203.12691 |
| Code | https://github.com/carolineec/informative-drawings |
| Original Space | https://huggingface.co/spaces/carolineec/informativedrawings |

## Quick start

```bash
bash demo/setup.sh                      # venv + deps + weights + smoke test
demo/.venv/bin/python demo/app.py       # http://127.0.0.1:7860
```

`setup.sh` uses [uv](https://docs.astral.sh/uv/) when available (much faster) and falls back to
`python3 -m venv`. It downloads the two 17 MB generator checkpoints used by the original Space
into `demo/weights/` (gitignored).

Already have a Python environment? Then just:

```bash
pip install -r demo/requirements.txt
python demo/app.py
```

## Options

```
python demo/app.py --help

--weights DIR     directory with model.pth / model2.pth   (default demo/weights)
--device DEVICE   auto | cpu | mps | cuda                 (default auto: cuda > mps > cpu)
--no-preload      load checkpoints lazily on first request instead of at startup
--share           expose a public gradio.live URL
--server-name, --port, --quiet
```

## What you get in the UI

| Control | Effect |
|---|---|
| **Style** | `style 1` (`model.pth`, sketchier) or `style 2` (`model2.pth`, cleaner) |
| **Resize** | `keep aspect ratio` (fit long side) or `square center-crop` — the latter matches the paper's `resize_and_crop` preprocessing |
| **Long side** | 128–1024 px; 256 is the training resolution |
| **Line darkness** | gamma on the grayscale output, >1 thickens/darkens strokes |
| **Invert** | white lines on black |
| **Compare styles** | run both generators and show a side-by-side gallery |
| **Save** | write the drawing into `demo/output/` |

Outputs are shown three ways: the drawing alone, both styles side by side, and input-vs-output.
The status line reports device, resolutions and inference time.

## Vectorizing for AxiDraw

`demo/vectorize.py` turns a drawing into **centerline SVG paths** — the pen path, not a
traced outline — sized so 1 SVG user unit = 1 mm, which is how AxiDraw gets exact scaling.

```bash
# from a photo, generating the line art first
 demo/.venv/bin/python demo/vectorize.py photos/ -o out/ --model --style 2 \
     --detail 0.4 --single-line --page "A4 landscape"

# from an existing line-art PNG
 demo/.venv/bin/python demo/vectorize.py drawing.png -o drawing.svg --detail 0.55 --debug
```

In the UI the **AxiDraw preview** panel renders the *actual SVG* (not a rasterization) on a
page-coloured mat, with the sheet size and mm/px scale in its caption. It re-traces
automatically whenever any vector option changes — Detail, single-line, trace resolution,
page, stroke width, margin, suppress-hatching, max turn — as well as on style, resize and
gamma changes and on image upload. Sliders fire on release rather than per pixel of drag, and
the traced source render is memoised on (image, style, crop, gamma, size), so moving Detail
re-runs only the trace:

```
cold call (generate + trace)        0.66 s
Detail 0.15 / 0.60 / 0.95        0.12 / 0.34 / 0.82 s   → 22 / 172 / 394 paths
page A4 → A3 → fit               0.18 / 0.22 s
```

A `.svg` download sits under the preview, and turning *Vectorize for AxiDraw* off hides the
whole vector output.

From the command line:

| Control | Effect |
|---|---|
| **Detail** | `0` = a few long hand-drawn lines, `1` = keep hatching and small marks. Drives stroke-length floor, texture suppression, simplification and an ink budget together; geometric thresholds are quoted for a 512px reference and auto-scale, so `0.3` means the same thing at any size. |
| **Single continuous line** | one `<path>`, pen never lifts. Travel between features is *drawn*, the classic one-line-drawing look. `--hide-connectors` makes them pen-up jumps instead. |
| **Trace resolution** | the SVG is traced from its own render (default 512). Below ~384 the strokes are 1-2px and the skeleton shatters — do not trace at 256. |
| **Suppress hatching** | removes shading texture *before* skeletonizing. Essential: while hatching is in the mask every crossing is a junction and long contours arrive as confetti. |
| **Max turn (deg)** | how sharply a line may bend at a crossing and still be treated as the same stroke. Lower = only near-straight continuation. |
| **Page / Margin / Stroke width** | A4/A3/Letter in both orientations, or `fit` for a page sized to the art. Stroke width is mm; 0.35 prints a normal fineliner. |

### How it works

```
raster ─▶ binarize ─▶ despeckle ─▶ suppress texture ─▶ reconnect gaps (guarded)
       ─▶ skeletonize ─▶ graph (endpoints + junction clusters)
       ─▶ prune spurs ─▶ TRACE by directional continuity ─▶ length/blob/ink filters
       ─▶ RDP + line / circle / cubic-Bézier fit ─▶ NN + 2-opt ordering ─▶ SVG
```

The step that does the real work is **tracing by directional continuity**. A hatch mesh
makes every crossing a junction, so a naive walk shatters the artist's contour into 1px
fragments; instead the tracer goes longest-first and, at each junction, keeps going in the
straightest available direction. On the cat example that alone took mean stroke length from
118px to 2760px and long strokes from 4 to 15, at 96–99% fidelity.

Texture is detected by *crowding beyond one stroke*: local ink density is compared against
what a single stroke of this thickness could produce in the same window, so the criterion is
resolution- and density-independent, and a lone straight line — also "dense and parallel" —
is never mistaken for hatching. Bold ink is protected, because in these drawings the
structural contour is the heavier line.

### What the numbers mean

Every conversion prints a scorecard:

```
drawing.png -> drawing.svg   466 stroke paths from 466 strokes · detail=1.00 · ink=15.0% ·
  hatching removed=1774px · stroke~2.8px · fit=94% on-ink=100% kept=90% of ink ·
  reproduced=69% of visible ink · path 8450mm + travel 800mm · ~7.1 min on 424×250mm
```

| | |
|---|---|
| `fit` | emitted geometry vs the centrelines it was supposed to draw — catches over-simplification and Bézier overshoot |
| `on-ink` | emitted ink that lands on real ink — catches drift and bad junction snapping |
| `kept` | drawing ink that survived the detail filters — the number the Detail slider moves |
| `reproduced` | ink you can actually *see* in the source that came back — scored against the raw greyscale, so ink lost to thresholding and despeckling counts too. The honest "does it look the same" |
| `path` / `travel` | pen-down distance and pen-up travel; ordering (NN + 2-opt) typically cuts travel ~90%, e.g. 8448mm → 800mm |

### Why the plot is lighter than the drawing (and the preview that lies about it)

A centrelines file records *where the pen goes*, not *how heavy the mark was*. The model's
strokes measure ~2.8px, which at `fit` page scale is **2.25mm of ink — but a 0.35mm fineliner
lays down 0.35mm**. Same paths, ~6× lighter. This is physical, not a tracer bug: no SVG
attribute thickens a line a pen cannot. What was a bug is that the preview drew those hairlines
and so *looked* far emptier than the drawing at any Detail value.

So the preview now has its own stroke-weight switch:

* **Match the drawing** (default) — previews the paths at the weight measured in the ink, so
  Detail=1 genuinely looks like the raster. Its caption says so: `ink 2.25mm (pen plots 0.35mm)`.
* **Actual pen width** — what the plotter will really put down. Use this to judge the sheet.

The downloaded `.svg` always keeps the physical pen width.

Expect Detail=1 to land around **65-70% reproduced** on these drawings. The remaining third is
the faintest anti-aliased halo plus hatch masses that a single centreline cannot fill; if you
need those darker, the honest fix is more ink on paper — go over the dense regions twice, or
plot a heavier pen.

`demo/test_vectorize.py` asserts all of this — mm-exact viewBox, page fitting, single-line
invariants, detail monotonicity, tracing beating a naive walk, ordering beating no ordering,
degenerate inputs, and that the rasteriser covers the geometry it is given:

```
33 checks · PASS
```

### Honest limitations

* **Coarse detail can drop a subject that is rendered purely as hatching.** If the cat's body
  *is* cross-hatching, "ignore the hatching" removes the cat; slide Detail up. That is a
  representation limit of the generator, not a tracer bug.
* **Single-line connectors are real ink.** That is the requested look, but travel segments
  are visible lines across blank paper; `--hide-connectors` gives pen-up jumps instead.
* **Corners are fitted, not idealized.** A slightly wobbly line stays wobbly; only near-
  circular closed shapes are snapped to true circles.
* **Weight is not recoverable from a centrelines file.** See "Why the plot is lighter" above —
  at Detail=1 about two thirds of the visible ink comes back, and what is missing is mass
  (hatch fills, faint halos), not structure.

## Files

```
demo/
├── app.py            Gradio Blocks UI + CLI (raster + AxiDraw vector controls)
├── predictor.py      preprocessing / inference, imports Generator from the repo's model.py
├── vectorize.py      raster → centerline SVG for AxiDraw, with its own CLI
├── smoke_test.py     headless check: both styles × every example, flags blank output
├── test_vectorize.py 33 acceptance checks for the vectorizer
├── setup.sh          venv + deps + weight download + smoke test
├── requirements.txt
├── examples/         cat.png, bridge.png, lizard.png (from examples/test)
├── weights/          model.pth, model2.pth          (downloaded, gitignored)
└── output/           saved drawings and SVGs (gitignored)
```

`predictor.py` deliberately **imports `Generator` from the repository root `model.py`** instead of
copying it, so the demo can never drift from the training architecture. Nothing training-only
(`InceptionV3`, `GlobalGenerator2`, CLIP) is imported, so CLIP is not required to run the demo.

## Verify it works

```bash
demo/.venv/bin/python demo/smoke_test.py       # raster generation
demo/.venv/bin/python demo/test_vectorize.py   # vectorizer acceptance tests
```

```
device: mps
ok   bridge.png   style 1  size=(256, 172) mean= 224.3 std= 51.6 ink= 8.9%   1463ms
ok   bridge.png   style 2  size=(256, 172) mean= 226.1 std= 58.6 ink=10.0%     47ms
...
PASS
```

`ink` is the fraction of pixels darker than mid-grey; a blank output (broken checkpoint or
preprocessing) fails the check.

## Differences from the original Space

The original `app.py` targets Gradio 2/3 (`gr.inputs.Image`, `gr.outputs.Image`, `iface.launch()`),
which no longer exists in current Gradio, and it runs the raw uploaded image through the network
with no resizing. This version keeps the same weights, styles and examples but:

* uses the modern `gr.Blocks` API (Gradio ≥ 5, tested on 6.32),
* accelerates on CUDA/MPS with automatic CPU fallback when an op has no kernel,
* resizes sensibly (multiples of 4, since the generator downsamples twice),
* adds gamma / invert / square-crop / style-comparison / save controls and an examples gallery,
* disables analytics and shows timing info.

## Notes

* First request pays checkpoint load + kernel warm-up unless you start without `--no-preload`
  (warm-up is on by default).
* On Apple Silicon the 256 px pass takes ~20 ms; CPU is roughly 10× slower.
* `*.pth` is ignored by the repo's root `.gitignore`, so weights never get committed.
* For training instead of inference, follow the top-level [README](../README.md) — it needs the
  `feats2Geom` checkpoint and CLIP.
