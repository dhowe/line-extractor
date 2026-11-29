#!/usr/bin/env python3
"""Gradio demo for Informative Drawings (recreation of the Hugging Face Space).

    python demo/app.py                 # http://127.0.0.1:7860
    python demo/app.py --device cpu    # force CPU
    python demo/app.py --share         # public gradio.live link

Differences from the original Space (carolineec/informativedrawings):
  * modern Gradio Blocks UI instead of the removed ``gr.inputs``/``gr.outputs`` API
  * MPS / CUDA acceleration with automatic CPU fallback
  * optional square center-crop (matches the paper's 256x256 preprocessing),
    line-darkness gamma, inversion, side-by-side comparison and style comparison
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path

import gradio as gr

from predictor import (
    CROP_MODES,
    DEFAULT_CROP,
    DEFAULT_STYLE,
    EXAMPLES_DIR,
    OUTPUT_DIR,
    STYLES,
    WEIGHTS_DIR,
    DrawingModel,
    save_result,
)
from vectorize import PAGES_MM, VectorConfig, vectorize

DEMO_DIR = Path(__file__).resolve().parent

TITLE = "Informative Drawings"
DESCRIPTION = f"""
## {TITLE}

Turn a photograph into a clean line drawing, following
*Learning to generate line drawings that convey geometry and semantics* — Chan, Durand, Isola (CVPR 2022).

[[project page]](https://carolineec.github.io/informative_drawings/) ·
[[paper]](https://arxiv.org/abs/2203.12691) ·
[[code]](https://github.com/carolineec/informative-drawings) ·
[[original Space]](https://huggingface.co/spaces/carolineec/informativedrawings)

Upload an image (or click an example), pick a style, and hit **Generate**.
"""

EXAMPLE_IMAGES = sorted(EXAMPLES_DIR.glob("*.png")) if EXAMPLES_DIR.exists() else []

model: DrawingModel | None = None

# The generator is fast (~50ms on MPS) but re-running it on every slider tick is
# pure waste: the traced source only depends on image + style + crop + gamma +
# trace size, so key a small cache on those.
_RENDER_CACHE: dict[tuple, object] = {}
_RENDER_CACHE_MAX = 24


def _trace_source(image, style: str, crop: str, gamma: float, trace_size: int):
    """The drawing the SVG is traced from, memoised across slider drags."""
    key = (hashlib.md5(image.tobytes()).hexdigest(), style, crop, round(float(gamma), 3), int(trace_size))
    hit = _RENDER_CACHE.get(key)
    if hit is not None:
        return hit, True
    drawing = model.generate(image, style=style, size=int(trace_size), crop=crop,
                             gamma=gamma, invert=False).drawing
    if len(_RENDER_CACHE) >= _RENDER_CACHE_MAX:
        _RENDER_CACHE.pop(next(iter(_RENDER_CACHE)))
    _RENDER_CACHE[key] = drawing
    return drawing, False


def make_svg(image, style, crop, gamma, vector_size, detail, single_line, page,
             stroke_width_mm, margin_mm, remove_hatch, max_turn_deg):
    """Trace the drawing and write the .svg, returning (path, VectorResult, ms).

    Tracing needs room: at the 256px training resolution the strokes are 1-2px and
    the skeleton shatters, so the SVG always comes from its own larger render.
    """
    trace_size = max(int(vector_size), 384)
    source, _cached = _trace_source(image, style, crop, gamma, trace_size)
    t0 = time.perf_counter()
    vec, _ = vectorize(source, VectorConfig(
        detail=detail, single_line=single_line, page=page,
        stroke_width_mm=stroke_width_mm, margin_mm=margin_mm, hatch_removal=remove_hatch,
        max_turn_deg=max_turn_deg,
    ))
    ms = (time.perf_counter() - t0) * 1000.0
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(getattr(image, "name", None) or "drawing").stem
    tag = f"{stem}_{style.replace(' ', '')}_{detail:.2f}{'_single' if single_line else ''}.svg"
    path = OUTPUT_DIR / tag
    path.write_text(vec.svg)
    return path, vec, ms


MATCH_INK = "Match the drawing"
ACTUAL_PEN = "Actual pen width"


def svg_preview_html(vec, page: str, weight: str = MATCH_INK) -> str:
    """Render the real SVG inline, framed like the sheet of paper it will plot on.

    The file's width/height are in mm (so AxiDraw scales exactly); a browser would
    draw that at ~800px, so the preview swaps them for fitted pixel sizes while
    keeping the viewBox — the vector is shown as-is, just shrunk.

    ``weight`` picks how thick the lines are *drawn in the preview*. A centrelines file
    records where the pen goes, not how heavy the original mark was: the model's strokes
    are several pixels wide, so at a real 0.35mm pen width the same paths read as a much
    fainter drawing than the raster. "Match the drawing" previews them at the weight
    actually measured in the ink, which is what makes detail=1 look like the image. The
    downloaded .svg always keeps the physical pen width.
    """
    pw, ph = vec.page_mm
    k = 560.0 / max(pw, ph)
    shown = re.sub(r'\swidth="[\d.]+mm"', f' width="{pw * k:.0f}px"', vec.svg, count=1)
    shown = re.sub(r'\sheight="[\d.]+mm"', f' height="{ph * k:.0f}px"', shown, count=1)
    pen = float(vec.params.get("stroke_width_mm", 0.35))
    w = pen if weight == ACTUAL_PEN else max(pen, vec.ink_weight_mm or pen)
    shown = re.sub(r'stroke-width="[\d.]+"', f'stroke-width="{w:.2f}"', shown)
    shown = shown.replace("<svg ", '<svg style="display:block;background:#fff" ', 1)
    note = (f"pen {pen:.2f}mm" if weight == ACTUAL_PEN
            else f"ink {w:.2f}mm (pen plots {pen:.2f}mm)")
    return (
        f'<div style="background:#4a4a55;padding:10px;border-radius:6px;'
        f'display:inline-block;box-shadow:0 3px 10px rgba(0,0,0,.5)">'
        f'<div style="font:11px/1.4 ui-monospace,monospace;color:#c9c9d4;margin:0 0 6px 2px">'
        f'{page} · {pw:.0f}×{ph:.0f}mm · 1 unit = 1 mm · scale {vec.scale_mm_per_px:.3f} mm/px · {note}</div>'
        f'{shown}</div>'
    )


def predict(
    image,
    style: str,
    size: int,
    crop: str,
    gamma: float,
    invert: bool,
    compare: bool,
    save: bool,
    do_vectorize: bool = False,
    detail: float = 0.5,
    single_line: bool = False,
    vector_size: int = 512,
    page: str = "A4 portrait",
    stroke_width_mm: float = 0.35,
    margin_mm: float = 10.0,
    remove_hatch: bool = True,
    max_turn_deg: float = 68.0,
    preview_weight: str = MATCH_INK,
):
    """Run the generator (and optionally the AxiDraw vectorizer) for the UI."""
    if image is None:
        raise gr.Error("Upload an image first (or click one of the examples).")

    assert model is not None
    result = model.generate(image, style=style, size=int(size), crop=crop, gamma=gamma, invert=invert)

    saved_path = None
    if save:
        saved_path = save_result(result, getattr(image, "name", None) or "drawing", OUTPUT_DIR)

    status = (
        f"**style** `{result.style}` · **device** `{result.device}` · "
        f"**input** {result.input_size[0]}×{result.input_size[1]} · "
        f"**drawing** {result.output_size[0]}×{result.output_size[1]} · "
        f"**{result.elapsed_ms:.0f} ms**"
    )

    # ---- AxiDraw vectorisation ------------------------------------------------
    svg_path, vec, vec_ms = (None, None, 0.0)
    if do_vectorize:
        svg_path, vec, vec_ms = make_svg(image, style, crop, gamma, vector_size, detail,
                                         single_line, page, stroke_width_mm, margin_mm,
                                         remove_hatch, max_turn_deg)

    preview = (gr.update(value=svg_preview_html(vec, page, preview_weight), visible=True) if vec
               else gr.update(visible=False))
    fileup = gr.update(value=str(svg_path) if svg_path else None, visible=bool(svg_path))
    vec_status = (f"**SVG** — {vec.summary()} · traced in {vec_ms:.0f} ms · `{svg_path.name}`"
                  if vec else "")

    if compare:
        gallery = []
        for candidate in STYLES:
            other = model.generate(image, style=candidate, size=int(size), crop=crop, gamma=gamma, invert=invert)
            gallery.append((other.drawing, candidate))
        return (
            gr.update(visible=False),
            gr.update(value=gallery, visible=True),
            gr.update(value=result.comparison, visible=True),
            status,
            preview, fileup, vec_status,
        )

    note = f"\n\nSaved raster to `{saved_path}`" if saved_path else ""
    return (
        gr.update(value=result.drawing, visible=True),
        gr.update(visible=False),
        gr.update(value=result.comparison, visible=True),
        status + note,
        preview, fileup, vec_status,
    )


def vector_preview(image, style, crop, gamma, invert, do_vectorize, detail, single_line,
                   vector_size, page, stroke_width_mm, margin_mm, remove_hatch, max_turn_deg,
                   preview_weight=MATCH_INK):
    """Re-trace and re-show the SVG whenever a vector option changes.

    Only wired to the controls that can alter the paths; the generator behind the
    traced render is cached, so dragging Detail costs a trace (~0.1-0.5s), not a
    re-render.
    """
    if image is None or not do_vectorize:
        return gr.update(visible=False), gr.update(value=None, visible=False), ""
    svg_path, vec, vec_ms = make_svg(image, style, crop, gamma, vector_size, detail,
                                     single_line, page, stroke_width_mm, margin_mm,
                                     remove_hatch, max_turn_deg)
    return (gr.update(value=svg_preview_html(vec, page, preview_weight), visible=True),
            gr.update(value=str(svg_path), visible=True),
            f"**SVG** — {vec.summary()} · traced in {vec_ms:.0f} ms · `{svg_path.name}`")


def _seed_preview() -> str:
    """Show a real trace before the first upload, so the panel is never a blank box."""
    if model is None or not EXAMPLE_IMAGES:
        return ""
    try:
        from PIL import Image
        _, vec, _ms = make_svg(Image.open(EXAMPLE_IMAGES[0]), DEFAULT_STYLE, DEFAULT_CROP,
                               1.0, 512, 0.5, False, "A4 portrait", 0.35, 10.0, True, 68.0)
        return svg_preview_html(vec, "A4 portrait")
    except Exception as exc:  # never let a preview break the app
        print(f"[demo] preview seed skipped: {exc}", flush=True)
        return ""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            with gr.Column(scale=1):
                inp_image = gr.Image(label="Input", type="pil", sources=["upload"], height=320)
                inp_style = gr.Radio(list(STYLES), value=DEFAULT_STYLE, label="Style")
                inp_crop = gr.Radio(CROP_MODES, value=DEFAULT_CROP, label="Resize")
                inp_size = gr.Slider(128, 1024, value=256, step=64, label="Long side (px)",
                                     info="256 is what the model was trained on; larger is slower")
                inp_gamma = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Line darkness (gamma)")
                with gr.Row():
                    inp_invert = gr.Checkbox(label="Invert", value=False)
                    inp_compare = gr.Checkbox(label="Compare styles", value=False)
                    inp_save = gr.Checkbox(label="Save to demo/output", value=False)

                with gr.Accordion("AxiDraw vector (SVG paths)", open=True):
                    v_enable = gr.Checkbox(label="Vectorize for AxiDraw", value=True,
                                          info="centerline paths, 1 user unit = 1 mm")
                    v_detail = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Detail",
                                         info="coarse = few long hand-drawn lines, "
                                              "fine = keep hatching and small marks")
                    v_single = gr.Checkbox(label="Single continuous line",
                                           value=False,
                                           info="one path, pen never lifts (connectors are drawn)")
                    v_size = gr.Slider(384, 1024, value=512, step=64, label="Trace resolution",
                                       info="SVGs are traced from a separate render; 256 is too coarse")
                    v_page = gr.Dropdown(list(PAGES_MM) + ["fit"], value="A4 portrait", label="Page")
                    with gr.Row():
                        v_stroke = gr.Number(value=0.35, precision=2, label="Stroke width (mm)")
                        v_margin = gr.Number(value=10.0, precision=1, label="Margin (mm)")
                    with gr.Row():
                        v_hatch = gr.Checkbox(label="Suppress hatching", value=True)
                        v_turn = gr.Slider(30.0, 89.0, value=68.0, step=1.0, label="Max turn (deg)",
                                           info="how sharply a line may bend at a crossing and still continue")

                run = gr.Button("Generate", variant="primary")

            with gr.Column(scale=2):
                out_drawing = gr.Image(label="Line drawing", type="pil")
                out_gallery = gr.Gallery(label="Style comparison", columns=2, visible=False, show_label=True)
                out_side = gr.Image(label="Input vs. output", type="pil")
                out_status = gr.Markdown()
                gr.Markdown("### AxiDraw preview\n*updates live as you change the vector options*")
                v_weight = gr.Radio([MATCH_INK, ACTUAL_PEN], value=MATCH_INK,
                                    label="Preview stroke weight",
                                    info="a pen lays one fixed width; 'Match the drawing' previews the "
                                         "weight measured in the original ink. The downloaded .svg keeps "
                                         "the pen width.")
                out_svg_preview = gr.HTML(value=_seed_preview())
                out_vec_status = gr.Markdown()
                out_svg = gr.File(label="AxiDraw SVG", visible=False)

        if EXAMPLE_IMAGES:
            # Same three examples as the original Space, plus a style-2 variant so
            # both generators are discoverable.
            rows = [
                ["cat.png", "style 1"],
                ["bridge.png", "style 1"],
                ["lizard.png", "style 2"],
                ["cat.png", "style 2"],
            ]
            by_name = {p.name: str(p) for p in EXAMPLE_IMAGES}
            gr.Examples(
                examples=[[by_name[n], s] for n, s in rows if n in by_name],
                inputs=[inp_image, inp_style],
                label="Examples",
            )

        inputs = [inp_image, inp_style, inp_size, inp_crop, inp_gamma, inp_invert, inp_compare, inp_save,
                  v_enable, v_detail, v_single, v_size, v_page, v_stroke, v_margin, v_hatch, v_turn,
                  v_weight]
        outputs = [out_drawing, out_gallery, out_side, out_status,
                   out_svg_preview, out_svg, out_vec_status]
        run.click(predict, inputs=inputs, outputs=outputs)
        inp_style.change(predict, inputs=inputs, outputs=outputs, api_visibility="private")

        # --- live SVG preview -------------------------------------------------
        # Sliders use .release (fires when the pointer is let go) rather than
        # .change, so dragging Detail does not queue a trace per pixel of travel.
        vec_inputs = [inp_image, inp_style, inp_crop, inp_gamma, inp_invert,
                      v_enable, v_detail, v_single, v_size, v_page, v_stroke, v_margin,
                      v_hatch, v_turn, v_weight]
        vec_outputs = [out_svg_preview, out_svg, out_vec_status]
        for i, comp in enumerate((v_detail, v_single, v_size, v_page, v_stroke, v_margin,
                                  v_hatch, v_turn, v_enable, v_weight, inp_style, inp_crop,
                                  inp_gamma, inp_invert)):
            trigger = comp.release if isinstance(comp, gr.Slider) else comp.change
            # one listed endpoint; the other triggers reuse the same handler
            trigger(vector_preview, inputs=vec_inputs, outputs=vec_outputs,
                    api_visibility="public" if i == 0 else "private")
        inp_image.upload(vector_preview, inputs=vec_inputs, outputs=vec_outputs,
                         api_visibility="private")

        gr.Markdown(
            "<sub>Weights: `model.pth` / `model2.pth` from the original Space, "
            f"loaded from `{WEIGHTS_DIR}`. Device: `{model.device if model else 'n/a'}`.</sub>"
        )
    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=str(WEIGHTS_DIR), help="directory containing model.pth / model2.pth")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"], help="torch device")
    p.add_argument("--no-preload", action="store_true", help="do not load checkpoints at startup")
    p.add_argument("--share", action="store_true", help="create a public gradio.live URL")
    p.add_argument("--server-name", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> None:
    global model
    args = parse_args()

    model = DrawingModel(weights_dir=args.weights, device=args.device)
    print(f"[demo] device={model.device} weights={args.weights}", flush=True)
    if not args.no_preload:
        model.warmup()
        print("[demo] checkpoints loaded and warmed up", flush=True)

    demo = build_ui()
    demo.launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        quiet=args.quiet,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
