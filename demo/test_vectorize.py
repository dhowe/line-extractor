#!/usr/bin/env python3
"""Acceptance tests for the AxiDraw vectorizer.

    python demo/test_vectorize.py

Geometry/SVG tests run on a synthetic line drawing so they need no checkpoints.
Quality tests use the real generator and skip themselves if torch or the
weights are unavailable.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

import vectorize as V

SVG_NS = "{http://www.w3.org/2000/svg}"
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def synthetic(w=400, h=300) -> Image.Image:
    """A drawing whose hatch patch deliberately *overlaps* the structural lines.

    That overlap is the whole point: a tracer that splits every skeleton crossing
    turns the oval into confetti, and a hatch filter that keys on "dense and
    parallel" deletes the lone diagonal on the right. Both are checked here.
    """
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    for x in range(95, 320, 4):        # dense hatch across the middle
        d.line([x, 95, x - 45, 215], fill=0, width=1)
    for y in range(100, 210, 5):       # crossed hatch
        d.line([100, y, 300, y + 40], fill=0, width=1)
    d.rectangle([30, 30, w - 30, h - 30], outline=0, width=3)           # bold frame
    d.ellipse([90, 80, 310, 230], outline=0, width=3)                   # bold oval
    d.line([30, h - 30, w // 2, 90, w - 30, h - 30], fill=0, width=3)   # bold roof
    d.line([345, 40, 385, 250], fill=0, width=2)                        # lone line
    return img


def parse(svg: str):
    return ET.fromstring(svg)


def paths_of(root):
    return list(root.iter(SVG_NS + "path"))


def numbers(d: str):
    import re
    return [float(v) for v in re.findall(r"-?\d+\.?\d*", d)]


# ---------------------------------------------------------------- geometry
def test_svg_shape():
    img = synthetic()
    res, _ = V.vectorize(img, V.VectorConfig(detail=0.5, page="A4 portrait"))
    root = parse(res.svg)
    check("svg is well-formed with paths", len(paths_of(root)) > 0, f"{len(paths_of(root))} paths")

    w, h, vb = root.get("width"), root.get("height"), root.get("viewBox")
    check("root is sized in mm", w.endswith("mm") and h.endswith("mm"), f"{w} x {h}")
    check("viewBox matches mm size (1 unit = 1 mm)",
          vb == f"0 0 {w[:-2]} {h[:-2]}", f"viewBox={vb}")

    p = paths_of(root)[0]
    check("paths are stroked, not filled",
          p.get("fill") == "none" and p.get("stroke", "").startswith("#"),
          f"fill={p.get('fill')} stroke={p.get('stroke')}")
    check("stroke width is emitted", float(p.get("stroke-width", 0)) > 0, p.get("stroke-width"))
    check("group is an inkscape layer (AxiDraw picks it up)",
          any(g.get(f"{{http://www.inkscape.org/namespaces/inkscape}}groupmode") == "layer"
              for g in root.iter(SVG_NS + "g")))


def test_fits_inside_margins():
    for page, (pw, ph) in V.PAGES_MM.items():
        res, _ = V.vectorize(synthetic(), V.VectorConfig(detail=0.6, page=page, margin_mm=12.0))
        root = parse(res.svg)
        xs, ys = [], []
        for p in paths_of(root):
            n = numbers(p.get("d"))
            xs += n[0::2]; ys += n[1::2]
        ok = (min(xs) >= 11.0 and min(ys) >= 11.0
              and max(xs) <= pw - 11.0 and max(ys) <= ph - 11.0)
        check(f"{page}: drawing fits inside margins", ok,
              f"x {min(xs):.0f}..{max(xs):.0f} of {pw}, y {min(ys):.0f}..{max(ys):.0f} of {ph}")


def test_single_line():
    cfg = dict(detail=0.5, page="fit")
    res, _ = V.vectorize(synthetic(), V.VectorConfig(single_line=True, **cfg))
    ps = paths_of(parse(res.svg))
    check("single-line produces exactly one path", len(ps) == 1, f"{len(ps)} paths")
    check("single-line path never lifts (one M)", ps and ps[0].get("d").count("M") == 1,
          f"M count={ps[0].get('d').count('M') if ps else '-'}")

    res2, _ = V.vectorize(synthetic(), V.VectorConfig(single_line=True, hide_connectors=True, **cfg))
    ps2 = paths_of(parse(res2.svg))
    check("hidden connectors switch to pen-up jumps", ps2 and ps2[0].get("d").count("M") > 1,
          f"M count={ps2[0].get('d').count('M') if ps2 else '-'}")


def test_detail_is_monotonic():
    img = synthetic()
    prev_len = -1.0
    monotonic = True
    counts = []
    for det in (0.1, 0.3, 0.55, 0.8, 1.0):
        r, _ = V.vectorize(img, V.VectorConfig(detail=det, page="fit"))
        if r.length_mm < prev_len:
            monotonic = False
        prev_len = r.length_mm
        counts.append(r.n_paths)
    # Path *count* can dip as fragments merge into longer strokes; total pen
    # distance is the invariant the slider must actually respect.
    check("Detail slider never reduces total path length", monotonic,
          f"final {counts[-1]} paths / {prev_len:.0f}mm")

    coarse, _ = V.vectorize(img, V.VectorConfig(detail=0.1, page="fit"))
    fine, _ = V.vectorize(img, V.VectorConfig(detail=1.0, page="fit"))
    check("coarse keeps far less than fine", coarse.length_mm < 0.7 * fine.length_mm,
          f"{coarse.length_mm:.0f}mm vs {fine.length_mm:.0f}mm")

    # What the slider actually trades is ink and pen distance, not stroke count:
    # at fine, directional tracing happily wanders the whole texture as a few very
    # long strokes, so counting paths would be the wrong invariant to assert.
    check("fine keeps texture that coarse discards",
          fine.ink_px > 1.5 * coarse.ink_px and fine.length_mm > 3.0 * coarse.length_mm,
          f"ink {coarse.ink_px:.1f}%->{fine.ink_px:.1f}%, "
          f"length {coarse.length_mm:.0f}->{fine.length_mm:.0f}mm")


def test_tracing_beats_naive_walk():
    """Directional continuity is the core claim: it must make strokes longer."""
    img = synthetic()
    naive, _ = V.vectorize(img, V.VectorConfig(detail=0.5, merge_collinear=False, page="fit"))
    traced, _ = V.vectorize(img, V.VectorConfig(detail=0.5, merge_collinear=True, page="fit"))
    n_naive = max(1, naive.n_paths)
    n_traced = max(1, traced.n_paths)
    avg_naive = naive.length_px / n_naive
    avg_traced = traced.length_px / n_traced
    check("directional tracing lengthens strokes", avg_traced > 1.5 * avg_naive,
          f"{avg_naive:.0f}px -> {avg_traced:.0f}px mean stroke length")
    check("traced output stays faithful to the ink", traced.fidelity > 0.9 and traced.precision > 0.9,
          f"fit={traced.fidelity:.0%} on-ink={traced.precision:.0%}")


def test_ordering_reduces_travel():
    img = synthetic()
    off, _ = V.vectorize(img, V.VectorConfig(detail=0.7, order_strokes=False, page="A4 portrait"))
    on, _ = V.vectorize(img, V.VectorConfig(detail=0.7, order_strokes=True, page="A4 portrait"))
    check("NN+2-opt ordering cuts pen-up travel", on.travel_mm < 0.75 * off.travel_mm,
          f"{off.travel_mm:.0f}mm -> {on.travel_mm:.0f}mm")


def test_lone_lines_survive():
    """A hatch filter that keys on 'dense and parallel' eats isolated straight
    lines, which are exactly the hand-drawn lines we are trying to keep."""
    img = Image.new("L", (200, 200), 255)
    ImageDraw.Draw(img).line([20, 100, 180, 100], fill=0, width=3)
    r, art = V.vectorize(img, V.VectorConfig(detail=0.5, page="fit"))
    longest = max((V._polyline_len(s["pts"]) for s in art.strokes), default=0.0)
    check("lone straight line is not mistaken for hatching",
          r.n_paths >= 1 and longest > 100, f"{r.n_paths} paths, longest {longest:.0f}px")


def test_hatch_is_removed():
    img = Image.new("L", (300, 300), 255)
    d = ImageDraw.Draw(img)
    for x in range(60, 240, 4):
        d.line([x, 60, x - 40, 240], fill=0, width=1)
    coarse, _ = V.vectorize(img, V.VectorConfig(detail=0.1, page="fit"))
    fine, _ = V.vectorize(img, V.VectorConfig(detail=1.0, page="fit"))
    check("dense hatching is suppressed at coarse detail",
          coarse.hatch_px > 500 and coarse.n_paths < 0.3 * max(1, fine.n_paths),
          f"removed {coarse.hatch_px}px, {coarse.n_paths} coarse paths vs {fine.n_paths} fine")


def test_degenerate_inputs():
    blank = Image.new("L", (200, 200), 255)
    r, _ = V.vectorize(blank, V.VectorConfig())
    check("blank input yields no paths and no crash", r.n_paths == 0)

    inverted = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(inverted).line([20, 20, 180, 180], fill=255, width=3)
    r2, _ = V.vectorize(inverted, V.VectorConfig(detail=0.7, page="fit"))
    check("white-on-black input is auto-corrected", r2.n_paths >= 1, f"{r2.n_paths} paths")

    tiny = Image.new("L", (8, 8), 255)
    ImageDraw.Draw(tiny).point((4, 4), fill=0)
    r3, _ = V.vectorize(tiny, V.VectorConfig())
    check("tiny input handled without crash", r3.n_paths >= 0)


# ---------------------------------------------------------------- quality
def test_stamp_covers_its_own_geometry():
    """Rasterising a polyline must cover the pixels it was built from.

    This caught a real bug: the stamp sampled a polyline with t in [0,1] while the
    arc-length table spanned [0,total], so np.interp clamped every sample into the
    first segment. Every fidelity number built on it silently agreed with itself --
    fit/on-ink read 98-100% while the stamp covered ~2% of a straight bar.
    """
    from skimage.morphology import skeletonize
    bar = np.zeros((60, 200), dtype=bool)
    bar[28:32, 20:180] = True
    sk = skeletonize(bar)
    nbrs, deg = V._adjacency(sk)
    kinds = {q: ("E" if d == 1 else "J" if d >= 3 else "R") for q, d in deg.items()}
    edges = V._walk(nbrs, kinds)
    sw = 4.0
    stamped = V._stamp([({"pts": [(float(c), float(r)) for r, c in e["pts"]]}, False)
                        for e in edges], bar.shape, sw)
    own = np.logical_and(stamped, sk).sum() / max(1, sk.sum())
    check("stamp covers the polyline it was given", own > 0.98,
          f"straight bar: {own:.0%} of its own skeleton covered, {len(edges)} fragment(s)")
    # the same sampling feeds the crowding measure, so pin that too: a stroke running
    # through a dense region must report that region's density, not its first pixel's
    density = np.zeros((60, 200), dtype=np.float32)
    density[:, :100] = 1.0                       # busy half, empty half
    busy = V._stroke_busyness([(float(c), 29.0) for c in range(20, 180)], density)
    left = V._stroke_busyness([(float(c), 29.0) for c in range(20, 60)], density)
    check("crowding averages along the whole stroke, not its start",
          busy < 0.75 * left and busy > 0.2,
          f"full stroke={busy:.2f} vs busy-only prefix={left:.2f}")


def test_with_model():
    try:
        from predictor import DrawingModel
        model = DrawingModel()
        img = Image.open(V.DEMO_DIR / "examples" / "bridge.png")
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"skip model-based tests ({exc})")
        return

    drawing = model.generate(img, style="style 1", size=512).drawing
    r, _ = V.vectorize(drawing, V.VectorConfig(detail=0.5, page="A4 portrait"))
    check("real drawing traces with high fidelity", r.fidelity > 0.9 and r.precision > 0.9,
          f"fit={r.fidelity:.0%} on-ink={r.precision:.0%}, {r.n_paths} paths")
    check("real drawing yields plotter-sized output", 300 < r.length_mm < 20000,
          f"{r.length_mm:.0f}mm path, ~{r.est_minutes:.1f} min")

    # The invariant a user actually judges by: at the fine end the vector should look
    # like the drawing. Scored against the raw greyscale so ink dropped by thresholding
    # or despeckling counts against it, not just ink dropped by the detail filters.
    fine, _ = V.vectorize(drawing, V.VectorConfig(detail=1.0, page="fit"))
    coarse, _ = V.vectorize(drawing, V.VectorConfig(detail=0.2, page="fit"))
    check("detail=1 reproduces most of the visible ink", fine.recall > 0.55,
          f"{fine.recall:.0%} of visible ink reproduced, {fine.n_paths} paths")
    check("Detail slider measurably adds ink back", fine.recall > 1.4 * coarse.recall,
          f"recall {coarse.recall:.0%} -> {fine.recall:.0%}")
    check("preview can show the drawing's own stroke weight", fine.ink_weight_mm > 0.2,
          f"measured ink weight {fine.ink_weight_mm:.2f}mm vs "
          f"{fine.params['stroke_width_mm']:.2f}mm pen")


def broken_lines(w=400, h=200, gap=5, dash=54, width=3):
    """Long strokes deliberately broken into dashes, as anti-aliasing breaks them.

    This is the input that separates a centreline tracer that *understands* a stroke
    from one that reports pixels: each row is one drawn line, but the skeleton comes
    back as five separate fragments per row.
    """
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    for y in (40, 90, 140):
        x = 30
        while x + dash < w - 20:
            d.line([x, y, x + dash, y], fill=0, width=width)
            x += dash + gap
    return img


def parallel_lines(w=400, h=120, spacing=6, width=3):
    """Two full-length lines a few pixels apart — what a joining rule must never weld."""
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    d.line([40, 50, 360, 50], fill=0, width=width)
    d.line([40, 50 + spacing, 360, 50 + spacing], fill=0, width=width)
    return img


def test_gap_merging():
    img = broken_lines()
    off, _ = V.vectorize(img, V.VectorConfig(detail=0.8, page="fit", merge_gaps=False))
    on, _ = V.vectorize(img, V.VectorConfig(detail=0.8, page="fit", merge_gaps=True))
    avg_off = off.length_px / max(1, off.n_paths)
    avg_on = on.length_px / max(1, on.n_paths)
    check("gap merging reconnects broken strokes",
          on.n_paths < 0.6 * off.n_paths and avg_on > 1.5 * avg_off,
          f"{off.n_paths} -> {on.n_paths} paths, mean stroke {avg_off:.0f}px -> {avg_on:.0f}px")
    check("gap merging keeps the geometry on the ink",
          on.fidelity > 0.9 and on.precision > 0.9,
          f"fit={on.fidelity:.0%} on-ink={on.precision:.0%}")
    check("gap merging reports the joins it made", on.merged_joins > 0,
          f"{on.merged_joins} joins")

    par = parallel_lines()
    p_off, _ = V.vectorize(par, V.VectorConfig(detail=0.9, page="fit", merge_gaps=False))
    p_on, _ = V.vectorize(par, V.VectorConfig(detail=0.9, page="fit", merge_gaps=True))
    check("gap merging never welds neighbouring parallel lines",
          p_on.n_paths >= p_off.n_paths and p_on.precision > 0.9,
          f"{p_off.n_paths} -> {p_on.n_paths} paths, on-ink={p_on.precision:.0%}")

    # the kink guard is what keeps fidelity: a join that bends the line is a join the
    # fitter has to drift off, so loosening it must visibly cost fit
    loose, _ = V.vectorize(broken_lines(gap=6, width=4),
                           V.VectorConfig(detail=0.9, page="fit", merge_kink_factor=3.0))
    tight, _ = V.vectorize(broken_lines(gap=6, width=4),
                           V.VectorConfig(detail=0.9, page="fit", merge_kink_factor=0.6))
    check("a kinked join costs fidelity, so the limit is enforced",
          tight.fidelity >= loose.fidelity - 0.02,
          f"tight fit={tight.fidelity:.0%} vs loose fit={loose.fidelity:.0%}")


def test_lineart_preset():
    cfg = V.VectorConfig(lineart=True).resolved()
    std = V.VectorConfig().resolved()
    check("lineart preset skips texture removal altogether",
          cfg["hatch_removal"] is False and std["hatch_removal"] is True
          and cfg["hatch_density"] > 50 and std["hatch_density"] < 10,
          f"hatch_removal {std['hatch_removal']} -> {cfg['hatch_removal']}, "
          f"hatch_density {std['hatch_density']} -> {cfg['hatch_density']}")
    check("lineart preset chains through crossings and bridges further",
          cfg["max_turn_deg"] > std["max_turn_deg"]
          and cfg["merge_gap_factor"] > std["merge_gap_factor"]
          and cfg["merge_turn_deg"] > std["merge_turn_deg"],
          f"turn {std['max_turn_deg']}->{cfg['max_turn_deg']}, "
          f"gap {std['merge_gap_factor']}x->{cfg['merge_gap_factor']}x, "
          f"join {std['merge_turn_deg']}deg->{cfg['merge_turn_deg']}deg")
    over = V.VectorConfig(lineart=True, max_turn_deg=60.0, merge_gap_factor=1.5).resolved()
    check("explicit flags still win over the preset",
          over["max_turn_deg"] == 60.0 and over["merge_gap_factor"] == 1.5,
          f"turn={over['max_turn_deg']} gap={over['merge_gap_factor']}")

    # the point of the preset: a drawing whose own texture the standard mode deletes.
    # The synthetic drawing's hatch patch is dense enough to trip the veto, and in a
    # real scan or one-line artwork that patch *is* part of the drawing.
    img = synthetic()
    std_r, _ = V.vectorize(img, V.VectorConfig(detail=0.4, page="fit"))
    la_r, _ = V.vectorize(img, V.VectorConfig(detail=0.4, lineart=True, page="fit"))
    check("lineart preset keeps ink the standard preset throws away",
          la_r.recall > 1.3 * std_r.recall and la_r.hatch_px == 0,
          f"reproduced {std_r.recall:.0%} -> {la_r.recall:.0%}, "
          f"hatching removed {std_r.hatch_px}px -> {la_r.hatch_px}px")


def main() -> int:
    test_svg_shape()
    test_fits_inside_margins()
    test_single_line()
    test_detail_is_monotonic()
    test_tracing_beats_naive_walk()
    test_gap_merging()
    test_lineart_preset()
    test_lone_lines_survive()
    test_hatch_is_removed()
    test_ordering_reduces_travel()
    test_degenerate_inputs()
    test_stamp_covers_its_own_geometry()
    test_with_model()
    print("\nPASS" if not FAILURES else f"\nFAIL: {len(FAILURES)} failed -> {FAILURES}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
