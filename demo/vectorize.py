#!/usr/bin/env python3
"""Convert an Informative Drawings raster into AxiDraw-ready centerline SVG.

Pipeline
    raster ─▶ ① binarize ─▶ ② despeckle/close ─▶ ③ hatch suppression
           ─▶ ④ skeletonize ─▶ ⑤ graph (endpoints/junction clusters)
           ─▶ ⑥ spur prune + collinear chain-merge ─▶ ⑦ gap join across breaks
           ─▶ ⑧ filters (length/ink) ─▶ ⑨ RDP + line/arc/Bézier fit
           ─▶ ⑩ order (NN + 2-opt) ─▶ ⑪ SVG

The "Detail" control (0 = coarse, 1 = fine) interpolates every threshold at
once, so one slider moves you from "a handful of structural contours" to "keep
the hatching and texture".  Single-line mode chains the surviving strokes into
one never-lift-the-pen path.

``--lineart`` is a preset for input that is *already* a drawing — a scan or a
downloaded one-line artwork — rather than the model's render: the texture veto
would delete the drawing itself, and the length/ink floors would chop it up.

CLI
    python demo/vectorize.py drawing.png -o out.svg --detail 0.35
    python demo/vectorize.py photos/ -o out/ --model --style 2 --single-line
    python demo/vectorize.py scan.png --lineart --detail 1.0   # already line art
    python demo/vectorize.py drawing.png --debug          # stage overlays
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

# AxiDraw reads plain SVG; 1 user unit == 1 mm when width/height carry "mm" and
# the viewBox uses the same numbers, which is what we emit for exact scaling.
PAGES_MM = {
    "A4 portrait": (210.0, 297.0),
    "A4 landscape": (297.0, 210.0),
    "A3 portrait": (297.0, 420.0),
    "A3 landscape": (420.0, 297.0),
    "Letter portrait": (215.9, 279.4),
    "Letter landscape": (279.4, 215.9),
}

# Detail extremes. Everything between is linearly interpolated from `detail`.
#
# Two design notes:
#   * `threshold` is deliberately NOT the detail knob. Binarizing hard is what
#     shreds thin anti-aliased contours into dashes, so it only moves a little.
#     Detail controls what we *keep*, not how we *see*.
#   * All length/area thresholds are quoted for a REF_DIAG reference diagonal
#     and auto-scaled, so "detail 0.2" means the same thing at 256px and 768px.
_COARSE = dict(threshold=135, min_stroke_len=40.0, min_area=60, simplify_eps=2.2,
               hatch_density=1.4, hatch_coherence=0.55, max_ink=0.060)
_FINE = dict(threshold=180, min_stroke_len=2.0, min_area=2, simplify_eps=0.40,
             hatch_density=6.0, hatch_coherence=0.90, max_ink=0.400)
# A preset for input that is *already* a drawing — a scan, a downloaded one-line
# portrait, an AI line rendering — instead of the model's own render. There the ink
# is already one stroke thick, so the texture veto (built to strip shading out of
# generated art) only deletes the drawing, and a high binarisation threshold plus
# floors near zero are what keep a thin anti-aliased contour from shattering.
# `detail` still interpolates between the two ends, so the slider keeps working.
_LINEART_COARSE = dict(threshold=170, min_stroke_len=22.0, min_area=8, simplify_eps=1.20,
                       hatch_density=99.0, hatch_coherence=0.95, max_ink=0.150)
# The fine end stops short of zero floors on purpose: measured on a scan-like line
# drawing, detail=1.0 with a 1.5px floor *lowers* fit (83% against 92% at 0.7), because
# the surviving specks and 3px stubs cannot be fitted without drift. The useful top of
# this range is clean-but-complete, not every-pixel.
_LINEART_FINE = dict(threshold=208, min_stroke_len=4.5, min_area=3, simplify_eps=0.55,
                     hatch_density=99.0, hatch_coherence=0.95, max_ink=0.900)
_KEYS = list(_COARSE)
REF_DIAG = math.hypot(512.0, 512.0)
# thresholds that are lengths (px) or areas (px^2) and must scale with resolution
_LENGTH_KEYS = ("min_stroke_len", "simplify_eps")
_AREA_KEYS = ("min_area",)


@dataclass
class VectorConfig:
    """Everything tunable. ``None`` means "derive from ``detail``"."""

    detail: float = 0.5
    lineart: bool = False          # preset for input that is already line art
    threshold: int | None = None
    min_stroke_len: float | None = None
    min_area: int | None = None
    simplify_eps: float | None = None
    hatch_density: float | None = None   # crowding, in multiples of one lone stroke
    hatch_coherence: float | None = None
    max_ink: float | None = None

    hatch_removal: bool | None = None   # None = on, except in the lineart preset
    close_gaps: bool = True
    prune_spurs: bool = True
    merge_collinear: bool = True
    fit_arcs: bool = True
    max_turn_deg: float | None = None

    # re-join stroke ends that a break in the raster separated (see merge_stroke_gaps).
    # ``None`` means "preset default": line art is thin and full of pen lifts, so it
    # bridges further and forgives more turn than generated art, where a wrong bridge
    # welds two nearby contour lines together.
    merge_gaps: bool = True
    merge_gap_factor: float | None = None   # in multiples of the measured stroke width
    merge_turn_deg: float | None = None     # how far from straight-through a join may be
    merge_kink_factor: float = 0.6          # allowed bend at a join, in stroke widths

    single_line: bool = False
    hide_connectors: bool = False
    order_strokes: bool = True

    page: str = "A4 portrait"
    margin_mm: float = 10.0
    stroke_width_mm: float = 0.35
    pen_speed_mm_s: float = 20.0
    travel_speed_mm_s: float = 33.0

    def resolved(self, shape=None) -> dict:
        t = min(max(float(self.detail), 0.0), 1.0)
        coarse, fine = (_LINEART_COARSE, _LINEART_FINE) if self.lineart else (_COARSE, _FINE)
        out = {}
        for k in _KEYS:
            v = getattr(self, k)
            out[k] = v if v is not None else coarse[k] + (fine[k] - coarse[k]) * t
        out["detail"] = t
        if shape is not None:  # scale geometric thresholds to this image size
            sf = math.hypot(shape[0], shape[1]) / REF_DIAG
            for k in _LENGTH_KEYS:
                out[k] = max(0.6, out[k] * sf)
            for k in _AREA_KEYS:
                out[k] = max(1, int(round(out[k] * sf * sf)))
            out["scale_factor"] = sf
        else:
            out["scale_factor"] = 1.0
        for k in ("close_gaps", "prune_spurs", "merge_collinear",
                  "fit_arcs", "single_line", "hide_connectors", "lineart",
                  "merge_gaps", "merge_kink_factor",
                  "order_strokes", "page", "margin_mm", "stroke_width_mm",
                  "pen_speed_mm_s", "travel_speed_mm_s"):
            out[k] = getattr(self, k)
        # in a scan or a downloaded one-line drawing the "texture" *is* the drawing,
        # so the preset skips the detection pass entirely rather than running it and
        # hoping the thresholds are lax enough
        out["hatch_removal"] = (bool(self.hatch_removal) if self.hatch_removal is not None
                                else not self.lineart)
        # line art crosses its own lines constantly, so it chains through crossings
        # with a looser turn limit and bridges further across pen lifts; measured on a
        # scan-like drawing, 3.0x/40deg cut 382 paths to 326 with fit and on-ink flat.
        out["max_turn_deg"] = (float(self.max_turn_deg) if self.max_turn_deg is not None
                               else (80.0 if self.lineart else 68.0))
        out["merge_gap_factor"] = (float(self.merge_gap_factor)
                                   if self.merge_gap_factor is not None
                                   else (3.0 if self.lineart else 2.0))
        out["merge_turn_deg"] = (float(self.merge_turn_deg) if self.merge_turn_deg is not None
                                 else (40.0 if self.lineart else 35.0))
        return out


@dataclass
class VectorResult:
    svg: str
    strokes: list = field(default_factory=list, repr=False)
    n_paths: int = 0
    n_strokes: int = 0
    ink_px: float = 0.0
    length_px: float = 0.0
    length_mm: float = 0.0
    travel_mm: float = 0.0
    fidelity: float = 0.0     # emitted geometry vs the strokes we chose to keep
    precision: float = 0.0    # fraction of emitted ink that lands on real ink
    retention: float = 0.0    # fraction of the drawing's ink that survived filtering
    recall: float = 0.0       # fraction of the ink you can SEE in the source that came back
    ink_weight_mm: float = 0.0  # the drawing's own stroke weight, in mm, for a faithful preview
    hatch_px: int = 0
    merged_joins: int = 0       # gap joins made by merge_stroke_gaps
    joins_saved: int = 0        # paths that ceased to exist because of those joins
    stroke_w_px: float = 0.0
    page_mm: tuple = (0.0, 0.0)
    scale_mm_per_px: float = 0.0
    est_minutes: float = 0.0
    single_line: bool = False
    params: dict = field(default_factory=dict)

    def summary(self) -> str:
        mode = "single continuous line" if self.single_line else f"{self.n_paths} stroke paths"
        return (
            f"{mode} from {self.n_strokes} strokes · detail={self.params['detail']:.2f} · "
            f"ink={self.ink_px:.1f}% · hatching removed={self.hatch_px}px · "
            f"gap joins={self.merged_joins} · "
            f"stroke~{self.stroke_w_px:.1f}px · fit={self.fidelity:.0%} on-ink={self.precision:.0%} "
            f"kept={self.retention:.0%} of ink · reproduced={self.recall:.0%} of visible ink · "
            f"path {self.length_mm:.0f}mm + travel {self.travel_mm:.0f}mm · "
            f"~{self.est_minutes:.1f} min on {self.page_mm[0]:.0f}×{self.page_mm[1]:.0f}mm"
        )


# ---------------------------------------------------------------- stage 1-2
def mask_from_image(image: Image.Image, threshold: int) -> np.ndarray:
    """Binarize to a boolean ink mask, auto-correcting inverted (white-on-black) input."""
    arr = np.asarray(image.convert("L"), dtype=np.uint8)
    mask = arr < int(threshold)
    if mask.mean() > 0.5:  # ink dominates -> the drawing is inverted
        mask = ~mask
    return mask


def _median_thickness(mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    return float(np.median(2.0 * ndimage.distance_transform_edt(mask)[mask]))


def clean_mask(mask: np.ndarray, min_area: int, close_gaps: bool) -> np.ndarray:
    """Drop specks, then optionally bridge 1px breaks — but only if it is safe.

    Closing is what reconnects a contour that anti-aliasing broke into dashes, yet
    on dense hatching it glues neighbouring strokes into one solid mass, which
    destroys both the crowding signal and the stroke-width estimate. So the closed
    mask is kept only when it neither thickens the typical stroke nor adds much ink;
    otherwise the original mask is returned untouched.
    """
    if min_area > 1 and mask.any():
        labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        if n:
            sizes = np.bincount(labels.ravel())
            keep = np.concatenate(([False], sizes[1:] >= min_area))
            mask = keep[labels]

    if close_gaps and mask.any():
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        closed = ndimage.binary_closing(mask, structure=cross, iterations=1)
        t0 = _median_thickness(mask)
        if (closed.any()
                and _median_thickness(closed) <= 1.6 * max(1.0, t0)
                and closed.mean() <= 1.9 * max(1e-9, mask.mean())):
            mask = closed
    return mask


# ---------------------------------------------------------------- stage 3
def detect_hatching(mask: np.ndarray, factor: float, coherence_thr: float,
                    window: int | None = None) -> np.ndarray:
    """Flag hatching / shading texture, without eating the drawing's own lines.

    The naive rule "dense and parallel" is wrong: a lone straight contour is dense
    along its own length and perfectly parallel, so it gets deleted too. The signal
    that actually separates texture from line is *crowding beyond one stroke* — in a
    hatched area there is other ink packed where a single stroke could not be.

    Three conditions, all needed:
      crowded   local ink density exceeds `factor` x what a single stroke of this
                thickness could produce in the same window (density baseline is
                thickness / window, measured from the distance transform)
      pattern   either a dominant orientation (one-way hatching) or a genuinely
                heavy mass (cross-hatching, which has no single orientation)
      thin      the pixel is not bolder than the median stroke, because in these
                drawings the structural contour is the heavier ink and must survive
    """
    h, w = mask.shape
    if window is None:
        window = max(7, int(round(0.055 * min(h, w))))
    window |= 1

    ink = mask.astype(np.float32)
    density = ndimage.uniform_filter(ink, size=window, mode="constant")

    dt = ndimage.distance_transform_edt(mask)
    thickness = float(np.median(2.0 * dt[mask])) if mask.any() else 1.0
    baseline = min(0.9, max(0.02, thickness / window))  # density of one lone stroke

    gy, gx = np.gradient(ink)
    j11 = ndimage.uniform_filter(gx * gx, size=window, mode="constant")
    j22 = ndimage.uniform_filter(gy * gy, size=window, mode="constant")
    j12 = ndimage.uniform_filter(gx * gy, size=window, mode="constant")
    coherence = np.hypot(j11 - j22, 2.0 * j12) / (j11 + j22 + 1e-6)

    crowded = density > factor * baseline
    patterned = (coherence > coherence_thr) | (density > 1.8 * baseline)
    thin = dt <= max(1.2, 0.8 * thickness)
    return mask & crowded & patterned & thin


# ---------------------------------------------------------------- stage 4-6
_SHIFTS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _adjacency(skel: np.ndarray) -> tuple[dict, dict]:
    """8-neighbour adjacency and degree maps for a boolean skeleton."""
    h, w = skel.shape
    padded = np.pad(skel, 1)
    nbrs: dict[tuple[int, int], set] = {}
    degree = {}
    for dy, dx in _SHIFTS:
        a = padded[1:h + 1, 1:w + 1]
        b = padded[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
        both = a & b
        rows, cols = np.nonzero(both)
        for r, c in zip(rows.tolist(), cols.tolist()):
            p = (r, c)
            q = (r + dy, c + dx)
            nbrs.setdefault(p, set()).add(q)
            degree[p] = degree.get(p, 0) + 1
    return nbrs, degree


def _norm(v):
    m = math.hypot(v[0], v[1])
    return None if m < 1e-9 else (v[0] / m, v[1] / m)


def _cos(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _polyline_len(pts):
    if len(pts) < 2:
        return 0.0
    a = np.asarray(pts, dtype=np.float64)
    d = np.diff(a, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def extract_strokes(mask: np.ndarray, cfg: dict) -> tuple[list, np.ndarray, float]:
    """Skeletonize and walk it into pixel polylines in (x, y) order."""
    from skimage.morphology import skeletonize

    skel = skeletonize(mask)
    if not skel.any():
        return [], skel, 1.0

    dt = ndimage.distance_transform_edt(mask)
    half_w = float(np.median(dt[skel])) or 0.5
    stroke_w = max(1.0, 2.0 * half_w)

    nbrs, kinds, edges = {}, {}, []
    for _ in range(4):
        nbrs, degree = _adjacency(skel)
        if not nbrs:
            return [], skel, stroke_w
        kinds = {p: ("E" if d == 1 else "J" if d >= 3 else "R") for p, d in degree.items()}
        edges = _walk(nbrs, kinds)
        spur_thr = max(3.0, stroke_w)
        # a spur is junction->endpoint; genuine short strokes run endpoint->endpoint
        victims = [e for e in edges
                   if {kinds.get(e["n0"]), kinds.get(e["n1"])} == {"J", "E"}
                   and _polyline_len(e["pts"]) < spur_thr]
        if not (cfg["prune_spurs"] and victims):
            break
        for e in victims:
            for r, c in e["pts"][1:-1]:
                skel[r, c] = False
        if not skel.any():
            return [], skel, stroke_w

    node_of, centroid = _node_map(skel, kinds, stroke_w)
    if cfg["merge_collinear"]:
        strokes_px = _trace(edges, node_of, cfg["max_turn_deg"])
    else:
        strokes_px = [{"pts": list(e["pts"]), "closed": bool(e.get("closed", False))} for e in edges]

    # Junction snapping: an end that meets a junction cluster is replaced by that
    # cluster's centroid, so an H's three strokes genuinely share one point.
    snap = {p: centroid[nid] for p, nid in node_of.items() if nid in centroid}
    for s in strokes_px:
        for idx in (0, -1):
            node = snap.get(tuple(s["pts"][idx]))
            if node is not None:
                s["pts"][idx] = node

    strokes = [{"pts": [(float(c), float(r)) for r, c in s["pts"]], "closed": s["closed"]}
               for s in strokes_px if _polyline_len(s["pts"]) > 0]
    return strokes, skel, stroke_w


def _node_map(skel, kinds, stroke_w=2.0):
    """Label junction pixels into nodes, unioning clusters that a few pixels apart.

    Thin anti-aliased lines throw spurious 3-way pixels around a real crossing, and
    sharp corners often thin into *two* fake junctions. Cluster radius scales with
    stroke width so a crossing collapses to a single node — otherwise every crossing
    shatters the contour running through it.

    Returns ``(node_of, centroid)``: pixel -> node id, and node id -> (row, col).
    Endpoints get their own singleton node id.
    """
    jn = np.zeros_like(skel, dtype=bool)
    for p, k in kinds.items():
        if k == "J":
            jn[p] = True
    node_of, centroid, next_id = {}, {}, 0

    if jn.any():
        labels, n = ndimage.label(jn, structure=np.ones((3, 3), dtype=bool))
        cents = ndimage.center_of_mass(jn, labels, index=np.arange(1, n + 1))
        cents = [(float(r), float(c)) for r, c in cents]  # (row, col)
        link = max(2.6, 1.8 * stroke_w)

        parent = list(range(n + 1))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(1, n + 1):
            for j in range(i + 1, n + 1):
                if math.hypot(cents[i - 1][0] - cents[j - 1][0],
                              cents[i - 1][1] - cents[j - 1][1]) <= link:
                    parent[find(i)] = find(j)

        groups: dict[int, list[int]] = {}
        for i in range(1, n + 1):
            groups.setdefault(find(i), []).append(i)
        root_to_node = {}
        for members in groups.values():
            node = next_id
            next_id += 1
            for m in members:
                root_to_node[m] = node
            centroid[node] = (float(np.mean([cents[m - 1][0] for m in members])),
                              float(np.mean([cents[m - 1][1] for m in members])))
        for p in zip(*np.nonzero(jn)):
            node_of[p] = root_to_node[labels[p]]

    for p, k in kinds.items():
        if k == "E" and p not in node_of:
            node_of[p] = next_id
            centroid[next_id] = (float(p[0]), float(p[1]))
            next_id += 1
    return node_of, centroid


def _trace(edges, node_of, max_turn_deg=68.0):
    """Group skeleton fragments into pen strokes by *directional continuity*.

    This is the step that separates the hand-drawn line from the hatching. A hatch
    mesh makes every crossing a junction, so a naive walk shatters a long contour
    into 1px fragments. Instead we trace greedily longest-first and, at each
    junction, keep going in the straightest available direction; a contour that
    runs through dense cross-hatching stays one stroke, while the hatch segments
    (short, and only joinable by sharp turns) stay short and get filtered later.

    Convention: a path item is ``(edge_id, rev)``; ``rev=False`` traverses the
    fragment in stored point order, ``rev=True`` in reverse. Every fragment is
    consumed by exactly one stroke, so nothing is drawn twice.
    """
    if not edges:
        return []
    cos_limit = math.cos(math.radians(max_turn_deg))

    def geom(eid, rev):
        """(head pixel, tail pixel, travel direction entering head, leaving tail)."""
        pts = edges[eid]["pts"]
        k = min(4, max(1, len(pts) - 1))
        if not rev:
            head, tail = pts[0], pts[-1]
            d_in = _norm((head[0] - pts[min(k, len(pts) - 1)][0],
                          head[1] - pts[min(k, len(pts) - 1)][1]))
            d_out = _norm((tail[0] - pts[max(0, len(pts) - 1 - k)][0],
                           tail[1] - pts[max(0, len(pts) - 1 - k)][1]))
        else:
            head, tail = pts[-1], pts[0]
            d_in = _norm((head[0] - pts[max(0, len(pts) - 1 - k)][0],
                          head[1] - pts[max(0, len(pts) - 1 - k)][1]))
            d_out = _norm((tail[0] - pts[min(k, len(pts) - 1)][0],
                           tail[1] - pts[min(k, len(pts) - 1)][1]))
        return head, tail, d_in, d_out

    at_node: dict = {}
    for i in range(len(edges)):
        head, tail, _, _ = geom(i, False)
        at_node.setdefault(node_of.get(tuple(head)), []).append((i, "head"))
        at_node.setdefault(node_of.get(tuple(tail)), []).append((i, "tail"))

    used = [False] * len(edges)

    def pick(node, from_dir, want, skip):
        """Best unused fragment at `node` whose travel direction continues `from_dir`.

        ``want="head"`` picks a fragment to append (we enter it through its head, so
        the direction that must match is its own travel direction *at* the junction,
        ``d_in``). ``want="tail"`` picks one to prepend (it arrives at its tail, so
        the matching direction is ``d_out``). A fragment registered as ``"head"`` at
        this node is traversed forward; one registered as ``"tail"`` is reversed.
        """
        if from_dir is None:
            return None
        best, best_score = None, cos_limit
        for j, side in at_node.get(node, ()):
            if used[j] or j == skip:
                continue
            for rev in (False, True):
                head, tail, d_in, d_out = geom(j, rev)
                if want == "head":
                    if (side == "head") != (not rev):
                        continue
                    cand_dir = d_in
                else:
                    if (side == "head") != rev:
                        continue
                    cand_dir = d_out
                if cand_dir is None:
                    continue
                score = from_dir[0] * cand_dir[0] + from_dir[1] * cand_dir[1]
                if score > best_score:
                    best, best_score = (j, rev), score
        return best

    out = []
    order = sorted(range(len(edges)), key=lambda i: -_polyline_len(edges[i]["pts"]))
    for seed in order:
        if used[seed]:
            continue
        used[seed] = True
        path = [(seed, False)]

        while True:  # grow forwards off the tail
            i, rev = path[-1]
            _, tail, _, d_out = geom(i, rev)
            nxt = pick(node_of.get(tuple(tail)), d_out, "head", i)
            if nxt is None:
                break
            used[nxt[0]] = True
            path.append(nxt)

        while True:  # grow backwards off the head
            i, rev = path[0]
            head, _, d_in, _ = geom(i, rev)
            nxt = pick(node_of.get(tuple(head)), d_in, "tail", i)
            if nxt is None:
                break
            used[nxt[0]] = True
            path.insert(0, nxt)

        pts = []
        for eid, rev in path:
            chunk = edges[eid]["pts"] if not rev else edges[eid]["pts"][::-1]
            pts += chunk if not pts else chunk[1:]
        if len(pts) < 2:
            continue
        closed = (len(pts) > 6 and abs(pts[0][0] - pts[-1][0]) <= 1
                  and abs(pts[0][1] - pts[-1][1]) <= 1)
        out.append({"pts": pts, "closed": bool(closed)})
    return out


def _walk(nbrs, kinds):
    """Walk the skeleton into edges between nodes, plus any leftover cycles.

    Pixels that yield nothing traversable are marked dead rather than deleted, so
    neighbour lists of adjacent pixels stay valid.
    """
    edges = []
    seen_edges = set()
    dead = set()

    def step_from(start):
        for nb in sorted(nbrs.get(start, ())):
            key = frozenset((start, nb))
            if key in seen_edges:
                continue
            seen_edges.add(key)
            pts = [start, nb]
            prev, cur = start, nb
            while True:
                if kinds.get(cur, "R") in ("E", "J"):
                    break
                nxts = [q for q in nbrs.get(cur, ())
                        if q != prev and q not in dead and frozenset((cur, q)) not in seen_edges]
                if not nxts:
                    break
                nxt = sorted(nxts)[0]
                seen_edges.add(frozenset((cur, nxt)))
                pts.append(nxt)
                prev, cur = cur, nxt
            edges.append({"pts": pts, "n0": pts[0], "n1": pts[-1],
                          "closed": pts[0] == pts[-1]})

    for s in sorted(p for p in nbrs if kinds.get(p) in ("E", "J")):
        step_from(s)

    # anything unvisited is a pure cycle (a closed ring, e.g. an eye or a wheel)
    while True:
        rest = [p for p in nbrs if p not in dead
                and any(q not in dead and frozenset((p, q)) not in seen_edges for q in nbrs[p])]
        if not rest:
            break
        start = sorted(rest)[0]
        before = len(seen_edges)
        pts = [start]
        prev, cur = None, start
        while True:
            nxts = [q for q in nbrs.get(cur, ())
                    if q != prev and q not in dead and frozenset((cur, q)) not in seen_edges]
            if not nxts:
                break
            nxt = sorted(nxts)[0]
            seen_edges.add(frozenset((cur, nxt)))
            prev, cur = cur, nxt
            pts.append(cur)
            if cur == start:
                break
        if len(pts) > 3:
            edges.append({"pts": pts, "n0": pts[0], "n1": pts[-1], "closed": True})
        if len(seen_edges) == before:  # consumed nothing -> guarantee progress
            dead.add(start)
    return edges


# ---------------------------------------------------------------- stage 6.5
def _end_tangent(pts, end, k=6):
    """Unit vector pointing *out of* a polyline at `end` (0 = first point, -1 = last).

    Measured over the last `k` pixels rather than the single final step, because a
    skeleton's last step is one pixel long and its direction is mostly staircase
    noise.
    """
    if len(pts) < 2:
        return None
    k = max(2, min(k, len(pts) - 1))
    if end == 0:
        a, b = pts[0], pts[min(k, len(pts) - 1)]
    else:
        a, b = pts[-1], pts[max(0, len(pts) - 1 - k)]
    return _norm((a[0] - b[0], a[1] - b[1]))


def _bridge(p, q):
    """Fill the pixel gap between two joined ends so the fit sees one polyline."""
    n = int(round(math.hypot(q[0] - p[0], q[1] - p[1])))
    if n < 2:
        return []
    u = np.linspace(0.0, 1.0, n + 1)[1:-1]
    return [(float(p[0] + (q[0] - p[0]) * t), float(p[1] + (q[1] - p[1]) * t)) for t in u]


_OTHER = {0: -1, -1: 0}


def _join_candidates(strokes, cos_limit, gap, crowded=None, kink_limit=1.2):
    """Scored candidate joins between stroke ends: (score, i, end_i, j, end_j).

    Two filters, and the second is the one that matters. Distance alone would weld
    every nearby line together — in a hand drawing, features sit a few pixels apart
    constantly. What makes a join a *continuation* rather than a leap onto the
    neighbouring line is that the two ends point at each other: for a stroke running
    straight through the gap the outward tangents are anti-parallel, whereas two
    parallel strokes have tangents pointing the same way and are rejected.
    """
    ends = []
    for i, s in enumerate(strokes):
        if s.get("closed") or len(s["pts"]) < 2:
            continue
        if crowded is not None and crowded(i):
            continue
        for end in (0, -1):
            t = _end_tangent(s["pts"], end)
            if t is None:
                continue
            x, y = s["pts"][0] if end == 0 else s["pts"][-1]
            ends.append((float(x), float(y), t[0], t[1], i, end))

    cell = max(1.0, gap)
    grid: dict[tuple[int, int], list[int]] = {}
    for k, e in enumerate(ends):
        grid.setdefault((int(e[0] // cell), int(e[1] // cell)), []).append(k)

    cand, seen = [], set()
    for k, (x, y, ax, ay, i, ei) in enumerate(ends):
        cx, cy = int(x // cell), int(y // cell)
        for gy in (cy - 1, cy, cy + 1):
            for gx in (cx - 1, cx, cx + 1):
                for m in grid.get((gx, gy), ()):
                    if m <= k:
                        continue
                    x2, y2, bx, by, j, ej = ends[m]
                    if i == j:
                        continue
                    d = math.hypot(x2 - x, y2 - y)
                    if d > gap:
                        continue
                    straight = -(ax * bx + ay * by)   # 1.0 = perfectly straight through
                    if straight < cos_limit:
                        continue
                    if d > 0.5:
                        # the bridge itself must run *along* the strokes, not sideways
                        # across them: matching tangents alone still welds two steep
                        # neighbouring marks into a zig-zag, because each hop looks
                        # straight at its own end while the jump is lateral.
                        ux, uy = (x2 - x) / d, (y2 - y) / d
                        axn, ayn = _norm((ax - bx, ay - by)) or (0.0, 0.0)
                        along = abs(ux * axn + uy * ayn)
                        if along < cos_limit:
                            continue
                        straight = 0.5 * (straight + along)
                    if _kink_deviation(strokes[i]["pts"], ei, strokes[j]["pts"], ej) > kink_limit:
                        continue
                    key = (i, ei, j, ej) if i < j else (j, ej, i, ei)
                    if key in seen:
                        continue
                    seen.add(key)
                    cand.append((d / gap + (1.0 - straight), i, ei, j, ej))
    return cand


def _kink_deviation(pts_a, end_a, pts_b, end_b, k=8):
    """How far the two ends bend off a straight line through the join, in pixels.

    Each end is required to lie on one straight line together with its own
    neighbourhood: take the last `k` pixels of each fragment, stretch a line between
    the two far points, and measure the worst perpendicular offset. A genuine break in
    one drawn stroke scores about a pixel; a wrong pairing at a crossing — two marks
    that merely meet at the same snapped centroid, or meet at 20 degrees — scores
    several. This is the check that keeps the join list honest, because the tangent
    test alone cannot see a kink that both sides share.
    """
    ka = max(2, min(k, len(pts_a) - 1))
    kb = max(2, min(k, len(pts_b) - 1))
    wa = pts_a[:ka] if end_a == 0 else pts_a[-ka:][::-1]   # walk outwards from the join
    wb = pts_b[:kb] if end_b == 0 else pts_b[-kb:][::-1]
    p0, p1 = wa[-1], wb[-1]                                # the two far points
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 1e-9:
        return 0.0
    worst = 0.0
    for w in (wa, wb):
        for x, y in w:
            worst = max(worst, abs((x - p0[0]) * dy - (y - p0[1]) * dx) / L)
    return worst


def _chain(i, end, strokes, links, consumed):
    """Points of the chain that starts at stroke `i`, entered at `end`.

    Also returns the *pins*: the midpoints of the bridges that were drawn across
    gaps. A join is a real corner in the polyline — the pen changes direction there
    — and the fitter needs to know, or it splines straight across it and loses the
    ink on both sides.
    """
    pts: list = []
    pins: list = []
    walked = set()
    while True:
        if (i, end) in walked:
            break
        walked.add((i, end))
        s = strokes[i]["pts"]
        chunk = list(s) if end == 0 else list(reversed(s))
        if pts:
            gap = _bridge(pts[-1], chunk[0])
            # always pin the join, even when the gap was too small to need fill-in
            # points: the kink is there either way, and an unmarked kink is what the
            # fitter happily splines across.
            pins.append(((pts[-1][0] + chunk[0][0]) / 2.0,
                         (pts[-1][1] + chunk[0][1]) / 2.0))
            pts += gap
        pts += chunk if not pts else chunk[1:]
        consumed.add((i, end))
        consumed.add((i, _OTHER[end]))
        nxt = links.get((i, _OTHER[end]))
        if nxt is None:
            break
        i, end = nxt
    return pts, pins


def merge_stroke_gaps(strokes, cfg, stroke_w, passes=4, density=None, baseline=1.0):
    """Re-join strokes that a break in the *raster* — or a crossing — split in two.

    Tracing stops where the ink stops, so a two-pixel anti-aliased gap or a pen lift
    turns one drawn stroke into two paths; and because every end that meets a
    crossing is snapped to that crossing's centroid, two fragments of one contour can
    end up *exactly* coincident and still be separate paths, which is the confetti
    that makes traced line art read as broken. Each pass joins the best-scoring pairs
    of ends (each end is allowed one join, so a stroke can gain at most one neighbour
    per side) and repeats, because every join creates new ends that can join further.

    Texture is left out of it when ``density`` is given: a fragment sitting well
    inside a hatched region is not a broken stroke, it is a hatch mark, and welding
    hatching into chains braids it into a zig-zag that the fitter then cannot follow
    without drift. A contour merely *crossing* a hatch patch still merges, because the
    test is on the fragment's own average crowding, generously allowed.

    Returns ``(strokes, n_joins)``.
    """
    if not strokes or not cfg.get("merge_gaps", True):
        return strokes, 0
    gap = max(2.0, float(cfg["merge_gap_factor"]) * max(1.0, float(stroke_w)))
    cos_limit = math.cos(math.radians(max(1.0, min(89.0, float(cfg["merge_turn_deg"])))))
    # a join may not bend the line more than a fraction of a stroke width
    kink_limit = max(1.0, float(cfg.get("merge_kink_factor", 0.45)) * max(1.0, float(stroke_w)))

    crowded = None
    if density is not None and cfg.get("hatch_removal", True):
        cache: dict[int, bool] = {}
        # the same threshold the texture veto uses: a fragment the veto is going to
        # delete should never be welded into a chain, because chaining is exactly how
        # it escapes the veto (its average crowding gets diluted by clean neighbours)
        limit = max(0.05, float(cfg["hatch_density"])) * max(1e-6, baseline)

        def crowded(i, _c=cache):
            if i not in _c:
                _c[i] = _stroke_busyness(strokes[i]["pts"], density) > limit
            return _c[i]

    total = 0
    for _ in range(passes):
        cand = _join_candidates(strokes, cos_limit, gap, crowded, kink_limit)
        if not cand:
            break
        cand.sort()
        links, taken = {}, set()
        for _score, i, ei, j, ej in cand:
            if (i, ei) in taken or (j, ej) in taken:
                continue
            taken.add((i, ei))
            taken.add((j, ej))
            links[(i, ei)] = (j, ej)
            links[(j, ej)] = (i, ei)
        if not links:
            break

        consumed, out = set(), []
        for i, s in enumerate(strokes):
            if (i, 0) in consumed and (i, -1) in consumed:
                continue
            # start from a free end so the chain is laid down in draw order;
            # a fully linked stroke is a ring, and either end will do
            start = 0 if (i, 0) not in links else (-1 if (i, -1) not in links else 0)
            pts, pins = _chain(i, start, strokes, links, consumed)
            if len(pts) < 2:
                continue
            slack = max(1.5, 0.6 * stroke_w)
            ring = (len(pts) > 8 and abs(pts[0][0] - pts[-1][0]) <= slack
                    and abs(pts[0][1] - pts[-1][1]) <= slack)
            out.append({"pts": pts, "closed": bool(s.get("closed")) or ring, "pins": pins})
        strokes, total_joined = out, len(links) // 2
        total += total_joined
        if not total_joined:
            break
    return strokes, total


# ---------------------------------------------------------------- stage 7
def _stroke_busyness(pts, density) -> float:
    """Mean local ink density sampled along a stroke — its crowding, not its own ink."""
    if len(pts) < 2:
        return 0.0
    a = np.asarray(pts, dtype=np.float64)
    d = np.diff(a, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    total = float(seg.sum())
    if total <= 0:
        return 0.0
    n = max(2, int(total / 2.0))
    # t is an ARC LENGTH in [0, total], matching `cum`; normalising it to [0,1] here
    # would clamp every sample into the first segment of the stroke.
    t = np.linspace(0.0, total, n)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    xs = np.clip(np.interp(t, cum, a[:, 0]), 0, density.shape[1] - 1).astype(int)
    ys = np.clip(np.interp(t, cum, a[:, 1]), 0, density.shape[0] - 1).astype(int)
    return float(density[ys, xs].mean())


def _poly_area(pts) -> float:
    """Absolute polygon area by the shoelace formula (for rejecting blob rings)."""
    if len(pts) < 3:
        return 0.0
    a = np.asarray(pts, dtype=np.float64)
    x, y = a[:, 0], a[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def filter_strokes(strokes, density, cfg, stroke_w, baseline):
    """Detail control lives here: length floor, blob veto, texture veto, ink budget.

    ``baseline`` is the density a single lone stroke produces inside the density
    window, so the texture veto asks *how many strokes thick* the neighbourhood is
    rather than comparing against a magic constant — which is why one Detail slider
    behaves the same at any resolution or drawing density.
    """
    h, w = density.shape
    ink_area_budget = max(1.0, cfg["max_ink"] * h * w / max(0.6, stroke_w))

    kept = []
    for s in strokes:
        length = _polyline_len(s["pts"])
        if length < cfg["min_stroke_len"]:
            continue
        if s.get("closed"):
            # Anti-aliasing noise makes little closed rings; a real closed shape
            # (eye, wheel, outline) encloses far more than a stroke width squared.
            if _poly_area(s["pts"]) < max(12.0, (2.5 * stroke_w) ** 2):
                continue
        crowded = _stroke_busyness(s["pts"], density) / max(1e-6, baseline)
        if cfg["hatch_removal"] and crowded > cfg["hatch_density"] and not s["closed"]:
            continue  # this stroke lives inside a texture region
        s["len"] = length
        s["busy"] = crowded
        s["score"] = length * (1.0 + 0.75 * max(
            0.0, 1.0 - crowded / max(1e-6, cfg["hatch_density"])))
        kept.append(s)

    kept.sort(key=lambda s: -s["score"])  # long + uncluttered first
    total, trimmed = 0.0, []
    for s in kept:
        if total + s["len"] > ink_area_budget and trimmed:
            continue
        total += s["len"]
        trimmed.append(s)
    return trimmed, total


# ---------------------------------------------------------------- stage 8
def _smooth(pts, closed, window=3, iterations=1):
    """Box-filter the skeleton staircase wobble; open-path endpoints stay pinned."""
    if len(pts) < 3:
        return list(pts)
    a = np.asarray(pts, dtype=np.float64)
    half = window // 2
    for _ in range(iterations):
        if closed:
            pad = np.vstack([a[-half:], a, a[:half]])
        else:
            pad = np.vstack([np.repeat(a[:1], half, axis=0), a, np.repeat(a[-1:], half, axis=0)])
        kern = np.ones(window) / window
        out = np.stack([np.convolve(pad[:, i], kern, mode="valid") for i in (0, 1)], axis=1)
        if not closed:
            out[0], out[-1] = a[0], a[-1]
        a = out
    return [(float(x), float(y)) for x, y in a]


def _cross2(a, b):
    """2D cross product (numpy 2.x removed np.cross for 2-vectors)."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _rdp(pts, eps):
    """Ramer-Douglas-Peucker vertex reduction."""
    if len(pts) < 3:
        return list(range(len(pts)))
    a = np.asarray(pts, dtype=np.float64)
    keep = np.zeros(len(a), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(a) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        p0, p1 = a[i], a[j]
        d = p1 - p0
        L = math.hypot(*d)
        if L < 1e-9:
            dist = np.hypot(a[i + 1:j, 0] - p0[0], a[i + 1:j, 1] - p0[1])
        else:
            dist = np.abs(_cross2(np.broadcast_to(d, a[i + 1:j].shape), a[i + 1:j] - p0)) / L
        k = int(np.argmax(dist)) if len(dist) else 0
        if len(dist) and dist[k] > eps:
            keep[i + 1 + k] = True
            stack.append((i, i + 1 + k))
            stack.append((i + 1 + k, j))
    return np.nonzero(keep)[0].tolist()


def _fit_circle(pts):
    """Kasa algebraic least-squares circle; returns (cx, cy, r, residual)."""
    a = np.asarray(pts, dtype=np.float64)
    x, y = a[:, 0], a[:, 1]
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r = math.sqrt(max(1e-9, sol[2] + cx * cx + cy * cy))
    resid = float(np.median(np.abs(np.hypot(x - cx, y - cy) - r)))
    return cx, cy, r, resid


def _bezier_chain(pts):
    """Hermite/Catmull-Rom cubic through points with chord-proportional handles.

    Handle length is clamped to 0.4x the adjacent chord, which is what stops
    uniform Catmull-Rom from throwing wild control points across RDP's unevenly
    spaced vertices.
    """
    n = len(pts)
    if n < 2:
        return []
    a = np.asarray(pts, dtype=np.float64)
    dxy = np.diff(a, axis=0)
    chord = np.hypot(dxy[:, 0], dxy[:, 1])
    tan = []
    for i in range(n):
        if i == 0:
            v = a[1] - a[0]
        elif i == n - 1:
            v = a[-1] - a[-2]
        else:
            v = (a[i + 1] - a[i - 1]) / 2.0
        m = math.hypot(*v)
        if m < 1e-9:
            tan.append((0.0, 0.0))
            continue
        limit = 0.4 * min(chord[max(0, i - 1)], chord[min(n - 2, i)])
        s = min(m, limit) / m if n > 2 else min(m, 0.4 * chord[0]) / m
        tan.append((v[0] * s, v[1] * s))
    ops = []
    for i in range(n - 1):
        p0, p1 = a[i], a[i + 1]
        c1 = p0 + np.asarray(tan[i])
        c2 = p1 - np.asarray(tan[i + 1])
        ops.append(("C", (float(c1[0]), float(c1[1]), float(c2[0]), float(c2[1]),
                          float(p1[0]), float(p1[1]))))
    return ops


def _chord_deviation(pts):
    a = np.asarray(pts, dtype=np.float64)
    if len(a) < 3:
        return 0.0
    d = a[-1] - a[0]
    L = math.hypot(*d)
    if L < 1e-9:
        return float(np.hypot(a[:, 0] - a[0][0], a[:, 1] - a[0][1]).max())
    return float(np.abs(_cross2(np.broadcast_to(d, a.shape), a - a[0]) / L).max())


def fit_stroke(stroke, cfg) -> list:
    """Pixel polyline -> drawing ops [('M'|'L'|'C', coords), ...]."""
    pts = stroke["pts"]
    closed = stroke.get("closed", False)
    pts = _smooth(pts, closed)
    if len(pts) < 2:
        return []

    if closed and cfg["fit_arcs"] and len(pts) > 8:
        f = _fit_circle(pts)
        if f and f[3] <= 1.5 and f[2] >= 3.0:
            cx, cy, r, _ = f
            k = 4.0 / 3.0 * (math.sqrt(2) - 1.0) * r
            ring = [(cx + r, cy), (cx, cy + r), (cx - r, cy), (cx, cy - r)]
            ops = [("M", (ring[0][0], ring[0][1]))]
            handles = [(k, 0), (0, k), (-k, 0), (0, -k)]
            for i in range(4):
                p0 = ring[i]
                p1 = ring[(i + 1) % 4]
                h0 = handles[i]
                h1 = (-handles[(i + 3) % 4][0], -handles[(i + 3) % 4][1])
                ops.append(("C", (p0[0] + h0[0], p0[1] + h0[1],
                                  p1[0] + h1[0], p1[1] + h1[1], p1[0], p1[1])))
            ops.append(("Z", ()))
            return ops

    verts = _rdp(pts, cfg["simplify_eps"])
    if len(verts) < 2:
        return []
    v = [pts[i] for i in verts]

    ops = [("M", (v[0][0], v[0][1]))]
    # split at true corners, and at the bridges that gap-merging drew: a join is a
    # kink in the polyline, and splining across it drops the ink on both sides
    splits = set()
    for i in range(1, len(v) - 1):
        a, b, c = v[i - 1], v[i], v[i + 1]
        u, w = _norm((b[0] - a[0], b[1] - a[1])), _norm((c[0] - b[0], c[1] - b[1]))
        if u and w and _cos(u, w) < math.cos(math.radians(50.0)):
            splits.add(i)
    for px, py in stroke.get("pins") or ():
        k = min(range(len(v)), key=lambda j: (v[j][0] - px) ** 2 + (v[j][1] - py) ** 2)
        if math.hypot(v[k][0] - px, v[k][1] - py) <= max(2.0, 2.0 * cfg["simplify_eps"]):
            splits.add(k)
    runs, start = [], 0
    for i in sorted(splits):
        if i <= start:
            continue
        runs.append(v[start:i + 1])
        start = i
    runs.append(v[start:])

    for run in runs:
        if len(run) < 2:
            continue
        if _chord_deviation(run) <= max(1.2, cfg["simplify_eps"] * 0.9):
            ops.append(("L", (run[-1][0], run[-1][1])))
        else:
            ops.extend(_bezier_chain(run))
    if closed:
        ops.append(("Z", ()))
    return ops


# ---------------------------------------------------------------- stage 9
def _endpoints(stroke):
    return stroke["pts"][0], stroke["pts"][-1]


def order_strokes(strokes, max_two_opt=600, passes=8):
    """Nearest-neighbour seed + 2-opt with stroke reversal: minimises pen-up travel.

    Cost uses only the junction between consecutive strokes, and reversal is free
    (a stroke plots the same either way), which is the classic open-TSP used to
    cut AxiDraw pen-up moves.
    """
    n = len(strokes)
    if n < 2:
        return [(i, False) for i in range(n)], 0.0

    ends = np.asarray([[_endpoints(s)[0], _endpoints(s)[1]] for s in strokes], dtype=np.float64)
    starts, tails = ends[:, 0, :], ends[:, 1, :]

    def head(i, rev):
        return tails[i] if rev else starts[i]

    def tail(i, rev):
        return starts[i] if rev else tails[i]

    def d(a, b):
        return float(math.hypot(a[0] - b[0], a[1] - b[1]))

    remaining = set(range(n))
    i0 = int(np.argmin(starts[:, 1] + starts[:, 0]))
    remaining.discard(i0)
    seq = [(i0, False)]
    while remaining:
        cur = tail(*seq[-1])
        js = np.fromiter(remaining, dtype=int)
        ds = np.hypot(starts[js, 0] - cur[0], starts[js, 1] - cur[1])
        de = np.hypot(tails[js, 0] - cur[0], tails[js, 1] - cur[1])
        k = int(np.argmin(np.minimum(ds, de)))
        seq.append((int(js[k]), bool(de[k] < ds[k])))
        remaining.discard(int(js[k]))

    def travel(sq):
        total = 0.0
        for k in range(len(sq) - 1):
            total += d(tail(*sq[k]), head(*sq[k + 1]))
        return total

    if n > max_two_opt:  # 2-opt is O(n^2) per pass; NN alone is still a big win
        return seq, travel(seq)

    best = travel(seq)
    for _ in range(passes):
        improved = False
        for i in range(len(seq) - 1):
            for j in range(i + 1, len(seq)):
                # reversing seq[i..j] only changes the two boundary junctions
                a_tail = tail(*seq[i - 1]) if i > 0 else None
                b_head = head(*seq[j + 1]) if j + 1 < len(seq) else None
                old = (d(a_tail, head(*seq[i])) if a_tail is not None else 0.0) \
                    + (d(tail(*seq[j]), b_head) if b_head is not None else 0.0)
                new = (d(a_tail, tail(*seq[j])) if a_tail is not None else 0.0) \
                    + (d(head(*seq[i]), b_head) if b_head is not None else 0.0)
                if new < old - 1e-6:
                    seq[i:j + 1] = seq[i:j + 1][::-1]
                    seq[i:j + 1] = [(k, not r) for k, r in seq[i:j + 1]]
                    best += new - old
                    improved = True
        if not improved:
            break
    return seq, best


# ---------------------------------------------------------------- stage 10
def _fmt(v: float) -> str:
    s = f"{round(float(v), 2):.2f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def ops_to_d(ops, scale, ox, oy, flip_y):
    out = []
    for op, args in ops:
        if op == "Z":
            out.append("Z")
            continue
        if op == "C":
            coords = args
            parts = []
            for k in range(0, 6, 2):
                parts.append(_fmt(ox + coords[k] * scale))
                parts.append(_fmt(oy + (coords[k + 1] * scale if not flip_y else -coords[k + 1] * scale)))
            out.append("C " + " ".join(parts))
        else:
            x, y = args
            out.append(f"{op} {_fmt(ox + x * scale)} {_fmt(oy + (y * scale if not flip_y else -y * scale))}")
    return " ".join(out)


def build_svg(stroke_ops, bbox, cfg) -> tuple[str, dict]:
    """Emit AxiDraw-friendly SVG: mm-sized root, 1 user unit == 1 mm."""
    x0, y0, x1, y1 = bbox
    bw, bh = max(1e-6, x1 - x0), max(1e-6, y1 - y0)
    margin = float(cfg["margin_mm"])

    if cfg["page"] in PAGES_MM:
        pw, ph = PAGES_MM[cfg["page"]]
        scale = min((pw - 2 * margin) / bw, (ph - 2 * margin) / bh)
        ox = (pw - bw * scale) / 2.0 - x0 * scale
        oy = (ph - bh * scale) / 2.0 - y0 * scale
    else:  # fit the drawing exactly
        scale = 25.4 / 96.0 * 3.0  # ~3 px per mm feel for standalone files
        pw, ph = bw * scale + 2 * margin, bh * scale + 2 * margin
        ox, oy = margin - x0 * scale, margin - y0 * scale

    paths = []
    for idx, ops in enumerate(stroke_ops, start=1):
        d = ops_to_d(ops, scale, ox, oy, False)
        if not d:
            continue
        paths.append(
            f'    <path id="s{idx:04d}" d="{d}" fill="none" stroke="#000000" '
            f'stroke-width="{_fmt(cfg["stroke_width_mm"])}" stroke-linecap="round" '
            f'stroke-linejoin="round" stroke-opacity="1"/>'
        )

    header = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<!-- Informative Drawings -> AxiDraw SVG | detail={cfg["detail"]:.2f} '
        f'single_line={cfg["single_line"]} | 1 user unit = 1 mm -->\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        f'width="{_fmt(pw)}mm" height="{_fmt(ph)}mm" viewBox="0 0 {_fmt(pw)} {_fmt(ph)}">\n'
        f'  <title>Linedraw</title>\n'
        f'  <g id="Linedraw" inkscape:groupmode="layer" '
        f'inkscape:label="Linedraw" fill="none" stroke="#000000" '
        f'stroke-width="{_fmt(cfg["stroke_width_mm"])}">\n'
    )
    svg = header + "\n".join(paths) + "\n  </g>\n</svg>\n"
    meta = {"page_mm": (pw, ph), "scale_mm_per_px": scale}
    return svg, meta


# ---------------------------------------------------------------- driver
@dataclass
class StageArtifacts:
    mask: np.ndarray | None = None
    hatch: np.ndarray | None = None
    skeleton: np.ndarray | None = None
    strokes: list = field(default_factory=list)


def vectorize(image: Image.Image, cfg: VectorConfig | None = None, keep_debug: bool = False):
    cfg = cfg or VectorConfig()
    art = StageArtifacts()

    mask0 = mask_from_image(image, 150)
    p = cfg.resolved(mask0.shape)  # thresholds scale with image size

    mask = mask_from_image(image, p["threshold"])
    # Order matters: specks first, texture second, closing last. Morphological
    # closing glues neighbouring hatch lines into a solid mass, which destroys the
    # crowding signal the texture detector reads — so it must come last, once the
    # hatching is already gone and closing only has real strokes to reconnect.
    mask = clean_mask(mask, p["min_area"], close_gaps=False)
    art.mask = mask

    hatch_px = 0
    if p["hatch_removal"]:
        hatch = detect_hatching(mask, p["hatch_density"], p["hatch_coherence"])
        hatch_px = int(hatch.sum())
        art.hatch = hatch
        if hatch_px:
            mask = mask & ~hatch

    density_win = max(7, int(round(0.055 * min(mask.shape)))) | 1
    density = ndimage.uniform_filter(mask.astype(np.float32), size=density_win, mode="constant")
    dtm = ndimage.distance_transform_edt(mask)
    thickness = float(np.median(2.0 * dtm[mask])) if mask.any() else 1.0
    baseline = min(0.9, max(0.02, thickness / density_win))

    mask = clean_mask(mask, p["min_area"], p["close_gaps"])
    art.mask = mask

    strokes, skel, stroke_w = extract_strokes(mask, p)
    art.skeleton = skel
    strokes, joins = merge_stroke_gaps(strokes, p, stroke_w, density=density, baseline=baseline)
    strokes, total_len = filter_strokes(strokes, density, p, stroke_w, baseline)
    art.strokes = strokes

    if not strokes:
        empty, meta = build_svg([], (0, 0, 1, 1), p)
        return VectorResult(svg=empty, params=p, single_line=p["single_line"],
                            hatch_px=hatch_px, merged_joins=joins, stroke_w_px=stroke_w,
                            **{k: v for k, v in meta.items()}), art

    if p["order_strokes"]:
        seq, _ = order_strokes(strokes)
        ordered = [(strokes[i], rev) for i, rev in seq]
    else:
        ordered = [(s, False) for s in strokes]

    bbox = _bbox([s for s, _ in ordered])
    stroke_ops = []
    if p["single_line"]:
        ops = []
        for s, rev in ordered:
            pts = s["pts"][::-1] if rev else s["pts"]
            piece = fit_stroke(dict(s, pts=pts), p)
            piece = _close_to_lineto(piece)
            if not piece:
                continue
            if not ops:
                ops = list(piece)
            else:
                head = _head_of(piece)
                if head is None:
                    continue
                ops.append((("L", head) if not p["hide_connectors"] else ("M", head)))
                ops.extend([o for o in piece if o[0] != "M"])
        stroke_ops = [ops] if ops else []
    else:
        for s, rev in ordered:
            pts = s["pts"][::-1] if rev else s["pts"]
            piece = fit_stroke(dict(s, pts=pts), p)
            if piece:
                stroke_ops.append(piece)

    svg, meta = build_svg(stroke_ops, bbox, p)
    length_mm, travel_mm = _measure(stroke_ops, meta['scale_mm_per_px'])
    minutes = (length_mm / max(1.0, p["pen_speed_mm_s"]) + travel_mm / max(1.0, p["travel_speed_mm_s"])) / 60.0

    # Score recall against the raw greyscale, not the binarised mask: thresholding and
    # despeckling also throw ink away, and the mask cannot report what it never held.
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    dark_bg = float(gray.mean()) < 128.0            # white-on-black input
    visible = (gray > 205) if dark_bg else (gray < 250)

    coverage, precision, retention, recall = _fidelity(
        mask, ordered, stroke_ops, stroke_w,
        skip_connectors=p["single_line"], visible=visible)

    result = VectorResult(
        svg=svg, strokes=stroke_ops, n_paths=len(stroke_ops), n_strokes=len(strokes),
        ink_px=100.0 * float(mask.mean()), length_px=total_len, length_mm=length_mm,
        travel_mm=travel_mm, fidelity=coverage, precision=precision, retention=retention,
        recall=recall,
        ink_weight_mm=round(stroke_w * meta["scale_mm_per_px"], 3),
        hatch_px=hatch_px, merged_joins=joins,
        stroke_w_px=stroke_w, page_mm=meta["page_mm"], scale_mm_per_px=meta["scale_mm_per_px"],
        est_minutes=minutes, single_line=p["single_line"], params=p,
    )
    return result, art


def _head_of(ops):
    for op, args in ops:
        if op == "M":
            return args
    return None


def _close_to_lineto(ops):
    """SVG closes a subpath back to its last M. In a chained single-line path
    that would jump to the start of the whole drawing, so rewrite Z as an
    explicit line back to the shape's own start."""
    if not ops or not any(op == "Z" for op, _ in ops):
        return [o for o in ops if o[0] != "Z"]
    start = _head_of(ops)
    out = []
    for op, args in ops:
        if op == "Z":
            if start is not None:
                out.append(("L", start))
        else:
            out.append((op, args))
    return out


def _bbox(strokes):
    xs, ys = [], []
    for s in strokes:
        for x, y in s["pts"]:
            xs.append(x); ys.append(y)
    return (min(xs), min(ys), max(xs), max(ys))


def _measure(stroke_ops, scale):
    """Polyline-approximate path length and pen-up travel in mm."""
    length = travel = 0.0
    prev = None
    for ops in stroke_ops:
        cur = None
        for op, args in ops:
            if op == "M":
                cur = (args[0] * scale, args[1] * scale)
                if prev is not None:
                    travel += math.hypot(cur[0] - prev[0], cur[1] - prev[1])
            elif op == "L":
                nxt = (args[0] * scale, args[1] * scale)
                if cur is not None:
                    length += math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
                cur = nxt
            elif op == "C":
                pts = [(args[k] * scale, args[k + 1] * scale) for k in (0, 2, 4)]
                if cur is not None:
                    seg = [cur] + pts
                    length += sum(math.hypot(seg[i + 1][0] - seg[i][0], seg[i + 1][1] - seg[i][1])
                                  for i in range(len(seg) - 1))
                cur = pts[-1]
            elif op == "Z" and cur is not None and ops and ops[0][0] == "M":
                length += math.hypot(cur[0] - ops[0][1][0] * scale, cur[1] - ops[0][1][1] * scale)
        if cur is not None:
            prev = cur
    return length, travel


def _stamp(ordered, shape, stroke_w) -> np.ndarray:
    """Rasterize the kept centerlines back at their measured stroke width."""
    h, w = shape
    canvas = np.zeros((h, w), dtype=bool)
    half = max(0.5, stroke_w / 2.0)
    span = int(2 * half) + 1
    for s, _ in ordered:
        pts = s["pts"]
        if len(pts) < 2:
            continue
        a = np.asarray(pts, dtype=np.float64)
        d = np.diff(a, axis=0)
        seglen = np.hypot(d[:, 0], d[:, 1])
        total = float(seglen.sum())
        if total <= 0:
            continue
        n = max(2, int(total * 2))
        t = np.linspace(0.0, total, n)   # arc length, matches `cum` (see _crowding)
        cum = np.concatenate(([0.0], np.cumsum(seglen)))
        xs = np.interp(t, cum, a[:, 0])
        ys = np.interp(t, cum, a[:, 1])
        for x, y in zip(xs.tolist(), ys.tolist()):
            r0 = max(0, int(round(y - half))); r1 = min(h, r0 + span + 1)
            c0 = max(0, int(round(x - half))); c1 = min(w, c0 + span + 1)
            if r1 > r0 and c1 > c0:
                canvas[r0:r1, c0:c1] = True
    return canvas


def _stamp_ops(stroke_ops, shape, stroke_w) -> np.ndarray:
    """Rasterize the *emitted* path ops (sampling Béziers) back to a pixel mask."""
    h, w = shape
    canvas = np.zeros((h, w), dtype=bool)
    half = max(0.5, stroke_w / 2.0)
    span = int(2 * half) + 1

    def blot(x, y):
        r0 = max(0, int(round(y - half))); r1 = min(h, r0 + span + 1)
        c0 = max(0, int(round(x - half))); c1 = min(w, c0 + span + 1)
        if r1 > r0 and c1 > c0:
            canvas[r0:r1, c0:c1] = True

    def line(p, q):
        n = max(2, int(2 * math.hypot(q[0] - p[0], q[1] - p[1])))
        t = np.linspace(0, 1, n)
        for k in range(n):
            blot(p[0] + (q[0] - p[0]) * t[k], p[1] + (q[1] - p[1]) * t[k])

    def cubic(p0, c1, c2, p3):
        n = max(6, int(2 * (math.hypot(c1[0] - p0[0], c1[1] - p0[1])
                            + math.hypot(p3[0] - c2[0], p3[1] - c2[1]))))
        n = min(n, 400)
        t = np.linspace(0, 1, n)[:, None]
        mt = 1 - t
        pts = (mt ** 3) * np.asarray(p0) + 3 * (mt ** 2) * t * np.asarray(c1) \
            + 3 * mt * (t ** 2) * np.asarray(c2) + (t ** 3) * np.asarray(p3)
        for x, y in pts:
            blot(float(x), float(y))

    for ops in stroke_ops:
        cur = None
        for op, args in ops:
            if op == "M":
                cur = (args[0], args[1]); blot(*cur)
            elif op == "L":
                nxt = (args[0], args[1])
                if cur is not None:
                    line(cur, nxt)
                cur = nxt
            elif op == "C":
                c1 = (args[0], args[1]); c2 = (args[2], args[3]); p3 = (args[4], args[5])
                if cur is not None:
                    cubic(cur, c1, c2, p3)
                cur = p3
    return canvas


def _fidelity(mask, ordered, stroke_ops, stroke_w, skip_connectors=False, visible=None):
    """Four independent quality numbers for the emitted vector.

    ``fit``       does the emitted geometry cover the centrelines we chose to keep?
                  (catches RDP over-simplification and Bézier overshoot)
    ``on-ink``    does emitted ink land on actual drawing ink?
                  (catches drift, bad junction snapping, stray geometry)
    ``kept``      how much of the drawing's ink survived the detail filters?
                  this is the number the Detail slider should visibly drive.
    ``recall``    how much of the ink you can *see* in the source image came back?
                  scored against the raw greyscale, so it also punishes ink lost to
                  thresholding and despeckling — the honest "does it look the same".

    In single-line mode the connectors are deliberately drawn over blank paper, so
    ``skip_connectors`` judges the strokes themselves instead — otherwise every
    pen-travel segment is scored as an error, which it is not.
    """
    ref = _stamp(ordered, mask.shape, stroke_w)
    if not ref.any():
        return 0.0, 0.0, 0.0, 0.0
    emitted = _stamp_ops(stroke_ops, mask.shape, stroke_w)
    fit = float((emitted & ref).sum()) / float(max(1, ref.sum()))
    judged = ref if skip_connectors else emitted
    slack = max(1, int(round(stroke_w)))
    dil = ndimage.binary_dilation(mask, iterations=slack)
    on_ink = float((judged & dil).sum()) / float(max(1, judged.sum()))
    kept = float((ref & mask).sum()) / float(max(1, mask.sum()))
    recall = 0.0
    if visible is not None and visible.any():
        # judged at the drawing's own weight: a centrelines-only file reproduces the
        # *shape* of the drawing, and this says how much of it at that thickness.
        wide = _stamp_ops(stroke_ops, mask.shape, max(1.0, stroke_w))
        recall = float((wide & visible).sum()) / float(visible.sum())
    return fit, on_ink, kept, recall


def debug_overlay(art: StageArtifacts, result: VectorResult, scale: float = 2.0) -> Image.Image:
    """Visual proof for every stage: ink, hatch veto, skeleton, fitted paths."""
    mask = art.mask
    if mask is None:
        raise ValueError("run vectorize() first")
    h, w = mask.shape
    img = Image.new("RGB", (w, h), (250, 250, 252))
    px = np.array(img)  # writable copy
    px[mask] = (30, 30, 40)
    if art.hatch is not None:
        px[art.hatch] = (255, 170, 0)
    img = Image.fromarray(px)
    d = ImageDraw.Draw(img)
    if art.skeleton is not None:
        ys, xs = np.nonzero(art.skeleton)
        for x, y in zip(xs.tolist(), ys.tolist()):
            d.point((x, y), fill=(0, 160, 255))
    for ops in result.strokes:
        pts, cur = [], None
        for op, args in ops:
            if op == "M":
                cur = (args[0], args[1]); pts = [cur]
            elif op == "L":
                cur = (args[0], args[1]); pts.append(cur)
            elif op == "C":
                cur = (args[4], args[5]); pts.append(cur)
        if len(pts) > 1:
            d.line(pts, fill=(220, 20, 60), width=1)
    return img.resize((int(w * scale), int(h * scale)), Image.NEAREST)


# ---------------------------------------------------------------- CLI
def _load_image(path: Path, use_model: bool, style: str, size: int) -> Image.Image:
    if not use_model:
        return Image.open(path)
    from predictor import DrawingModel  # lazy: torch import is heavy
    model = DrawingModel()
    res = model.generate(Image.open(path), style=style, size=size)
    print(f"  generated {res.output_size} drawing with {res.style} on {res.device} ({res.elapsed_ms:.0f}ms)")
    return res.drawing


def _resample(image: Image.Image, long_side: int) -> Image.Image:
    """Trace at a chosen size. Below ~384px long side a 1px contour skeletons into
    dashes, which is why the UI always traces its own larger render."""
    long_side = int(long_side)
    w, h = image.size
    cur = max(w, h)
    if long_side <= 0 or cur == long_side or cur == 0:
        return image
    k = long_side / cur
    return image.resize((max(1, int(round(w * k))), max(1, int(round(h * k)))), Image.LANCZOS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Informative Drawings raster -> AxiDraw SVG")
    ap.add_argument("input", help="PNG/JPG file or directory")
    ap.add_argument("-o", "--output", default=None, help="output .svg file or directory")
    ap.add_argument("--model", action="store_true", help="treat input as photos and run the generator first")
    ap.add_argument("--style", default="style 1", choices=["style 1", "style 2"])
    ap.add_argument("--size", type=int, default=512, help="long side for generation (default 512)")
    ap.add_argument("--detail", type=float, default=0.5,
                    help="0 = coarse (few long lines) .. 1 = fine; geometric thresholds "
                         "are quoted for a 512px reference image and auto-scale")
    ap.add_argument("--lineart", action="store_true",
                    help="preset for input that is ALREADY a drawing (scan, downloaded "
                         "one-line art): no hatch removal, a higher binarisation "
                         "threshold and near-zero floors, so thin ink is kept instead "
                         "of chopped up. Still respects --detail.")
    ap.add_argument("--single-line", action="store_true", help="one continuous never-lift path")
    ap.add_argument("--hide-connectors", action="store_true", help="in single-line mode use pen-up jumps")
    ap.add_argument("--no-hatch-removal", action="store_true")
    ap.add_argument("--no-merge-gaps", action="store_true",
                    help="do not re-join stroke ends separated by a small gap in the raster")
    ap.add_argument("--merge-gap-factor", type=float, default=None,
                    help="largest gap to bridge, in multiples of the measured stroke "
                         "width (default 2.0, or 3.0 with --lineart)")
    ap.add_argument("--merge-turn-deg", type=float, default=None,
                    help="how far from straight-through an end-to-end join may be "
                         "(default 35, or 40 with --lineart)")
    ap.add_argument("--merge-kink-factor", type=float, default=0.6,
                    help="how much a join may bend the line, in multiples of the "
                         "measured stroke width; above ~0.8 the fitter starts to "
                         "drift off the ink (default 0.6)")
    ap.add_argument("--trace-resolution", type=int, default=0,
                    help="resample the image to this long side before tracing "
                         "(0 = native size; 1024 suits small or thin scans)")
    ap.add_argument("--threshold", type=int, default=None)
    ap.add_argument("--min-stroke-len", type=float, default=None)
    ap.add_argument("--min-area", type=int, default=None)
    ap.add_argument("--max-ink", type=float, default=None)
    ap.add_argument("--hatch-density", type=float, default=None)
    ap.add_argument("--hatch-coherence", type=float, default=None)
    ap.add_argument("--max-turn-deg", type=float, default=68.0,
                    help="how sharply a traced stroke may turn at a crossing and still "
                         "continue (lower = only near-straight continuation)")
    ap.add_argument("--simplify-eps", type=float, default=None)
    ap.add_argument("--page", default="A4 portrait", choices=list(PAGES_MM) + ["fit"])
    ap.add_argument("--margin-mm", type=float, default=10.0)
    ap.add_argument("--stroke-width-mm", type=float, default=0.35)
    ap.add_argument("--debug", action="store_true", help="write stage overlay PNGs next to output")
    args = ap.parse_args(argv)

    cfg = VectorConfig(
        detail=args.detail, lineart=args.lineart, threshold=args.threshold,
        min_stroke_len=args.min_stroke_len,
        min_area=args.min_area, max_ink=args.max_ink, hatch_density=args.hatch_density,
        hatch_coherence=args.hatch_coherence, simplify_eps=args.simplify_eps,
        hatch_removal=False if args.no_hatch_removal else None, single_line=args.single_line,
        hide_connectors=args.hide_connectors, page=args.page, margin_mm=args.margin_mm,
        stroke_width_mm=args.stroke_width_mm, max_turn_deg=args.max_turn_deg,
        merge_gaps=not args.no_merge_gaps, merge_gap_factor=args.merge_gap_factor,
        merge_turn_deg=args.merge_turn_deg, merge_kink_factor=args.merge_kink_factor,
    )

    src = Path(args.input)
    files = sorted([src]) if src.is_file() else sorted(
        f for f in src.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".bmp"}
    )
    if not files:
        print(f"no images found in {src}")
        return 1

    out_dir = None
    if src.is_dir() or (args.output and Path(args.output).suffix.lower() != ".svg"):
        out_dir = Path(args.output or (DEMO_DIR / "output" / "svg"))
        out_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for f in files:
        out = (out_dir / (f.stem + ".svg")) if out_dir else Path(args.output)
        try:
            image = _load_image(f, args.model, args.style, args.size)
            if args.trace_resolution and not args.model:
                image = _resample(image, args.trace_resolution)
            t0 = time.perf_counter()
            result, art = vectorize(image, cfg, keep_debug=args.debug)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(result.svg)
            print(f"ok   {f.name:<16} -> {out.name:<22} {result.summary()}  [{time.perf_counter()-t0:.1f}s]")
            if args.debug:
                overlay = debug_overlay(art, result)
                png = out.with_name(out.stem + "_debug.png")
                overlay.save(png)
                print(f"     overlay -> {png}")
            if result.n_paths == 0:
                failures += 1
                print("     WARN: nothing traced — try --detail higher")
            elif result.fidelity < 0.7:
                failures += 1
                print(f"     WARN: fit only {result.fidelity:.0%} — geometry is drifting off "
                      f"the strokes, try --simplify-eps lower")
        except Exception as exc:  # keep batch going
            failures += 1
            print(f"FAIL {f.name}: {exc}")
    print(f"\n{len(files) - failures}/{len(files)} succeeded")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
