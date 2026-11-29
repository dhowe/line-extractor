"""Inference helper for the Informative Drawings demo.

The Generator architecture is imported from the parent repository's ``model.py``
so the demo can never drift from the training code. Only inference is needed
here, so none of the training-only networks (InceptionV3 / GlobalGenerator2)
are touched.

Paper: "Learning to generate line drawings that convey geometry and semantics"
       Chan, Durand, Isola (CVPR 2022)
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import Generator  # noqa: E402  (repo-root module)

WEIGHTS_DIR = DEMO_DIR / "weights"
OUTPUT_DIR = DEMO_DIR / "output"
EXAMPLES_DIR = DEMO_DIR / "examples"

# Style name -> checkpoint file. Checkpoints are the ones used by the original
# Hugging Face Space (carolineec/informativedrawings).
STYLES = {
    "style 1": "model.pth",
    "style 2": "model2.pth",
}
DEFAULT_STYLE = "style 1"

# The generator downsamples twice with stride-2 convs and upsamples twice with
# stride-2 transposed convs, so spatial sizes must be multiples of 4 for the
# output to line up with the input.
MULTIPLE_OF = 4
MIN_SIDE = 64

CROP_KEEP = "keep aspect ratio"
CROP_SQUARE = "square center-crop"
CROP_MODES = [CROP_KEEP, CROP_SQUARE]
DEFAULT_CROP = CROP_KEEP


def pick_device(requested: str = "auto") -> str:
    """Resolve 'auto' to the best available torch device."""
    requested = (requested or "auto").lower()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _round_to_multiple(value: float, multiple: int = MULTIPLE_OF, minimum: int = MIN_SIDE) -> int:
    value = int(round(value / multiple)) * multiple
    return max(minimum, value)


def preprocess(image: Image.Image, size: int = 256, crop: str = DEFAULT_CROP) -> torch.Tensor:
    """Resize a PIL image the way the model expects and turn it into NCHW float [0,1]."""
    image = image.convert("RGB")
    w, h = image.size

    if crop == CROP_SQUARE:
        # Mirrors the `resize_and_crop` preprocessing used at train/test time:
        # scale the short side up to `size`, then take a center crop.
        scale = size / min(w, h)
        scaled = image.resize((_round_to_multiple(w * scale), _round_to_multiple(h * scale)), Image.BICUBIC)
        sw, sh = scaled.size
        left, top = (sw - size) // 2, (sh - size) // 2
        scaled = scaled.crop((left, top, left + size, top + size))
    else:
        # Fit the long side to `size`, keeping the aspect ratio.
        scale = size / max(w, h)
        scaled = image.resize((_round_to_multiple(w * scale), _round_to_multiple(h * scale)), Image.BICUBIC)

    return transforms.ToTensor()(scaled).unsqueeze(0)


def apply_gamma(image: Image.Image, gamma: float = 1.0) -> Image.Image:
    """Gamma-correct a grayscale drawing. gamma > 1 makes lines darker/heavier."""
    if gamma is None or abs(gamma - 1.0) < 1e-3:
        return image
    gamma = min(max(float(gamma), 0.2), 5.0)
    lut = [int(round(255.0 * ((i / 255.0) ** gamma))) for i in range(256)]
    return image.point(lut)


def side_by_side(input_image: Image.Image, drawing: Image.Image, gap: int = 12) -> Image.Image:
    """Paste the input next to the generated drawing on one canvas."""
    w, h = drawing.size
    left = input_image.convert("RGB").resize((w, h), Image.BICUBIC)
    canvas = Image.new("RGB", (w * 2 + gap, h), (235, 235, 238))
    canvas.paste(left, (0, 0))
    canvas.paste(drawing.convert("RGB"), (w + gap, 0))
    return canvas


@dataclass
class GenerationResult:
    drawing: Image.Image
    comparison: Image.Image
    style: str
    input_size: tuple[int, int]
    output_size: tuple[int, int]
    device: str
    elapsed_ms: float


class DrawingModel:
    """Lazy-loading cache of the per-style generators with MPS/CUDA fallback."""

    def __init__(self, weights_dir: Path | str = WEIGHTS_DIR, device: str = "auto") -> None:
        self.weights_dir = Path(weights_dir)
        self.device = pick_device(device)
        self._models: dict[str, torch.nn.Module] = {}
        self._lock = threading.Lock()

    # -- model management -------------------------------------------------
    def _load(self, style: str) -> torch.nn.Module:
        if style not in STYLES:
            raise KeyError(f"Unknown style {style!r}; choose from {sorted(STYLES)}")
        checkpoint = self.weights_dir / STYLES[style]
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Missing checkpoint {checkpoint}. Run `demo/setup.sh` (or "
                f"`curl -L -o demo/weights/{STYLES[style]} "
                f"https://huggingface.co/spaces/carolineec/informativedrawings/resolve/main/{STYLES[style]}?download=true`)."
            )
        net = Generator(3, 1, n_residual_blocks=3, sigmoid=True)
        state = torch.load(checkpoint, map_location="cpu")
        net.load_state_dict(state)
        net.eval()
        return net.to(self.device)

    def get(self, style: str) -> torch.nn.Module:
        with self._lock:
            if style not in self._models:
                self._models[style] = self._load(style)
            return self._models[style]

    def _fall_back_to_cpu(self) -> None:
        self.device = "cpu"
        self._models = {}

    # -- inference --------------------------------------------------------
    @torch.no_grad()
    def infer_tensor(self, tensor: torch.Tensor, style: str) -> torch.Tensor:
        for attempt in range(2):
            try:
                net = self.get(style)
                return net(tensor.to(self.device)).float().cpu()
            except (NotImplementedError, RuntimeError) as err:  # e.g. missing MPS kernel
                msg = str(err).lower()
                if attempt == 0 and self.device != "cpu" and ("mps" in msg or "not implemented" in msg):
                    print(f"[demo] {self.device} inference failed ({err}); falling back to CPU")
                    self._fall_back_to_cpu()
                    continue
                raise
        raise RuntimeError("unreachable")

    def generate(
        self,
        image: Image.Image,
        style: str = DEFAULT_STYLE,
        size: int = 256,
        crop: str = DEFAULT_CROP,
        gamma: float = 1.0,
        invert: bool = False,
    ) -> GenerationResult:
        started = time.perf_counter()
        original_w, original_h = image.size
        tensor = preprocess(image, size=size, crop=crop)
        out = self.infer_tensor(tensor, style)

        drawing = transforms.ToPILImage()(out[0].clamp(0, 1))
        drawing = apply_gamma(drawing, gamma)
        if invert:
            drawing = ImageOps.invert(drawing)

        return GenerationResult(
            drawing=drawing,
            comparison=side_by_side(image, drawing),
            style=style,
            input_size=(original_w, original_h),
            output_size=drawing.size,
            device=self.device,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def warmup(self, styles: list[str] | None = None) -> None:
        """Pre-load checkpoints and prime device kernels so the first click is fast."""
        for style in styles or list(STYLES):
            self.get(style)
            self.infer_tensor(torch.zeros(1, 3, 64, 64), style)


def save_result(result: GenerationResult, image_name: str, save_dir: Path | str = OUTPUT_DIR) -> Path:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_name).stem or "drawing"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = save_dir / f"{stem}_{result.style.replace(' ', '')}_{stamp}.png"
    result.drawing.save(path)
    return path
