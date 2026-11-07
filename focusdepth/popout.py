"""Offline Three.js 2.5D rendering of coherent low-focus-coordinate regions."""
import base64
from dataclasses import dataclass
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import threading

import cv2
import numpy as np

from .depth import DepthResult, colorize


ASSETS = Path(__file__).resolve().parent / "assets"


@dataclass
class PopoutSelection:
    mask: np.ndarray
    soft_mask: np.ndarray
    region_count: int
    area_fraction: float


def select_regions(result: DepthResult, *, cutoff=0.26, min_area_fraction=0.006,
                   reverse=False) -> PopoutSelection:
    if not 0 < cutoff < 1 or not 0 < min_area_fraction <= 0.5:
        raise ValueError("Use a blue cutoff between 0 and 1 and minimum region area 0–50%.")
    depth = 1 - result.relative_depth if reverse else result.relative_depth
    finite = np.isfinite(depth)
    seeds = (result.valid & finite & (depth <= cutoff)).astype(np.uint8)
    if seeds.ndim != 2 or min(seeds.shape) < 16:
        raise ValueError("A matching depth result at least 16 x 16 is required.")
    radius = max(1, round(seeds.shape[1] / 180))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    # Close small gaps before component filtering, so a face is not represented
    # by hundreds of unrelated sharp edges. This is an artistic region inference.
    closed = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, kernel,
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    minimum = max(16, int(seeds.size * min_area_fraction))
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= minimum]
    mask = np.isin(labels, keep).astype(np.uint8)
    # Fill enclosed holes only; disconnected unknown areas never become seeds.
    holes = 1 - np.pad(mask, 1)
    cv2.floodFill(holes, None, (0, 0), 0)
    holes = holes[1:-1, 1:-1]
    hole_count, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    opposed = result.valid & finite & (depth > cutoff)
    evidence = np.bincount(hole_labels[opposed].ravel(), minlength=hole_count)
    areas = hole_stats[:, cv2.CC_STAT_AREA]
    # A small enclosed island is usually a segmentation pinhole, even if noisy
    # focus estimates assigned it to the background. Transfer those original
    # photo pixels into the foreground mask; do not inpaint the subject itself.
    # Limit this exception by both image and foreground area so larger genuine
    # openings (e.g. the gap between an arm and torso) remain behind the subject.
    small_hole_limit = max(16, min(seeds.size * 0.0025, int(mask.sum()) * 0.05))
    small_hole = areas <= small_hole_limit
    unknown_hole = (evidence <= areas * 0.1) & (areas <= seeds.size * 0.35)
    fill = small_hole | unknown_hole
    fill[0] = False
    mask |= fill[hole_labels].astype(np.uint8)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.65, radius * 0.3))
    soft = soft * soft * (3 - 2 * soft)
    return PopoutSelection(mask, np.clip(soft, 0, 1), len(keep), float(mask.mean()))


def _image_uri(image: np.ndarray, extension=".jpg") -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if extension == ".jpg" else []
    ok, encoded = cv2.imencode(extension, image, params)
    if not ok:
        raise OSError("Could not encode the 3D view's photo.")
    mime = "image/jpeg" if extension == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(encoded).decode("ascii")


def _script_uri(text: str) -> str:
    return "data:text/javascript;base64," + base64.b64encode(text.encode("utf-8")).decode("ascii")


def build_popout_html(result: DepthResult, *, photo=None, cutoff=0.26,
                      min_area_fraction=0.006, reverse=False) -> str:
    """Build an offline document entirely in memory; no captures are written."""
    selection = select_regions(result, cutoff=cutoff, min_area_fraction=min_area_fraction,
                               reverse=reverse)
    if not selection.region_count:
        raise ValueError("No large blue/purple regions found. Increase the blue cutoff or reduce minimum region size.")
    photo = result.all_in_focus if photo is None else photo
    if photo.shape != (*result.valid.shape, 3) or photo.dtype != np.uint8:
        raise ValueError("The photo must match the depth map and contain uint8 BGR pixels.")
    height, width = photo.shape[:2]
    scale = min(1.0, 1280 / width)
    size = (round(width * scale), round(height * scale))
    image = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(selection.soft_mask, size, interpolation=cv2.INTER_LINEAR)
    cutout = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    cutout[:, :, 3] = np.uint8(alpha * 255)
    # Hidden surfaces are unavailable. A blurred/inpainted backdrop supplies a
    # plausible fill as the foreground moves; it is never treated as measured depth.
    small_size = (max(16, size[0] // 2), max(16, size[1] // 2))
    small = cv2.resize(image, small_size, interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(selection.mask, small_size, interpolation=cv2.INTER_NEAREST) * 255
    small_mask = cv2.dilate(small_mask, np.ones((5, 5), np.uint8))
    background = cv2.inpaint(small, small_mask, 4, cv2.INPAINT_TELEA)
    background = cv2.resize(background, size, interpolation=cv2.INTER_LINEAR)
    overlay = image.copy()
    selected = cv2.resize(selection.mask, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    overlay[selected] = (0.4 * overlay[selected] + 0.6 * np.array([160, 235, 60])).astype(np.uint8)
    grid_width = min(256, width)
    grid_height = max(16, round(grid_width * height / width))
    relief = cv2.resize(selection.soft_mask, (grid_width, grid_height), interpolation=cv2.INTER_AREA)
    data = {"width": size[0], "height": size[1], "photo": _image_uri(image),
            "cutout": _image_uri(cutout, ".png"), "background": _image_uri(background),
            "selection": _image_uri(overlay),
            "depth": _image_uri(cv2.resize(colorize(result, reverse), size)),
            "gridWidth": grid_width, "gridHeight": grid_height,
            "relief": np.round(relief, 4).ravel().tolist(),
            "regions": selection.region_count, "selectedFraction": selection.area_fraction,
            "cutoff": cutoff, "reverse": reverse}
    vendor = ASSETS / "vendor"
    module = (vendor / "three.module.min.js").read_text(encoding="utf-8")
    module = module.replace("./three.core.min.js", "three-core")
    imports = {"three": _script_uri(module),
               "three-core": _script_uri((vendor / "three.core.min.js").read_text(encoding="utf-8")),
               "three-orbit": _script_uri((vendor / "OrbitControls.js").read_text(encoding="utf-8"))}
    document = (ASSETS / "popout.html").read_text(encoding="utf-8")
    document = document.replace("__THREE_LICENSE__", (vendor / "THREE-LICENSE.txt").read_text(encoding="utf-8"))
    document = document.replace("__IMPORT_MAP__", json.dumps({"imports": imports}))
    document = document.replace("__SCENE_DATA__", json.dumps(data).replace("<", "\\u003c"))
    return document


def export_popout(result: DepthResult, destination: str | Path, **options) -> Path:
    """Persist a viewer only after the caller's explicit save action."""
    document = build_popout_html(result, **options)
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination


class PopoutPreview:
    """A loopback-only, memory-only preview. Never exposes files or camera APIs."""
    def __init__(self):
        self.document = b""
        self.path = "/" + secrets.token_urlsafe(24)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.split("?", 1)[0] != owner.path:
                    self.send_error(404)
                    return
                body = owner.document
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def show(self, document: str) -> str:
        self.document = document.encode("utf-8")
        return f"http://127.0.0.1:{self.server.server_port}{self.path}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
