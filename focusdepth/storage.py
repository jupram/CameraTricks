"""Lossless focus-stack sessions and explicitly masked numeric depth outputs."""
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np

from .camera import CapturedStack
from .depth import DepthResult, colorize
from .regions import region_overlay


def write_image(path: Path, image: np.ndarray):
    # imencode/tofile supports Windows usernames and paths containing Unicode.
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Could not encode {path.name}.")
    encoded.tofile(str(path))


def read_image(path: Path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path.name}.")
    return image


def save_stack(stack: CapturedStack, output_root: str | Path) -> Path:
    if len(stack.frames) != len(stack.focus_values) or len(stack.frames) < 3:
        raise ValueError("A stack requires at least three frames and matching focus values.")
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir()
    slices = folder / "slices"
    slices.mkdir()
    files = []
    for i, frame in enumerate(stack.frames):
        filename = f"slices/{i:03d}.png"
        write_image(folder / filename, frame)
        files.append(filename)
    manifest = {"format": "camera-tricks-stack-v1", "focus_values": stack.focus_values,
                "images": files, "metadata": stack.metadata,
                "depth_units": "relative sweep coordinate; not metric distance"}
    (folder / "stack.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return folder


def load_stack(folder: str | Path) -> CapturedStack:
    folder = Path(folder).resolve()
    manifest = json.loads((folder / "stack.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "camera-tricks-stack-v1":
        raise ValueError("Unsupported stack format.")
    names, values = manifest["images"], manifest["focus_values"]
    if not 3 <= len(names) <= 100 or len(names) != len(values):
        raise ValueError("Invalid stack frame count.")
    frames = []
    for filename in names:
        path = (folder / filename).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("Stack image paths must stay inside the session folder.")
        frames.append(read_image(path))
    return CapturedStack(frames, values, manifest.get("metadata", {}))


def save_result(result: DepthResult, folder: str | Path, options: dict | None = None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "relative_depth.npy", result.relative_depth)
    np.save(folder / "focus_value.npy", result.focus_value)
    np.save(folder / "confidence.npy", result.confidence)
    # 0 = unknown. Valid [0,1] maps to [1,65535], including both endpoints.
    depth16 = np.zeros(result.valid.shape, np.uint16)
    depth16[result.valid] = 1 + np.rint(result.relative_depth[result.valid] * 65534).astype(np.uint16)
    write_image(folder / "depth_16bit.png", depth16)
    write_image(folder / "depth_color.png", colorize(result))
    write_image(folder / "all_in_focus.png", result.all_in_focus)
    write_image(folder / "confidence.png", np.uint8(result.confidence * 255))
    write_image(folder / "valid_mask.png", np.uint8(result.valid) * 255)
    if result.region_labels is not None:
        np.save(folder / "region_labels.npy", result.region_labels)
        write_image(folder / "regions.png", region_overlay(result.all_in_focus, result.region_labels))
    report = {"units": "relative sweep coordinate (0=start, 1=end), NOT metres",
              "focus_units": "camera driver control units",
              "unknown": "NaN in float arrays; 0 in depth_16bit.png; dark gray in color map",
              "depth_16bit_decode": "(pixel - 1) / 65534 for pixels > 0",
              "valid_fraction": float(result.valid.mean()), "options": options or {},
              "depth_method": result.mode, "regions": result.region_summary,
              "alignment": result.alignment, "warnings": result.warnings,
              "confidence_note": "Heuristic focus-peak separation, not a calibrated probability."}
    (folder / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
