"""Deterministic synthetic focus stack with four known depth planes."""
import cv2
import numpy as np

from .camera import CapturedStack


def make_demo(width=640, height=400, steps=21) -> tuple[CapturedStack, np.ndarray]:
    if width < 64 or height < 64 or not 5 <= steps <= 100:
        raise ValueError("Demo needs dimensions >= 64 and 5–100 slices.")
    rng = np.random.default_rng(42)
    texture = rng.integers(30, 225, (height, width, 3), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), 0.5)
    truth = np.zeros((height, width), np.float32)
    planes = [0.15, 0.38, 0.62, 0.85]
    for j, plane in enumerate(planes):
        x0, x1 = j * width // 4, (j + 1) * width // 4
        truth[:, x0:x1] = plane
        cv2.putText(texture, f"{j + 1}", (x0 + 15, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (240, 240, 240), 4)
    frames = []
    for value in np.linspace(0, 1, steps):
        frame = np.empty_like(texture)
        for j, plane in enumerate(planes):
            sigma = 0.35 + 12 * abs(value - plane)
            blurred = cv2.GaussianBlur(texture, (0, 0), sigma)
            x0, x1 = j * width // 4, (j + 1) * width // 4
            frame[:, x0:x1] = blurred[:, x0:x1]
        frames.append(frame)
    return CapturedStack(frames, np.linspace(0, 255, steps).tolist(),
                         {"source": "synthetic", "note": "Four textured fronto-parallel planes."}), truth
