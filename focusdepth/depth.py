"""Depth from focus. Focus coordinates are lens control units, not metres."""
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .regions import edge_regions, pool_focus_curves, merge_matching_regions, curve_peaks


@dataclass
class DepthResult:
    relative_depth: np.ndarray  # 0 = sweep start, 1 = sweep end; NaN = unknown
    focus_value: np.ndarray
    confidence: np.ndarray
    valid: np.ndarray
    all_in_focus: np.ndarray
    alignment: list[dict]
    warnings: list[str]
    mode: str = "pixels"
    region_labels: np.ndarray | None = None
    region_summary: dict = field(default_factory=dict)


def align_frame(reference: np.ndarray, frame: np.ndarray):
    """Affine ECC handles small vibration and modest focus breathing.

    Failure is explicit: it cannot correct scene motion or arbitrary breathing.
    Returned validity mask excludes interpolated borders.
    """
    height, width = reference.shape[:2]
    scale = min(1.0, 640 / width)
    size = (max(16, round(width * scale)), max(16, round(height * scale)))
    ref = cv2.resize(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), size)
    src = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size)
    ref = cv2.GaussianBlur(ref, (5, 5), 1).astype(np.float32) / 255
    src = cv2.GaussianBlur(src, (5, 5), 1).astype(np.float32) / 255
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        # ECC is a local optimizer; initialize translation so a few pixels of
        # vibration do not put textured images outside its convergence basin.
        shift, response = cv2.phaseCorrelate(ref, src)
        if (response > 0.2 and abs(shift[0]) < size[0] * 0.12
                and abs(shift[1]) < size[1] * 0.12):
            warp[:, 2] = shift
        # Ignore image edges when fitting: padding/partial overlap otherwise
        # biases the estimated scale and translation toward the frame border.
        margin = max(4, round(min(size) * 0.06))
        registration_mask = np.zeros(ref.shape, np.uint8)
        registration_mask[margin:-margin, margin:-margin] = 255
        correlation, warp = cv2.findTransformECC(
            ref, src, warp, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 70, 1e-5),
            registration_mask, 5,
        )
        warp[0, 2] *= width / size[0]
        warp[1, 2] *= height / size[1]
        singular = np.linalg.svd(warp[:, :2], compute_uv=False)
        if (correlation < 0.6 or singular.min() < 0.85 or singular.max() > 1.15
                or abs(warp[0, 2]) > width * 0.12
                or abs(warp[1, 2]) > height * 0.12):
            raise ValueError("alignment outside small-motion limits")
        aligned = cv2.warpAffine(frame, warp, (width, height),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        mask = cv2.warpAffine(np.ones((height, width), np.uint8), warp, (width, height),
                             flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        return aligned, mask.astype(bool), {"ok": True, "correlation": float(correlation),
                                            "warp": warp.tolist()}
    except (cv2.error, ValueError) as error:
        return frame, np.zeros((height, width), bool), {"ok": False, "error": str(error)}


def focus_measure(image: np.ndarray, window: int) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.boxFilter(gx * gx + gy * gy, -1, (window, window))


def build_depth(frames: list[np.ndarray], focus_values: list[float], *,
                window: int = 15, min_confidence: float = 0.12,
                align: bool = True, progress: Callable | None = None,
                cancelled: Callable | None = None, method: str = "pixels",
                region_size: int = 32, merge_regions: bool = True) -> DepthResult:
    """Keep one aligned RGB frame at a time; retain scores for peak fitting.

    Confidence compares the winning peak to the strongest *non-neighbouring*
    peak, since adjacent lens settings should often have similar sharpness.
    Flat areas, boundary maxima and rejected alignment are marked unknown.
    """
    if len(frames) < 3 or len(frames) != len(focus_values):
        raise ValueError("Provide at least three frames with matching focus values.")
    values = np.asarray(focus_values, np.float64)
    if not np.isfinite(values).all() or not (np.all(np.diff(values) > 0)
                                           or np.all(np.diff(values) < 0)):
        raise ValueError("Focus values must be finite and strictly monotonic.")
    if window < 3 or window % 2 == 0:
        raise ValueError("Sharpness window must be an odd number >= 3.")
    if not 0 <= min_confidence <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1.")
    if method not in ("pixels", "regions"):
        raise ValueError("Depth method must be 'pixels' or 'regions'.")
    if not isinstance(region_size, (int, np.integer)) or not 8 <= region_size <= 128:
        raise ValueError("Region size must be an integer from 8 to 128 pixels.")
    shape = frames[0].shape
    if (len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 16
            or any(f.shape != shape or f.dtype != np.uint8 for f in frames)):
        raise ValueError("Frames must be matching uint8 BGR images, at least 16 x 16.")
    h, w = shape[:2]
    best = np.full((h, w), -1, np.float32)
    winner = np.zeros((h, w), np.int32)
    composite = np.zeros(shape, np.uint8)
    masks, alignment, scores = [], [], []
    warnings = []
    reference_index = len(frames) // 2
    for i, frame in enumerate(frames):
        if cancelled and cancelled():
            raise InterruptedError("Depth processing cancelled.")
        if align and i != reference_index:
            image, mask, info = align_frame(frames[reference_index], frame)
            if not info["ok"]:
                warnings.append(f"Frame {i}: alignment failed; excluded from estimation.")
        else:
            image, mask, info = frame, np.ones((h, w), bool), {"ok": True}
        # Sharpness uses a neighbourhood; exclude pixels whose window crosses a border.
        mask = cv2.erode(mask.astype(np.uint8), np.ones((window + 4, window + 4), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        score = focus_measure(image, window)
        score[~mask] = -1
        take = score > best
        best[take], winner[take], composite[take] = score[take], i, image[take]
        scores.append(score)
        masks.append(mask)
        alignment.append(info)
        if progress:
            total = len(frames) if method == "pixels" else 2 * len(frames) + 3
            progress(i + 1, total, f"Measuring sharpness {i + 1}/{len(frames)}")
    # Float score planes dominate memory, but RGB aligned frames are never retained.
    # Require all planes valid at a pixel: otherwise a missing competitor can fake a peak.
    coverage = np.logical_and.reduce(masks)
    if align and any(not a["ok"] for a in alignment):
        # A rejected slice makes the sweep incomplete; no confident depth is claimed.
        coverage[:] = False
    if method == "regions":
        return _region_depth(frames, values, scores, coverage, best, composite, alignment,
                             warnings, window, min_confidence, region_size, merge_regions,
                             progress, cancelled)
    second = np.zeros((h, w), np.float32)
    left = np.zeros((h, w), np.float32)
    right = np.zeros((h, w), np.float32)
    for i, score in enumerate(scores):
        np.maximum(second, np.where(np.abs(winner - i) > 1, score, 0), out=second)
        left = np.where(winner == i + 1, score, left)
        right = np.where(winner == i - 1, score, right)
    confidence = np.clip((best - second) / np.maximum(best, 1e-8), 0, 1)
    confidence[~coverage] = 0
    # Quadratic interpolation of peak position, capped to the adjacent half step.
    denom = left - 2 * best + right
    offset = np.zeros_like(best)
    np.divide(0.5 * (left - right), denom, out=offset, where=np.abs(denom) > 1e-8)
    offset = np.clip(offset, -0.5, 0.5)
    peak_index = winner.astype(np.float32) + offset
    focus = np.interp(peak_index, np.arange(len(values)), values).astype(np.float32)
    relative = ((focus - values[0]) / (values[-1] - values[0])).astype(np.float32)
    valid = (coverage & (best > 0.0002) & (confidence >= min_confidence)
             & (winner > 0) & (winner < len(frames) - 1))
    if float(valid.mean()) < 0.05:
        warnings.append("Very little reliable depth: check lens movement, texture, range and scene motion.")
    focus[~valid] = np.nan
    relative[~valid] = np.nan
    return DepthResult(relative, focus, confidence.astype(np.float32), valid,
                       composite, alignment, warnings)


def _region_depth(frames, values, scores, coverage, max_signal, composite, alignment,
                  warnings, window, min_confidence, region_size, merge_regions,
                  progress, cancelled):
    n = len(frames)

    def report(stage, message):
        if cancelled and cancelled():
            raise InterruptedError("Region depth processing cancelled.")
        if progress:
            progress(stage, 2 * n + 3, message)

    report(n, "Segmenting the all-in-focus photo along image edges…")
    labels = edge_regions(composite, region_size)
    initial_count = int(labels.max())
    report(n + 1, f"Pooling focus evidence in {initial_count} regions…")
    curves, weights, supported = pool_focus_curves(scores, labels, coverage, max_signal,
                                                  window, cancelled)
    report(n + 2, "Merging neighbours with matching focus curves…")
    merged = 0
    if merge_regions:
        labels, curves, supported, merged = merge_matching_regions(
            labels, curves, weights, supported, min_confidence, cancelled)
    winner, offset, region_confidence = curve_peaks(curves)
    reliable = (supported & (region_confidence >= min_confidence)
                & (winner > 0) & (winner < n - 1))
    region_focus = np.interp(winner + offset, np.arange(n), values).astype(np.float32)
    focus = region_focus[labels]
    relative = ((focus - values[0]) / (values[-1] - values[0])).astype(np.float32)
    valid = coverage & reliable[labels]
    confidence = region_confidence[labels].astype(np.float32)
    confidence[~coverage] = 0
    focus[~valid] = np.nan
    relative[~valid] = np.nan
    source = winner[labels]
    # Reuse stored transforms rather than rerunning registration or retaining an
    # aligned RGB stack. Each reliable region comes from one actual sharp frame.
    h, w = labels.shape
    for i, frame in enumerate(frames):
        report(n + 3 + i, f"Compositing sharp region textures {i + 1}/{n}")
        take = valid & (source == i)
        if not take.any():
            continue
        info = alignment[i]
        if "warp" in info:
            image = cv2.warpAffine(frame, np.asarray(info["warp"], np.float32), (w, h),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        else:
            image = frame
        composite[take] = image[take]
    report(2 * n + 3, "Region depth ready")
    if float(valid.mean()) < 0.05:
        warnings.append("Very little reliable region depth: check texture, focus range, alignment and scene motion.")
    summary = {"segmentation": "marker-based watershed on all-in-focus photo",
               "region_size": region_size, "initial_regions": initial_count,
               "merged_pairs": merged, "regions": int(labels.max()),
               "reliable_regions": int(reliable[1:].sum()),
               "pooling": "interior normalized sharpness with capped texture weights",
               "texture": "one sharpest registered frame per reliable region"}
    return DepthResult(relative, focus, confidence, valid, composite, alignment, warnings,
                       mode="regions", region_labels=labels, region_summary=summary)


def colorize(result: DepthResult, reverse: bool = False) -> np.ndarray:
    depth = np.nan_to_num(result.relative_depth, nan=0.0)
    if reverse:
        depth = 1 - depth
    color = cv2.applyColorMap(np.uint8(np.clip(depth, 0, 1) * 255), cv2.COLORMAP_TURBO)
    color[~result.valid] = (25, 25, 25)
    return color
