"""Image-edge regions and robust focus-curve consensus (no learned model)."""
import cv2
import numpy as np


def edge_regions(image: np.ndarray, size: int = 32) -> np.ndarray:
    """Seeded watershed follows image edges while keeping local depth patches.

    Seed spacing sets the approximate patch scale. Oversized basins are split
    into bounded spatial cells so an untextured wall cannot absorb a whole scene.
    Labels are positive int32 and cover ridge pixels as well as basin interiors.
    """
    if not isinstance(size, (int, np.integer)) or not 8 <= size <= 128:
        raise ValueError("Region size must be an integer from 8 to 128 pixels.")
    h, w = image.shape[:2]
    smooth = cv2.bilateralFilter(image, 7, 35, 4)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    gradient = cv2.GaussianBlur(gx * gx + gy * gy, (5, 5), 0)
    markers = np.zeros((h, w), np.int32)
    label = 0
    for top in range(1, h - 1, size):
        for left in range(1, w - 1, size):
            bottom, right = min(h - 1, top + size), min(w - 1, left + size)
            # Put a seed on a quiet point near each cell's centre, not on an edge.
            pad_y, pad_x = (bottom - top) // 4, (right - left) // 4
            y0, y1 = top + pad_y, bottom - pad_y
            x0, x1 = left + pad_x, right - pad_x
            local = gradient[y0:y1, x0:x1]
            dy, dx = np.unravel_index(np.argmin(local), local.shape)
            label += 1
            markers[y0 + dy, x0 + dx] = label
    cv2.watershed(smooth, markers)
    known = markers > 0
    if not known.any():
        return np.ones((h, w), np.int32)
    # Nearest-region assignment closes watershed's one-pixel ridges. No depth
    # values are propagated here; this only completes the image partition.
    _, nearest = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2,
                                                5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros(int(nearest.max()) + 1, np.int32)
    lookup[nearest[known]] = markers[known]
    markers[~known] = lookup[nearest[~known]]
    counts = np.bincount(markers.ravel())
    oversized = counts[markers] > 4 * size * size
    if oversized.any():
        yy, xx = np.indices((h, w))
        cell = (yy // (2 * size)) * ((w + 2 * size - 1) // (2 * size)) + xx // (2 * size)
        keys = markers.astype(np.int64)
        keys[oversized] += (cell[oversized] + 1) * (label + 1)
    else:
        keys = markers
    _, inverse = np.unique(keys, return_inverse=True)
    return (inverse.reshape(h, w) + 1).astype(np.int32)


def curve_peaks(curves: np.ndarray):
    """Peak index, bounded quadratic offset, and non-neighbour peak confidence."""
    n, count = curves.shape
    index = np.argmax(curves, axis=0)
    columns = np.arange(count)
    best = curves[index, columns]
    competitor = np.max(np.where(np.abs(np.arange(n)[:, None] - index[None, :]) > 1,
                                 curves, 0), axis=0)
    confidence = np.clip((best - competitor) / np.maximum(best, 1e-8), 0, 1)
    left = curves[np.maximum(0, index - 1), columns]
    right = curves[np.minimum(n - 1, index + 1), columns]
    denom = left - 2 * best + right
    offset = np.zeros(count, np.float32)
    np.divide(0.5 * (left - right), denom, out=offset, where=np.abs(denom) > 1e-8)
    offset = np.clip(offset, -0.5, 0.5)
    return index, offset, confidence


def pool_focus_curves(scores, labels, coverage, max_signal, window, cancelled=None):
    """Pool normalized sharpness with capped texture weights inside each patch.

    Interior samples reduce contamination from a neighbouring depth. Weak pixels
    can receive the patch's depth, but they cannot vote for a spurious peak.
    Capping texture weights prevents a single strong edge or hot pixel dominating.
    """
    count = int(labels.max()) + 1
    boundary = np.zeros(labels.shape, bool)
    diff = labels[:, 1:] != labels[:, :-1]
    boundary[:, 1:] |= diff
    boundary[:, :-1] |= diff
    diff = labels[1:, :] != labels[:-1, :]
    boundary[1:, :] |= diff
    boundary[:-1, :] |= diff
    boundary[[0, -1], :] = True
    boundary[:, [0, -1]] = True
    distance = cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 5)
    maximum = np.zeros(count, np.float32)
    np.maximum.at(maximum, labels.ravel(), distance.ravel())
    margin = np.minimum(window // 2 + 1, np.maximum(0.5, maximum * 0.5))
    interior = coverage & (distance >= margin[labels])
    textured = interior & (max_signal > 0.0002)
    flat_labels = labels[textured]
    signal = max_signal[textured]
    samples = np.bincount(flat_labels, minlength=count)
    texture_mean = np.bincount(flat_labels, weights=signal, minlength=count) / np.maximum(samples, 1)
    weights = np.sqrt(np.minimum(signal, 2 * texture_mean[flat_labels]))
    weight_sum = np.bincount(flat_labels, weights=weights, minlength=count)
    curves = np.zeros((len(scores), count), np.float32)
    for i, score in enumerate(scores):
        if cancelled and cancelled():
            raise InterruptedError("Region depth processing cancelled.")
        normalized = np.clip(score[textured] / np.maximum(signal, 1e-8), 0, 1)
        curves[i] = np.bincount(flat_labels, weights=normalized * weights,
                               minlength=count) / np.maximum(weight_sum, 1e-8)
    # At least four textured sample locations must support a region.
    supported = samples >= 4
    supported[0] = False
    return curves, weight_sum, supported


def merge_matching_regions(labels, curves, weights, supported, min_confidence, cancelled=None):
    """Merge adjacent patches with almost identical curves and bounded peak span.

    Tracking the component's peak range prevents a sequence of small merges
    flattening a continuous near-to-far depth gradient into one giant region.
    """
    count = curves.shape[1]
    index, _, confidence = curve_peaks(curves)
    reliable = supported & (confidence >= min_confidence) & (index > 0) & (index < len(curves) - 1)
    parent = np.arange(count)
    minimum, maximum = index.copy(), index.copy()
    sums = curves.astype(np.float64) * weights[None, :]
    total = weights.copy()

    def root(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    horizontal = labels[:, :-1] != labels[:, 1:]
    vertical = labels[:-1, :] != labels[1:, :]
    pairs = np.concatenate((np.stack((labels[:, :-1][horizontal], labels[:, 1:][horizontal]), axis=1),
                            np.stack((labels[:-1, :][vertical], labels[1:, :][vertical]), axis=1)))
    pairs.sort(axis=1)
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
    merged = 0
    for k, (a, b) in enumerate(pairs):
        if k % 128 == 0 and cancelled and cancelled():
            raise InterruptedError("Region merging cancelled.")
        if not (reliable[a] and reliable[b]):
            continue
        a, b = root(a), root(b)
        if a == b or max(maximum[a], maximum[b]) - min(minimum[a], minimum[b]) > 1:
            continue
        va, vb = sums[:, a] / max(total[a], 1e-8), sums[:, b] / max(total[b], 1e-8)
        similarity = np.dot(va, vb) / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-8)
        if similarity < 0.995:
            continue
        parent[b] = a
        sums[:, a] += sums[:, b]
        total[a] += total[b]
        minimum[a], maximum[a] = min(minimum[a], minimum[b]), max(maximum[a], maximum[b])
        merged += 1
    roots = np.array([root(i) for i in range(count)])
    used = np.unique(roots[1:])
    mapping = np.zeros(count, np.int32)
    mapping[used] = np.arange(1, len(used) + 1)
    remap = mapping[roots]
    new_labels = remap[labels]
    new_weights = np.bincount(remap[1:], weights=weights[1:], minlength=len(used) + 1)
    new_curves = np.zeros((len(curves), len(used) + 1), np.float32)
    for i, curve in enumerate(curves):
        new_curves[i] = np.bincount(remap[1:], weights=curve[1:] * weights[1:],
                                   minlength=len(used) + 1) / np.maximum(new_weights, 1e-8)
    new_supported = np.bincount(remap[1:], weights=supported[1:].astype(np.int32),
                                minlength=len(used) + 1) > 0
    new_supported[0] = False
    return new_labels, new_curves, new_supported, merged


def region_overlay(image, labels):
    overlay = image.copy()
    if labels is None:
        return overlay
    boundary = np.zeros(labels.shape, bool)
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    overlay[boundary] = (170, 235, 70)
    return overlay
