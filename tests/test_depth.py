import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from focusdepth.demo import make_demo
from focusdepth.depth import align_frame, build_depth
from focusdepth.storage import load_stack, save_result, save_stack


class DepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack, cls.truth = make_demo(width=320, height=200)

    def test_recovers_known_depth_planes(self):
        result = build_depth(self.stack.frames, self.stack.focus_values, align=False)
        for j in range(4):
            region = np.zeros(self.truth.shape, bool)
            region[25:-25, j * 80 + 20:(j + 1) * 80 - 20] = True
            valid = region & result.valid
            self.assertGreater(valid.sum() / region.sum(), 0.85)
            error = np.abs(result.relative_depth[valid] - self.truth[valid])
            self.assertLess(float(np.median(error)), 0.035)
        self.assertEqual(result.all_in_focus.dtype, np.uint8)

    def test_flat_and_identical_stacks_have_no_confident_depth(self):
        flat = np.full((50, 60, 3), 128, np.uint8)
        for frames in ([flat] * 5, [self.stack.frames[5]] * 5):
            result = build_depth(frames, [0, 1, 2, 3, 4], align=False)
            self.assertFalse(result.valid.any())
            self.assertTrue(np.isnan(result.relative_depth).all())

    def test_reversing_sweep_preserves_focus_coordinates(self):
        a = build_depth(self.stack.frames, self.stack.focus_values, align=False)
        b = build_depth(self.stack.frames[::-1], self.stack.focus_values[::-1], align=False)
        both = a.valid & b.valid
        self.assertGreater(both.sum(), 1000)
        np.testing.assert_allclose(a.focus_value[both], b.focus_value[both], atol=0.001)
        np.testing.assert_allclose(a.relative_depth[both], 1 - b.relative_depth[both], atol=1e-5)

    def test_ecc_alignment_recovers_translation_and_masks_border(self):
        rng = np.random.default_rng(7)
        image = rng.integers(0, 255, (200, 320, 3), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (5, 5), 1)
        moved = cv2.warpAffine(image, np.float32([[1, 0, 4], [0, 1, -3]]), (320, 200))
        aligned, mask, info = align_frame(image, moved)
        self.assertTrue(info["ok"], info)
        self.assertFalse(mask.all())
        self.assertLess(np.abs(image[15:-15, 15:-15].astype(float)
                               - aligned[15:-15, 15:-15]).mean(), 3)

    def test_saved_stack_roundtrip_and_numeric_export(self):
        result = build_depth(self.stack.frames, self.stack.focus_values, align=False)
        with tempfile.TemporaryDirectory() as temporary:
            folder = save_stack(self.stack, Path(temporary) / "測試")
            loaded = load_stack(folder)
            np.testing.assert_array_equal(loaded.frames[3], self.stack.frames[3])
            self.assertEqual(loaded.focus_values, self.stack.focus_values)
            save_result(result, folder)
            depth16 = cv2.imdecode(np.fromfile(str(folder / "depth_16bit.png"), np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(depth16.dtype, np.uint16)
            self.assertTrue((depth16[~result.valid] == 0).all())
            decoded = (depth16[result.valid].astype(float) - 1) / 65534
            np.testing.assert_allclose(decoded, result.relative_depth[result.valid], atol=1 / 65534)
            manifest = json.loads((folder / "stack.json").read_text())
            manifest["images"][0] = "../outside.png"
            (folder / "stack.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_stack(folder)

    def test_validation_and_cancellation(self):
        with self.assertRaises(ValueError):
            build_depth(self.stack.frames, [0] * len(self.stack.frames))
        with self.assertRaises(InterruptedError):
            build_depth(self.stack.frames, self.stack.focus_values, cancelled=lambda: True)


if __name__ == "__main__":
    unittest.main()
