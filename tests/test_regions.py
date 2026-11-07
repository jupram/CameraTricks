from pathlib import Path
import tempfile
import unittest

import numpy as np

from focusdepth.demo import make_demo
from focusdepth.depth import build_depth
from focusdepth.regions import edge_regions, pool_focus_curves, merge_matching_regions
from focusdepth.storage import save_result


class RegionDepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack, cls.truth = make_demo(width=320, height=200)
        cls.result = build_depth(cls.stack.frames, cls.stack.focus_values,
                                  align=False, method="regions", region_size=24)

    def test_recovers_known_planes_with_consistent_depth_within_regions(self):
        result = self.result
        self.assertEqual(result.mode, "regions")
        for j in range(4):
            interior = np.zeros(self.truth.shape, bool)
            interior[25:-25, j * 80 + 20:(j + 1) * 80 - 20] = True
            valid = interior & result.valid
            self.assertGreater(valid.sum() / interior.sum(), 0.8)
            self.assertLess(float(np.median(np.abs(result.relative_depth[valid] - self.truth[valid]))), 0.035)
        for label in np.unique(result.region_labels[result.valid]):
            values = result.relative_depth[(result.region_labels == label) & result.valid]
            self.assertLess(float(np.ptp(values)), 1e-6)

    def test_each_reliable_region_texture_comes_from_one_sharp_frame(self):
        result = self.result
        for label in np.unique(result.region_labels[result.valid]):
            mask = (result.region_labels == label) & result.valid
            self.assertTrue(any(np.array_equal(result.all_in_focus[mask], frame[mask])
                                for frame in self.stack.frames))

    def test_watershed_follows_a_strong_color_boundary_and_fills_its_ridges(self):
        image = np.zeros((120, 200, 3), np.uint8)
        image[:, :100] = (30, 40, 220)
        image[:, 100:] = (220, 40, 30)
        labels = edge_regions(image, size=24)
        self.assertEqual(labels.dtype, np.int32)
        self.assertTrue((labels > 0).all())
        crossing = np.intersect1d(np.unique(labels[5:-5, :96]), np.unique(labels[5:-5, 104:]))
        self.assertEqual(len(crossing), 0)

    def test_pooling_resists_a_small_extremely_sharp_outlier(self):
        labels = np.ones((120, 160), np.int32)
        curve = np.array([0.1, 0.2, 0.4, 0.7, 1, 0.7, 0.4, 0.2, 0.1], np.float32)
        scores = [np.full(labels.shape, value, np.float32) for value in curve]
        scores[1][50:65, 70:85] = 1000
        # A naive average is dominated by the outlier; region consensus must not be.
        self.assertEqual(np.argmax([score.mean() for score in scores]), 1)
        curves, _, supported = pool_focus_curves(scores, labels, np.ones(labels.shape, bool),
                                                 np.maximum.reduce(scores), 15)
        self.assertTrue(supported[1])
        self.assertEqual(np.argmax(curves[:, 1]), 4)

    def test_merging_cannot_chain_a_near_to_far_gradient_into_one_region(self):
        labels = np.repeat(np.arange(1, 5, dtype=np.int32)[None, :], 40, axis=0)
        labels = np.repeat(labels, 20, axis=1)
        centres = np.array([0, 4, 5, 6, 7])
        curves = np.exp(-((np.arange(13)[:, None] - centres[None, :]) / 8) ** 2).astype(np.float32)
        curves[:, 0] = 0
        weights = np.array([0, 1, 1, 1, 1], float)
        supported = np.array([False, True, True, True, True])
        merged_labels, _, _, merges = merge_matching_regions(labels, curves, weights, supported, 0.001)
        self.assertGreater(merges, 0)
        self.assertGreaterEqual(merged_labels.max(), 2)
        for group in np.unique(merged_labels):
            original = np.unique(labels[merged_labels == group])
            self.assertLessEqual(int(np.ptp(centres[original])), 1)

    def test_flat_regions_remain_unknown_and_coverage_borders_stay_invalid(self):
        image = np.full((64, 80, 3), 128, np.uint8)
        flat = build_depth([image] * 5, [0, 1, 2, 3, 4], method="regions", align=False)
        self.assertFalse(flat.valid.any())
        self.assertTrue(np.isnan(flat.relative_depth).all())
        self.assertFalse(self.result.valid[:9].any())
        self.assertFalse(self.result.valid[:, :9].any())

    def test_reversed_sweep_preserves_actual_focus_coordinates(self):
        result = build_depth(self.stack.frames[::-1], self.stack.focus_values[::-1],
                             method="regions", region_size=24, align=False)
        both = self.result.valid & result.valid
        self.assertGreater(both.sum(), 1000)
        np.testing.assert_allclose(self.result.focus_value[both], result.focus_value[both], atol=0.001)
        np.testing.assert_allclose(self.result.relative_depth[both], 1 - result.relative_depth[both], atol=1e-5)

    def test_region_exports_are_opt_in_and_retain_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertEqual(list(folder.iterdir()), [])
            save_result(self.result, folder)
            np.testing.assert_array_equal(np.load(folder / "region_labels.npy"), self.result.region_labels)
            self.assertTrue((folder / "regions.png").is_file())

    def test_validation_and_region_stage_cancellation(self):
        with self.assertRaises(ValueError):
            build_depth(self.stack.frames, self.stack.focus_values, method="unknown")
        with self.assertRaises(ValueError):
            build_depth(self.stack.frames, self.stack.focus_values, method="regions", region_size=0)
        reached_regions = False

        def progress(done, total, message):
            nonlocal reached_regions
            reached_regions = message.startswith("Segmenting")

        with self.assertRaises(InterruptedError):
            build_depth(self.stack.frames, self.stack.focus_values, method="regions", align=False,
                        progress=progress, cancelled=lambda: reached_regions)


if __name__ == "__main__":
    unittest.main()
