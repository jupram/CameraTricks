import json
import base64
from pathlib import Path
import tempfile
import unittest
import urllib.error
import urllib.request

import numpy as np
import cv2

from focusdepth.depth import DepthResult
from focusdepth.popout import PopoutPreview, build_popout_html, select_regions


def fixture():
    depth = np.full((160, 240), 0.75, np.float32)
    depth[35:130, 70:170] = 0.12
    # Missing face data should be inferred for the effect, not change the depth.
    depth[60:70, 100:110] = np.nan
    depth[10:25, 190:220] = np.nan
    for y, x in [(20, 30), (40, 210), (140, 200)]:
        depth[y, x] = 0.15
    valid = np.isfinite(depth)
    image = np.full((160, 240, 3), 150, np.uint8)
    image[35:130, 70:170] = (180, 120, 80)
    return DepthResult(depth, depth.copy(), np.ones_like(depth), valid, image, [], [])


class PopoutTests(unittest.TestCase):
    def test_small_background_classified_hole_borrows_original_photo_pixels(self):
        result = fixture()
        result.relative_depth[85:93, 115:123] = 0.9
        result.all_in_focus[85:93, 115:123] = (19, 73, 201)
        selection = select_regions(result)
        self.assertTrue(selection.mask[89, 119])
        # The measured map retains its original classification.
        self.assertAlmostEqual(float(result.relative_depth[89, 119]), 0.9, places=6)
        html = build_popout_html(result)
        data = json.loads(html.split('<script id="scene-data" type="application/json">', 1)[1].split('</script>', 1)[0])
        png = base64.b64decode(data["cutout"].split(",", 1)[1])
        cutout = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(cutout[89, 119], [19, 73, 201, 255])
        self.assertEqual(data["relief"][89 * data["gridWidth"] + 119], 1)

    def test_large_opening_with_background_evidence_stays_open(self):
        result = fixture()
        result.relative_depth[50:115, 85:150] = 0.9
        result.valid[50:115, 85:150] = True
        selection = select_regions(result)
        self.assertTrue(selection.mask[40, 75])
        self.assertFalse(selection.mask[80, 110])

    def test_large_region_is_selected_and_isolated_specks_are_removed(self):
        result = fixture()
        selection = select_regions(result)
        self.assertEqual(selection.region_count, 1)
        self.assertTrue(selection.mask[80, 110])
        self.assertTrue(selection.mask[65, 105])
        self.assertFalse(selection.mask[20, 30])
        self.assertFalse(selection.mask[15, 200])
        self.assertTrue(np.isnan(result.relative_depth[65, 105]))
        self.assertTrue(np.isfinite(selection.soft_mask).all())

    def test_reverse_uses_the_current_blue_end_of_the_sweep(self):
        result = fixture()
        result.relative_depth = 1 - result.relative_depth
        self.assertFalse(select_regions(result).mask[80, 110])
        self.assertTrue(select_regions(result, reverse=True).mask[80, 110])

    def test_unknown_depth_does_not_become_foreground(self):
        result = fixture()
        result.relative_depth[:] = np.nan
        result.valid[:] = False
        self.assertFalse(select_regions(result).mask.any())
        with self.assertRaisesRegex(ValueError, "No large"):
            build_popout_html(result)

    def test_viewer_is_self_contained_and_building_it_writes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            before = set(Path(directory).iterdir())
            html = build_popout_html(fixture())
            self.assertEqual(set(Path(directory).iterdir()), before)
        self.assertNotIn("__SCENE_DATA__", html)
        self.assertNotIn("__IMPORT_MAP__", html)
        self.assertNotIn("<script src=", html)
        import_map = json.loads(html.split('<script type="importmap">', 1)[1].split('</script>', 1)[0])
        self.assertTrue(all(value.startswith("data:text/javascript;base64,")
                            for value in import_map["imports"].values()))
        data = json.loads(html.split('<script id="scene-data" type="application/json">', 1)[1].split('</script>', 1)[0])
        self.assertEqual(data["regions"], 1)
        self.assertEqual(len(data["relief"]), data["gridWidth"] * data["gridHeight"])

    def test_loopback_preview_serves_only_memory_and_disallows_other_paths(self):
        preview = PopoutPreview()
        try:
            url = preview.show("<html>memory only</html>")
            with urllib.request.urlopen(url, timeout=3) as response:
                self.assertEqual(response.read(), b"<html>memory only</html>")
                self.assertEqual(response.headers["Cache-Control"], "no-store")
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(url.rsplit('/', 1)[0] + '/README.md', timeout=3)
            self.assertEqual(error.exception.code, 404)
        finally:
            preview.close()


if __name__ == "__main__":
    unittest.main()
