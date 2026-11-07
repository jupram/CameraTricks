from pathlib import Path
import base64
import json
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from focusdepth.demo import make_demo
from focusdepth.gui import Worker
from focusdepth.storage import save_stack


OPTIONS = {"align": False, "window": 15, "min_confidence": 0.12}


class SessionSavingTests(unittest.TestCase):
    def test_3d_preview_and_export_use_sharpest_composite_instead_of_middle_slice(self):
        stack, _ = make_demo(width=160, height=100)
        with tempfile.TemporaryDirectory() as directory:
            worker = Worker(directory)
            try:
                with patch("focusdepth.gui.make_demo", return_value=(stack, None)):
                    worker.handle("demo", {"options": OPTIONS})
                # Make the old middle-slice source conspicuously wrong after
                # processing. Both rendering paths must retain the sharp composite.
                worker.stack.frames[len(stack.frames) // 2][:] = 0
                expected = worker.result.all_in_focus[50, 20].copy()
                self.assertGreater(int(expected.sum()), 0)
                view_options = {"cutoff": 0.26, "min_area_fraction": 0.006, "reverse": False}
                worker.handle("popout", {"options": view_options})
                exported = Path(directory) / "view.html"
                worker.handle("save-popout", {"options": view_options, "path": exported})
                for html in (worker.popout_preview.document.decode("utf-8"), exported.read_text(encoding="utf-8")):
                    data = json.loads(html.split('<script id="scene-data" type="application/json">', 1)[1].split('</script>', 1)[0])
                    png = base64.b64decode(data["cutout"].split(",", 1)[1])
                    cutout = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
                    np.testing.assert_array_equal(cutout[50, 20, :3], expected)
                    self.assertEqual(cutout[50, 20, 3], 255)
            finally:
                if worker.popout_preview is not None:
                    worker.popout_preview.close()

    def test_demo_capture_and_reprocessing_do_not_create_files(self):
        stack, _ = make_demo(width=160, height=100)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "must-not-be-created"
            worker = Worker(target)
            with patch("focusdepth.gui.make_demo", return_value=(stack, None)):
                worker.handle("demo", {"options": OPTIONS})
            self.assertIsNotNone(worker.result)
            worker.handle("process", {"options": OPTIONS})
            with patch.object(worker.camera, "sweep", return_value=stack):
                from focusdepth.camera import SweepSettings
                worker.handle("capture", {"sweep": SweepSettings(), "options": OPTIONS})
            self.assertIsNone(worker.folder)
            self.assertIsNotNone(worker.result)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_region_processing_keeps_captures_labels_and_results_in_memory(self):
        stack, _ = make_demo(width=160, height=100)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "must-not-be-created"
            worker = Worker(target)
            with patch("focusdepth.gui.make_demo", return_value=(stack, None)):
                worker.handle("demo", {"options": {**OPTIONS, "method": "regions", "region_size": 24}})
            self.assertEqual(worker.result.mode, "regions")
            self.assertIsNotNone(worker.result.region_labels)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_explicit_save_persists_photos_and_depth(self):
        stack, _ = make_demo(width=160, height=100)
        with tempfile.TemporaryDirectory() as directory:
            worker = Worker(directory)
            with patch("focusdepth.gui.make_demo", return_value=(stack, None)):
                worker.handle("demo", {"options": OPTIONS})
            worker.handle("save", {"output": directory})
            self.assertTrue((worker.folder / "stack.json").is_file())
            self.assertTrue((worker.folder / "relative_depth.npy").is_file())
            self.assertEqual(len(list((worker.folder / "slices").glob("*.png"))), len(stack.frames))

    def test_loading_a_stack_does_not_overwrite_its_saved_results(self):
        stack, _ = make_demo(width=160, height=100)
        with tempfile.TemporaryDirectory() as directory:
            folder = save_stack(stack, directory)
            sentinel = folder / "result.json"
            sentinel.write_text("original results")
            worker = Worker(directory)
            worker.handle("load", {"folder": folder, "options": OPTIONS})
            self.assertEqual(sentinel.read_text(), "original results")
            self.assertFalse((folder / "depth_color.png").exists())


if __name__ == "__main__":
    unittest.main()
