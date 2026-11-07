import unittest

import cv2
import numpy as np

from focusdepth.camera import Camera, SweepSettings, autofocus_enabled


class FakeCapture:
    def __init__(self, *, ignored=False, reject=False, quantize=0, fail_after=None):
        self.properties = {cv2.CAP_PROP_FOCUS: 42, cv2.CAP_PROP_AUTOFOCUS: 1}
        self.ignored, self.reject, self.quantize = ignored, reject, quantize
        self.reads, self.fail_after = 0, fail_after

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FOCUS and self.reject:
            return False
        if not (prop == cv2.CAP_PROP_FOCUS and self.ignored):
            self.properties[prop] = round(value / self.quantize) * self.quantize if self.quantize and prop == cv2.CAP_PROP_FOCUS else value
        return True

    def get(self, prop):
        return self.properties.get(prop, 0)

    def read(self):
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            return False, None
        return True, np.full((30, 40, 3), self.reads % 255, np.uint8)

    def getBackendName(self):
        return "TEST"


class CameraTests(unittest.TestCase):
    def sweep(self, fake, **kwargs):
        camera = Camera()
        camera.capture = fake
        settings = SweepSettings(start=0, end=100, steps=5, settle_seconds=0,
                                 samples=1, discard_frames=0)
        return camera.sweep(settings, **kwargs)

    def test_sweep_restores_focus_and_autofocus(self):
        fake = FakeCapture()
        stack = self.sweep(fake)
        self.assertEqual(stack.focus_values, [0, 25, 50, 75, 100])
        self.assertEqual(fake.get(cv2.CAP_PROP_AUTOFOCUS), 1)
        self.assertEqual(fake.get(cv2.CAP_PROP_FOCUS), 42)

    def test_ignored_focus_cannot_silently_succeed(self):
        with self.assertRaisesRegex(RuntimeError, "did not change"):
            self.sweep(FakeCapture(ignored=True))

    def test_rejected_focus_fails(self):
        fake = FakeCapture(reject=True)
        with self.assertRaisesRegex(RuntimeError, "rejected manual focus"):
            self.sweep(fake)
        self.assertEqual(fake.get(cv2.CAP_PROP_AUTOFOCUS), 1)

    def test_quantized_positions_are_deduplicated(self):
        stack = self.sweep(FakeCapture(quantize=50))
        self.assertEqual(stack.focus_values, [0, 50, 100])
        self.assertEqual(len(stack.frames), 3)

    def test_disconnect_restores_controls(self):
        fake = FakeCapture(fail_after=2)
        with self.assertRaisesRegex(RuntimeError, "stopped delivering"):
            self.sweep(fake)
        self.assertEqual(fake.get(cv2.CAP_PROP_AUTOFOCUS), 1)
        self.assertEqual(fake.get(cv2.CAP_PROP_FOCUS), 42)

    def test_cancellation_restores_controls(self):
        fake = FakeCapture()
        with self.assertRaises(InterruptedError):
            self.sweep(fake, cancelled=lambda: True)
        self.assertEqual(fake.get(cv2.CAP_PROP_AUTOFOCUS), 1)


class DirectShowCapture(FakeCapture):
    """Match OpenCV's asymmetric flag getter and boolean setter exactly."""
    def __init__(self, *, initial_auto=True, stuck_auto=False, **kwargs):
        super().__init__(**kwargs)
        self.properties[cv2.CAP_PROP_AUTOFOCUS] = 3 if initial_auto else 2
        self.stuck_auto = stuck_auto
        self.auto_writes = []

    def getBackendName(self):
        return "DSHOW"

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_AUTOFOCUS:
            self.auto_writes.append(value)
            if not self.stuck_auto:
                self.properties[prop] = 3 if round(value) == 1 else 2
            return True
        return super().set(prop, value)


class DirectShowTests(unittest.TestCase):
    sweep = CameraTests.sweep

    def test_mode_readback_is_backend_specific(self):
        self.assertIs(autofocus_enabled(2, "DSHOW"), False)
        self.assertIs(autofocus_enabled(3, "DSHOW"), True)
        self.assertIs(autofocus_enabled(1, "DSHOW"), True)
        self.assertIsNone(autofocus_enabled(0, "DSHOW"))
        self.assertIs(autofocus_enabled(0, "MSMF"), False)
        self.assertIs(autofocus_enabled(1, "MSMF"), True)
        self.assertIsNone(autofocus_enabled(2, "MSMF"))
        self.assertIsNone(autofocus_enabled(float("nan"), "DSHOW"))
        self.assertIsNone(autofocus_enabled(-1, "DSHOW"))

    def test_manual_flag_does_not_block_sweep_and_auto_is_restored(self):
        fake = DirectShowCapture()
        stack = self.sweep(fake)
        self.assertEqual(stack.focus_values, [0, 25, 50, 75, 100])
        self.assertEqual(fake.get(cv2.CAP_PROP_AUTOFOCUS), 3)
        self.assertEqual(fake.get(cv2.CAP_PROP_FOCUS), 42)
        self.assertEqual(fake.auto_writes[-1], 1)
        self.assertTrue(all(value in (0, 1) for value in fake.auto_writes))

    def test_original_manual_mode_is_restored_as_boolean_zero(self):
        fake = DirectShowCapture(initial_auto=False)
        self.sweep(fake)
        self.assertEqual(fake.get(cv2.CAP_PROP_AUTOFOCUS), 2)
        self.assertEqual(fake.auto_writes[-1], 0)

    def test_genuinely_stuck_autofocus_is_not_bypassed(self):
        fake = DirectShowCapture(stuck_auto=True)
        with self.assertRaisesRegex(RuntimeError, "Autofocus remains enabled.*DSHOW.*3"):
            self.sweep(fake)

    def test_cancelled_dshow_sweep_restores_auto(self):
        fake = DirectShowCapture()
        with self.assertRaises(InterruptedError):
            self.sweep(fake, cancelled=lambda: fake.reads >= 1)
        self.assertEqual(fake.get(cv2.CAP_PROP_AUTOFOCUS), 3)
        self.assertEqual(fake.auto_writes[-1], 1)


if __name__ == "__main__":
    unittest.main()
