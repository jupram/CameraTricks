import ctypes as ct
import sys
import threading
import unittest

from focusdepth.camera import Camera, SweepSettings
from focusdepth.windows_focus import DirectShowFocus, FocusRange, HRESULT, LONG, PLONG, PTR
from test_camera import DirectShowCapture


class FocusRangeTests(unittest.TestCase):
    def test_snaps_off_step_values_and_clamps_endpoints(self):
        limits = FocusRange(0, 250, 5, 125)
        self.assertEqual(limits.snap(128), 130)
        self.assertEqual(limits.snap(10.625), 10)
        self.assertEqual(limits.snap(255), 250)
        self.assertEqual(limits.snap(-1), 0)
        self.assertEqual(FocusRange(10, 255, 10, 120).snap(255), 250)
        with self.assertRaises(ValueError):
            limits.snap(float("nan"))


class NativeFocusFake:
    def __init__(self):
        self.range = FocusRange(0, 250, 5, 125)
        self.value, self.flags = 100, 3
        self.commands = []

    def set(self, value, *, auto=False):
        if value % 5 or not 0 <= value <= 250:
            raise OSError("Driver rejected an invalid focus step.")
        self.value, self.flags = int(value), 1 if auto else 2
        self.commands.append((self.value, self.flags))
        return self.value

    def get(self):
        return self.value, self.flags


class NativeCameraTests(unittest.TestCase):
    def camera(self):
        camera = Camera()
        # Simulate a device whose OpenCV focus writes fail because flags=0.
        camera.capture = DirectShowCapture(reject=True)
        camera.native_focus = NativeFocusFake()
        camera.focus_range = camera.native_focus.range
        return camera

    def test_native_path_succeeds_when_opencv_setter_rejects(self):
        camera = self.camera()
        self.assertEqual(camera.manual_focus(128), 130)
        self.assertEqual(camera.native_focus.commands[-1], (130, 2))
        self.assertEqual(camera.focus_commands[-1]["commanded"], 130)
        self.assertEqual(camera.capture.auto_writes, [])

    def test_default_sweep_uses_only_supported_positions_and_restores(self):
        camera = self.camera()
        stack = camera.sweep(SweepSettings(settle_seconds=0, samples=1, discard_frames=0))
        self.assertEqual(len(stack.frames), 25)
        self.assertEqual(stack.focus_values[0], 0)
        self.assertEqual(stack.focus_values[-1], 250)
        self.assertTrue(all(value % 5 == 0 for value in stack.focus_values))
        self.assertEqual(camera.native_focus.commands[-1], (100, 1))

    def test_quantized_sweep_deduplicates_commands_before_capture(self):
        camera = self.camera()
        stack = camera.sweep(SweepSettings(start=100, end=110, steps=25,
                                          settle_seconds=0, samples=1, discard_frames=0))
        self.assertEqual(stack.focus_values, [100, 105, 110])
        self.assertEqual(camera.capture.reads, 3)

    def test_narrow_sweep_rejected_before_camera_state_changes(self):
        camera = self.camera()
        with self.assertRaisesRegex(ValueError, "fewer than three"):
            camera.sweep(SweepSettings(start=100, end=102))
        self.assertEqual(camera.native_focus.commands, [])

    def test_reverse_sweep_and_cancellation_restore_original_auto_mode(self):
        camera = self.camera()
        stack = camera.sweep(SweepSettings(start=250, end=0, steps=5,
                                          settle_seconds=0, samples=1, discard_frames=0))
        self.assertTrue(all(a > b for a, b in zip(stack.focus_values, stack.focus_values[1:])))
        with self.assertRaises(InterruptedError):
            camera.sweep(SweepSettings(settle_seconds=0, samples=1),
                         cancelled=lambda: camera.capture.reads > 5)
        self.assertEqual(camera.native_focus.commands[-1], (100, 1))


@unittest.skipUnless(sys.platform == "win32", "Windows COM ABI")
class NativeAbiTests(unittest.TestCase):
    def test_i_am_camera_control_vtable_and_explicit_mode_flags(self):
        # Exercise the actual ctypes COM call, without requiring camera hardware.
        commands = []

        @ct.WINFUNCTYPE(HRESULT, PTR, LONG, LONG, LONG)
        def set_focus(this, prop, value, flags):
            commands.append((prop, value, flags))
            return 0

        @ct.WINFUNCTYPE(HRESULT, PTR, LONG, PLONG, PLONG)
        def get_focus(this, prop, value, flags):
            value[0], flags[0] = 125, 2
            return 0

        table = (PTR * 6)()
        table[4], table[5] = ct.cast(set_focus, PTR), ct.cast(get_focus, PTR)

        class ComObject(ct.Structure):
            _fields_ = [("vtable", ct.POINTER(PTR))]

        instance = ComObject(ct.cast(table, ct.POINTER(PTR)))
        native = DirectShowFocus.__new__(DirectShowFocus)
        native.control = ct.cast(ct.pointer(instance), PTR)
        native.thread = threading.get_ident()
        native.range = FocusRange(0, 250, 5, 125)
        self.assertEqual(native.get(), (125, 2))
        self.assertEqual(native.set(128), 130)
        native.set(125, auto=True)
        self.assertEqual(commands, [(6, 130, 2), (6, 125, 1)])


if __name__ == "__main__":
    unittest.main()
