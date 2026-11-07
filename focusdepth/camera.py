"""OpenCV camera ownership and manual-focus sweep capture."""
from dataclasses import dataclass, asdict
import math
import sys
import time
from typing import Callable

import cv2
import numpy as np

from .windows_focus import DirectShowFocus


BACKENDS = {"Auto": cv2.CAP_ANY, "DirectShow": cv2.CAP_DSHOW,
            "Media Foundation": cv2.CAP_MSMF, "V4L2": cv2.CAP_V4L2}


def autofocus_enabled(value: float, backend: str) -> bool | None:
    """Normalize backend-specific readback; None means an unknown mode.

    OpenCV DirectShow returns CameraControlFlags, not a boolean: bit 1 is
    Auto and bit 2 is Manual. Its setter still expects the boolean 0/1.
    Other backends (including MSMF) expose autofocus as a boolean.
    """
    if not math.isfinite(value) or value < 0:
        return None
    if backend.upper() == "DSHOW":
        if value != int(value):
            return None
        flags = int(value)
        if flags & 1:
            return True
        if flags & 2:
            return False
        return None
    if value in (0, 1):
        return bool(value)
    return None


@dataclass
class SweepSettings:
    start: float = 0
    end: float = 255
    steps: int = 25
    settle_seconds: float = 0.4
    samples: int = 3
    discard_frames: int = 3

    def validate(self):
        if not all(math.isfinite(x) for x in (self.start, self.end, self.settle_seconds)):
            raise ValueError("Focus settings must be finite.")
        if self.start == self.end or not 3 <= self.steps <= 100:
            raise ValueError("Use different sweep endpoints and 3–100 steps.")
        if not 0 <= self.settle_seconds <= 10 or not 1 <= self.samples <= 9:
            raise ValueError("Settle time must be 0–10 seconds; samples 1–9.")
        if not 0 <= self.discard_frames <= 30:
            raise ValueError("Discard frames must be 0–30.")


@dataclass
class CapturedStack:
    frames: list[np.ndarray]
    focus_values: list[float]
    metadata: dict


class Camera:
    def __init__(self):
        self.capture = None
        self.native_focus = None
        self.focus_range = None
        self.native_error = None
        self.focus_commands = []
        self.restore_errors = []

    def open(self, index=0, backend="Auto", width=1280, height=720):
        self.close()
        self.native_error = None
        self.focus_commands = []
        self.restore_errors = []
        if backend not in BACKENDS:
            raise ValueError("Unknown camera backend.")
        preferred = "DirectShow" if sys.platform == "win32" and backend == "Auto" else backend
        options = [preferred] + (["Auto"] if preferred != backend else [])
        for choice in options:
            cap = cv2.VideoCapture(index, BACKENDS[choice])
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.capture = cap
                try:
                    frame = self.read()
                    if sys.platform == "win32" and cap.getBackendName().upper() == "DSHOW":
                        try:
                            self.native_focus = DirectShowFocus(index)
                            self.native_focus.get()
                            self.focus_range = self.native_focus.range
                        except (OSError, ValueError) as error:
                            self.native_error = str(error)
                            if self.native_focus is not None:
                                self.native_focus.close()
                                self.native_focus = None
                    raw_auto = self.get_autofocus()
                    return {"backend": cap.getBackendName(), "width": frame.shape[1],
                            "height": frame.shape[0], "focus": self.get_focus(),
                            "autofocus": raw_auto,
                            "autofocus_enabled": autofocus_enabled(raw_auto, cap.getBackendName()),
                            "focus_range": asdict(self.focus_range) if self.focus_range else None,
                            "focus_control": "Windows native" if self.native_focus else "OpenCV",
                            "native_error": self.native_error}
                except (RuntimeError, OSError):
                    self.close()
            else:
                cap.release()
        raise RuntimeError("Cannot open camera. Check camera index, Windows camera permissions, "
                           "and close other apps using it. Try another backend.")

    def read(self):
        if self.capture is None:
            raise RuntimeError("Connect a camera first.")
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError("Camera stopped delivering frames.")
        return frame

    def get_focus(self):
        if self.capture is None:
            raise RuntimeError("Connect a camera first.")
        if self.native_focus:
            return float(self.native_focus.get()[0])
        return float(self.capture.get(cv2.CAP_PROP_FOCUS))

    def get_autofocus(self):
        if self.capture is None:
            raise RuntimeError("Connect a camera first.")
        if self.native_focus:
            return float(self.native_focus.get()[1])
        return float(self.capture.get(cv2.CAP_PROP_AUTOFOCUS))

    def diagnostics(self):
        report = {"opencv_version": cv2.__version__, "native_error": self.native_error,
                  "focus_range": asdict(self.focus_range) if self.focus_range else None,
                  "control_path": "Windows IAMCameraControl" if self.native_focus else "OpenCV",
                  "recent_focus_commands": self.focus_commands[-40:],
                  "restore_errors": self.restore_errors}
        if self.capture is not None:
            report["backend"] = self.capture.getBackendName()
            try:
                report["focus"] = self.get_focus()
                report["autofocus_raw"] = self.get_autofocus()
            except (OSError, RuntimeError) as error:
                report["readback_error"] = str(error)
        return report

    def manual_focus(self, value: float):
        if self.capture is None:
            raise RuntimeError("Connect a camera first.")
        if not math.isfinite(value):
            raise ValueError("Focus must be finite.")
        backend = self.capture.getBackendName()
        commanded = self.focus_range.snap(value) if self.focus_range else value
        command = {"requested": float(value), "commanded": float(commanded), "ok": False}
        self.focus_commands.append(command)
        self.focus_commands = self.focus_commands[-40:]
        if self.native_focus:
            try:
                self.native_focus.set(commanded, auto=False)
            except OSError as error:
                command["error"] = str(error)
                raise RuntimeError(f"Windows rejected manual focus {commanded:g}: {error}") from error
        else:
            if not self.capture.set(cv2.CAP_PROP_AUTOFOCUS, 0):
                raise RuntimeError(f"Driver rejected disabling autofocus (backend {backend}). "
                                   "Try another backend or the camera driver controls.")
            # DSHOW values are integer control units. Exact step snapping is
            # performed whenever Windows can expose the driver's focus range.
            if backend.upper() == "DSHOW":
                commanded = int(round(commanded))
                command["commanded"] = commanded
            if not self.capture.set(cv2.CAP_PROP_FOCUS, commanded):
                detail = f" Native control unavailable: {self.native_error}" if self.native_error else ""
                raise RuntimeError(f"Driver rejected manual focus {commanded:g} "
                                   f"(requested {value:g}, backend {backend}). "
                                   "This can be a mode-flag, range or step-size problem; "
                                   "it does not prove the camera is fixed-focus. "
                                   "Try Media Foundation or the camera driver controls." + detail)
        raw_auto = self.get_autofocus()
        auto = autofocus_enabled(raw_auto, backend)
        if auto is not False:
            reason = "Autofocus remains enabled" if auto is True else "Cannot verify manual focus mode"
            raise RuntimeError(f"{reason} (backend {backend}, autofocus readback {raw_auto:g}). "
                               "Try another backend or disable autofocus in the camera's driver controls.")
        command["ok"] = True
        command["readback"] = self.get_focus()
        return command["readback"]

    def sweep(self, settings: SweepSettings, progress: Callable | None = None,
              cancelled: Callable | None = None, on_frame: Callable | None = None):
        settings.validate()
        if self.capture is None:
            raise RuntimeError("Connect a camera first.")
        cap = self.capture
        old_auto = autofocus_enabled(self.get_autofocus(), cap.getBackendName())
        old_focus = self.get_focus()
        frames, records = [], []
        requested = np.linspace(settings.start, settings.end, settings.steps)
        commanded = np.array([self.focus_range.snap(v) for v in requested]) if self.focus_range else requested
        if self.focus_range:
            keep = np.r_[True, np.diff(commanded) != 0]
            requested, commanded = requested[keep], commanded[keep]
            if len(commanded) < 3:
                raise ValueError("Sweep covers fewer than three supported focus positions. Widen the range.")

        def check():
            if cancelled and cancelled():
                raise InterruptedError("Capture cancelled.")

        try:
            for i, (value, target) in enumerate(zip(requested, commanded)):
                check()
                self.manual_focus(float(target))
                deadline = time.monotonic() + settings.settle_seconds
                # Read throughout settling so old buffered frames are flushed.
                while time.monotonic() < deadline:
                    check()
                    self.read()
                for _ in range(settings.discard_frames):
                    check()
                    self.read()
                samples = []
                for _ in range(settings.samples):
                    check()
                    samples.append(self.read())
                frame = np.median(np.stack(samples), axis=0).astype(np.uint8)
                readback = self.get_focus()
                if not math.isfinite(readback):
                    raise RuntimeError("Camera returned non-finite focus readback.")
                frames.append(frame)
                records.append({"requested": float(value), "commanded": float(target), "readback": readback,
                                "time": time.time()})
                if on_frame:
                    on_frame(frame)
                if progress:
                    progress(i + 1, len(commanded), f"Captured {i + 1}/{len(commanded)} · focus {readback:g}")
            readbacks = np.array([r["readback"] for r in records])
            if len(np.unique(readbacks)) < 3:
                raise RuntimeError("Focus readback did not change across at least three positions. "
                                   "The camera may be fixed-focus, the driver may ignore commands, "
                                   "or the sweep range may be too narrow.")
            direction = np.sign(settings.end - settings.start)
            if np.any(np.diff(readbacks) * direction < 0):
                raise RuntimeError("Focus readback was not monotonic; increase lens settling time.")
            # Coarse lens control can quantize different requests to the same position.
            keep = np.r_[True, np.diff(readbacks) != 0]
            frames = [f for f, k in zip(frames, keep) if k]
            actual_values = readbacks[keep].tolist()
            return CapturedStack(frames, actual_values,
                                 {"source": "camera", "settings": asdict(settings),
                                  "backend": cap.getBackendName(), "positions": records,
                                  "kept_positions": np.flatnonzero(keep).tolist(),
                                  "focus_control": self.diagnostics(),
                                  "note": "Readback is driver-reported; verify optical lens movement visually."})
        finally:
            # Try both restores independently and preserve the original error.
            try:
                if self.native_focus:
                    self.native_focus.set(old_focus, auto=False)
                elif not cap.set(cv2.CAP_PROP_FOCUS, old_focus):
                    self.restore_errors.append("Driver rejected restoring the original focus value.")
            except OSError as error:
                self.restore_errors.append(str(error))
            if old_auto is not None:
                try:
                    if self.native_focus:
                        self.native_focus.set(old_focus, auto=old_auto)
                    elif not cap.set(cv2.CAP_PROP_AUTOFOCUS, int(old_auto)):
                        self.restore_errors.append("Driver rejected restoring the original autofocus mode.")
                except OSError as error:
                    self.restore_errors.append(str(error))

    def close(self):
        if self.native_focus is not None:
            self.native_focus.close()
            self.native_focus = None
        self.focus_range = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None
