"""Native DirectShow focus control with explicit mode flags and driver limits.

OpenCV's DSHOW focus setter passes flags=0. Some UVC drivers require
CameraControl_Flags_Manual=2. This bridge uses the documented IAMCameraControl
interface; it never opens a video stream or changes camera privacy permissions.
All COM pointers belong to the thread that opens this object.
"""
from dataclasses import dataclass
import ctypes as ct
import math
import sys
import threading
from uuid import UUID


@dataclass(frozen=True)
class FocusRange:
    minimum: int
    maximum: int
    step: int
    default: int
    capabilities: int = 3

    def __post_init__(self):
        if self.maximum < self.minimum or self.step <= 0:
            raise ValueError("Invalid focus range reported by driver.")

    def snap(self, value: float) -> int:
        if not math.isfinite(value):
            raise ValueError("Focus must be finite.")
        last_step = (self.maximum - self.minimum) // self.step
        index = max(0, min(last_step, int(math.floor((value - self.minimum) / self.step + 0.5))))
        return self.minimum + index * self.step


class _GUID(ct.Structure):
    _fields_ = [("data1", ct.c_uint32), ("data2", ct.c_uint16),
                ("data3", ct.c_uint16), ("data4", ct.c_uint8 * 8)]

    @classmethod
    def make(cls, value):
        return cls.from_buffer_copy(UUID(value).bytes_le)


HRESULT = ct.c_int32
LONG = ct.c_int32
ULONG = ct.c_uint32
PTR = ct.c_void_p
PPTR = ct.POINTER(PTR)
PGUID = ct.POINTER(_GUID)
PLONG = ct.POINTER(LONG)


def _check(result, operation):
    if result < 0:
        raise OSError(f"{operation} failed (HRESULT 0x{result & 0xffffffff:08X}).")


def _call(pointer, slot, types, *args):
    vtable = ct.cast(pointer, ct.POINTER(ct.POINTER(PTR))).contents
    method = ct.WINFUNCTYPE(HRESULT, PTR, *types)(vtable[slot])
    return method(pointer, *args)


def _release(pointer):
    if pointer.value:
        _call(pointer, 2, ())
        pointer.value = None


class DirectShowFocus:
    def __init__(self, camera_index: int):
        if sys.platform != "win32":
            raise OSError("Native DirectShow control requires Windows.")
        if camera_index < 0:
            raise ValueError("Camera index must be nonnegative.")
        self.thread = threading.get_ident()
        self.control = PTR()
        self.owns_com = False
        self.ole = ct.WinDLL("ole32")
        self.ole.CoInitializeEx.argtypes = [PTR, ULONG]
        self.ole.CoInitializeEx.restype = HRESULT
        self.ole.CoCreateInstance.argtypes = [PGUID, PTR, ULONG, PGUID, PPTR]
        self.ole.CoCreateInstance.restype = HRESULT
        self.ole.CoUninitialize.argtypes = []
        self.ole.CoUninitialize.restype = None
        status = self.ole.CoInitializeEx(None, 2)
        # An already initialized MTA is usable; do not balance someone else's init.
        if (status & 0xffffffff) != 0x80010106:  # RPC_E_CHANGED_MODE
            _check(status, "Initialize camera control")
            self.owns_com = True
        devices, enumeration, moniker, camera_filter = PTR(), PTR(), PTR(), PTR()
        try:
            system = _GUID.make("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")
            device_iid = _GUID.make("29840822-5B84-11D0-BD3B-00A0C911CE86")
            category = _GUID.make("860BB310-5D01-11D0-BD3B-00A0C911CE86")
            filter_iid = _GUID.make("56A86895-0AD4-11CE-B03A-0020AF0BA770")
            control_iid = _GUID.make("C6E13370-30AC-11D0-A18C-00A0C9118956")
            _check(self.ole.CoCreateInstance(ct.byref(system), None, 1, ct.byref(device_iid),
                                              ct.byref(devices)), "Create camera enumerator")
            status = _call(devices, 3, (PGUID, PPTR, ULONG), ct.byref(category),
                           ct.byref(enumeration), 0)
            _check(status, "Enumerate cameras")
            if status != 0 or not enumeration.value:
                raise OSError("No DirectShow cameras found.")
            # Match OpenCV DSHOW's ordinal in the same device category.
            for index in range(camera_index + 1):
                _release(moniker)
                fetched = ULONG()
                status = _call(enumeration, 3, (ULONG, PPTR, ct.POINTER(ULONG)),
                               1, ct.byref(moniker), ct.byref(fetched))
                _check(status, "Select camera")
                if status != 0 or fetched.value != 1:
                    raise OSError(f"DirectShow camera index {camera_index} was not found.")
            # IMoniker::BindToObject is vtable slot 8 (after IPersistStream).
            _check(_call(moniker, 8, (PTR, PTR, PGUID, PPTR), None, None,
                         ct.byref(filter_iid), ct.byref(camera_filter)), "Bind camera controls")
            _check(_call(camera_filter, 0, (PGUID, PPTR), ct.byref(control_iid),
                         ct.byref(self.control)), "Query IAMCameraControl")
            minimum, maximum, step, default, flags = (LONG() for _ in range(5))
            _check(_call(self.control, 3, (LONG, PLONG, PLONG, PLONG, PLONG, PLONG),
                         6, ct.byref(minimum), ct.byref(maximum), ct.byref(step),
                         ct.byref(default), ct.byref(flags)), "Read focus range")
            self.range = FocusRange(minimum.value, maximum.value, max(1, step.value),
                                    default.value, flags.value)
        except BaseException:
            _release(self.control)
            for pointer in (camera_filter, moniker, enumeration, devices):
                _release(pointer)
            if self.owns_com:
                self.ole.CoUninitialize()
                self.owns_com = False
            raise
        finally:
            for pointer in (camera_filter, moniker, enumeration, devices):
                _release(pointer)

    def _check_thread(self):
        if threading.get_ident() != self.thread:
            raise RuntimeError("Camera controls must be used on the owning camera thread.")

    def get(self) -> tuple[int, int]:
        self._check_thread()
        value, flags = LONG(), LONG()
        _check(_call(self.control, 5, (LONG, PLONG, PLONG), 6, ct.byref(value),
                     ct.byref(flags)), "Read focus")
        return value.value, flags.value

    def set(self, value: float, *, auto: bool = False) -> int:
        self._check_thread()
        snapped = self.range.snap(value)
        if not auto and not (self.range.capabilities & 2):
            raise OSError("Camera driver does not advertise manual focus control.")
        _check(_call(self.control, 4, (LONG, LONG, LONG), 6, snapped, 1 if auto else 2),
               f"Set {'automatic' if auto else 'manual'} focus to {snapped}")
        return snapped

    def close(self):
        self._check_thread()
        _release(self.control)
        if self.owns_com:
            self.ole.CoUninitialize()
            self.owns_com = False
