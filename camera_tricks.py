"""Entry point for the portable Windows executable."""
from pathlib import Path
import sys
import traceback


def launch():
    try:
        from focusdepth.__main__ import main
        main()
    except Exception:
        if not getattr(sys, "frozen", False):
            raise
        details = traceback.format_exc()
        folder = Path(sys.executable).resolve().parent
        try:
            log = folder / "CameraTricks-error.log"
            log.write_text(details, encoding="utf-8")
            message = f"CameraTricks could not complete the operation.\n\nDetails: {log}"
        except OSError:
            message = details[-1800:]
        # The windowed executable has no console for startup tracebacks.
        if "--smoke-ui" not in sys.argv and "--demo" not in sys.argv:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "CameraTricks", 0x10)
        raise SystemExit(1)


if __name__ == "__main__":
    launch()
