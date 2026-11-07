"""Tk desktop UI. A single worker exclusively owns OpenCV camera operations."""
from pathlib import Path
import json
import queue
import threading
import webbrowser
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .camera import BACKENDS, Camera, SweepSettings
from .demo import make_demo
from .depth import build_depth, colorize
from .regions import region_overlay
from .storage import load_stack, save_result, save_stack
from .popout import PopoutPreview, build_popout_html, export_popout


BG = "#10151e"
PANEL = "#19212e"
TEXT = "#e7edf5"
MUTED = "#9aabc0"
ACCENT = "#5ad4b5"


class Worker(threading.Thread):
    def __init__(self, output=Path("captures")):
        super().__init__(daemon=True, name="camera-worker")
        self.jobs = queue.Queue()
        self.events = queue.Queue()
        self.preview = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.cancel = threading.Event()
        self.camera = Camera()
        self.stack = None
        self.folder = None
        self.output = Path(output)
        self.result = None
        self.result_options = None
        self.popout_preview = None

    def latest(self, frame):
        try:
            self.preview.get_nowait()
        except queue.Empty:
            pass
        self.preview.put_nowait(frame)

    def progress(self, done, total, text):
        self.events.put(("progress", (done / total * 100, text)))

    def run(self):
        try:
            while not self.stop.is_set():
                try:
                    kind, data = self.jobs.get(timeout=0.03)
                except queue.Empty:
                    if self.camera.capture is not None:
                        try:
                            self.latest(self.camera.read())
                        except Exception as error:
                            self.camera.close()
                            self.events.put(("disconnected", str(error)))
                    continue
                try:
                    self.handle(kind, data)
                except InterruptedError as error:
                    self.events.put(("status", str(error)))
                except Exception as error:
                    message = str(error)
                    if kind in ("open", "focus", "capture", "settings"):
                        try:
                            self.output.mkdir(parents=True, exist_ok=True)
                            report = self.output / "camera-diagnostics.json"
                            report.write_text(json.dumps({"operation": kind, "error": message,
                                                         **self.camera.diagnostics()}, indent=2), encoding="utf-8")
                            message += f"\n\nDiagnostics saved to: {report}"
                        except (OSError, RuntimeError, ValueError):
                            pass
                    self.events.put(("error", message))
                finally:
                    self.events.put(("idle", None))
        finally:
            self.camera.close()
            if self.popout_preview is not None:
                self.popout_preview.close()

    def handle(self, kind, data):
        if kind == "open":
            self.events.put(("connected", self.camera.open(**data)))
        elif kind == "close":
            self.camera.close()
            self.events.put(("disconnected", "Camera disconnected."))
        elif kind == "focus":
            actual = self.camera.manual_focus(data)
            self.events.put(("status", f"Requested focus {data:g} · driver readback {actual:g}"))
        elif kind == "settings":
            if (self.camera.capture is None
                    or self.camera.capture.getBackendName().upper() != "DSHOW"):
                raise RuntimeError("Camera driver controls require a connected DirectShow camera.")
            if not self.camera.capture.set(cv2.CAP_PROP_SETTINGS, 1):
                raise RuntimeError("The camera driver could not open its control dialog.")
            self.events.put(("status", "Camera driver controls closed. Preview focus before capturing."))
        elif kind == "save":
            if self.stack is None or self.result is None:
                raise ValueError("Capture and process a stack before saving it.")
            folder = save_stack(self.stack, data["output"])
            save_result(self.result, folder, self.result_options)
            self.folder = folder
            self.events.put(("saved", str(folder)))
        elif kind in ("popout", "save-popout"):
            if self.result is None or self.stack is None:
                raise ValueError("Capture or open a stack before creating a 3D view.")
            options = data["options"]
            if kind == "save-popout":
                path = export_popout(self.result, data["path"], **options)
                self.events.put(("status", f"3D view saved: {path}"))
            else:
                document = build_popout_html(self.result, **options)
                if self.popout_preview is None:
                    self.popout_preview = PopoutPreview()
                url = self.popout_preview.show(document)
                self.events.put(("viewer", url))
        elif kind in ("capture", "demo", "load", "process"):
            if kind == "capture":
                settings = data["sweep"]
                settings.validate()
                width = self.camera.capture.get(cv2.CAP_PROP_FRAME_WIDTH) if self.camera.capture else 0
                height = self.camera.capture.get(cv2.CAP_PROP_FRAME_HEIGHT) if self.camera.capture else 0
                if width * height * settings.steps * 8 > 900_000_000:
                    raise ValueError("Stack is too large. Reduce resolution or slice count (estimated >900 MB).")
                self.stack = self.camera.sweep(settings, self.progress, self.cancel.is_set, self.latest)
                self.folder = None
            elif kind == "demo":
                self.stack, _ = make_demo()
                self.folder = None
            elif kind == "load":
                self.stack = load_stack(data["folder"])
                self.folder = Path(data["folder"])
            if self.stack is None:
                raise ValueError("Capture or load a stack first.")
            self.result = None
            self.events.put(("session", str(self.folder) if self.folder else None))
            options = data["options"].copy()
            if self.stack.metadata.get("source") == "synthetic":
                options["align"] = False
            result = build_depth(self.stack.frames, self.stack.focus_values,
                                 progress=self.progress, cancelled=self.cancel.is_set, **options)
            self.result = result
            self.result_options = options
            self.events.put(("result", (result, self.folder, len(self.stack.frames))))


class App:
    def __init__(self, root, output, smoke=False):
        self.root = root
        self.output = Path(output).resolve()
        self.worker = Worker(self.output)
        self.busy = False
        self.connected = False
        self.has_stack = False
        self.result = None
        self.result_folder = None
        self.images = {}
        self.photos = {}
        self.controls = []
        self.closing = False
        self.smoke = smoke
        self.errors = []
        self.root.title("CameraTricks · Depth from focus")
        self.root.geometry("1200x820")
        self.root.minsize(1000, 720)
        self.root.configure(bg=BG)
        self.style()
        self.layout()
        self.worker.start()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(50, self.poll)

    def style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("TButton", background="#29374a", foreground=TEXT,
                        padding=(10, 7), borderwidth=0, font=("Segoe UI", 10))
        style.map("TButton", background=[("active", "#354963"), ("disabled", "#202a39")],
                  foreground=[("disabled", "#64748b")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#0d2724")
        style.map("Accent.TButton", background=[("active", "#89e6d0"), ("disabled", "#20443e")])
        style.configure("TEntry", fieldbackground="#263244", foreground=TEXT, padding=5)
        style.configure("TCombobox", fieldbackground="#263244", foreground=TEXT, padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", "#263244")],
                  selectbackground=[("readonly", "#263244")], selectforeground=[("readonly", TEXT)])
        style.configure("TCheckbutton", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.map("TCheckbutton", background=[("active", BG)])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED,
                        padding=(18, 10), font=("Segoe UI", 10))
        style.map("TNotebook.Tab", background=[("selected", "#29374a")],
                  foreground=[("selected", TEXT)])
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL)

    def label(self, parent, text, **kwargs):
        return ttk.Label(parent, text=text, **kwargs)

    def section(self, parent, title):
        self.label(parent, title.upper(), foreground=ACCENT,
                   font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(16, 7))

    def field(self, parent, title, default):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        self.label(row, title).pack(side="left")
        var = tk.StringVar(value=str(default))
        entry = ttk.Entry(row, textvariable=var, width=12)
        entry.pack(side="right")
        self.controls.append((entry, "normal"))
        return var

    def button(self, parent, text, command, accent=False):
        button = ttk.Button(parent, text=text, command=command,
                            style="Accent.TButton" if accent else "TButton")
        button.pack(fill="x", pady=4)
        self.controls.append((button, "normal"))
        return button

    def layout(self):
        header = ttk.Frame(self.root, padding=(24, 18))
        header.pack(fill="x")
        self.label(header, "CameraTricks", font=("Segoe UI", 22, "bold")).pack(side="left")
        self.label(header, "DEPTH FROM FOCUS", foreground=ACCENT,
                   font=("Segoe UI", 10, "bold")).pack(side="left", padx=20, pady=(7, 0))
        self.connection_text = tk.StringVar(value="Camera offline")
        self.label(header, "", textvariable=self.connection_text, style="Muted.TLabel").pack(side="right")

        main = ttk.Frame(self.root, padding=(20, 0, 20, 8))
        main.pack(fill="both", expand=True)
        # Scrollable control panel remains usable on smaller Windows displays.
        sidebar = ttk.Frame(main, width=300)
        sidebar.pack(side="left", fill="y", padx=(0, 18))
        sidebar.pack_propagate(False)
        scroll = ttk.Scrollbar(sidebar, orient="vertical")
        scroll.pack(side="right", fill="y")
        canvas = tk.Canvas(sidebar, bg=BG, highlightthickness=0, yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.configure(command=canvas.yview)
        controls = ttk.Frame(canvas, padding=(0, 0, 10, 15))
        panel = canvas.create_window((0, 0), window=controls, anchor="nw")
        controls.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(panel, width=event.width))
        canvas.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-int(event.delta / 120), "units"))

        self.section(controls, "01 / Camera")
        self.camera_index = self.field(controls, "Camera index", 0)
        self.backend = tk.StringVar(value="Auto")
        backend = ttk.Combobox(controls, textvariable=self.backend, values=list(BACKENDS), state="readonly")
        backend.pack(fill="x", pady=5)
        self.controls.append((backend, "readonly"))
        self.resolution = tk.StringVar(value="1280 x 720")
        resolution = ttk.Combobox(controls, textvariable=self.resolution,
                                  values=["640 x 480", "960 x 540", "1280 x 720", "1920 x 1080"],
                                  state="readonly")
        resolution.pack(fill="x", pady=3)
        self.controls.append((resolution, "readonly"))
        self.connect_button = self.button(controls, "Connect camera", self.connect)
        self.settings_button = self.button(controls, "Camera driver controls…",
                                           lambda: self.start_job("settings", {}))

        self.section(controls, "02 / Focus sweep")
        self.start = self.field(controls, "Start focus", 0)
        self.end = self.field(controls, "End focus", 255)
        self.steps = self.field(controls, "Number of photos", 25)
        self.settle = self.field(controls, "Lens settle (seconds)", 0.4)
        self.samples = self.field(controls, "Frames per photo", 3)
        self.manual = self.field(controls, "Preview focus", 128)
        self.focus_button = self.button(controls, "Set preview focus", self.focus)
        self.focus_range_text = tk.StringVar(value="Connect to detect the camera's focus range.")
        self.label(controls, "", textvariable=self.focus_range_text, style="Muted.TLabel",
                   wraplength=255).pack(anchor="w", pady=5)
        self.label(controls, "Focus units/range depend on your camera.\nSet both endpoints to cover your scene.",
                   style="Muted.TLabel", wraplength=255).pack(anchor="w", pady=5)

        self.section(controls, "03 / Depth estimation")
        self.depth_method = tk.StringVar(value="Edge regions")
        method = ttk.Combobox(controls, textvariable=self.depth_method,
                              values=["Edge regions", "Local pixels"], state="readonly")
        method.pack(fill="x", pady=4)
        self.controls.append((method, "readonly"))
        self.region_size = self.field(controls, "Region size (pixels)", 32)
        self.merge_regions = tk.BooleanVar(value=True)
        merge = ttk.Checkbutton(controls, text="Merge matching neighbouring regions", variable=self.merge_regions)
        merge.pack(anchor="w", pady=4)
        self.controls.append((merge, "normal"))
        self.window = self.field(controls, "Sharpness window (odd)", 15)
        self.confidence = self.field(controls, "Confidence cutoff", 0.12)
        self.align = tk.BooleanVar(value=True)
        align = ttk.Checkbutton(controls, text="Align vibration / focus breathing", variable=self.align)
        align.pack(anchor="w", pady=5)
        self.controls.append((align, "normal"))
        self.capture_button = self.button(controls, "Capture sweep + build depth", self.capture, True)
        self.process_button = self.button(controls, "Reprocess current stack", self.reprocess)
        self.button(controls, "Try synthetic demo", self.demo)
        self.button(controls, "Open saved stack…", self.load)
        self.save_button = self.button(controls, "Save session…", self.save_session)
        self.button(controls, "Choose output folder…", self.choose_output)
        self.output_text = tk.StringVar(value=str(self.output))
        self.label(controls, "", textvariable=self.output_text, wraplength=255,
                   style="Muted.TLabel").pack(anchor="w", pady=5)

        self.section(controls, "04 / 3D pop-out")
        self.blue_cutoff = self.field(controls, "Blue/purple cutoff", 0.26)
        self.min_region = self.field(controls, "Min region (% image)", 0.6)
        self.popout_button = self.button(controls, "Open 3D pop-out", self.popout, True)
        self.save_popout_button = self.button(controls, "Save 3D view…", lambda: self.popout(save=True))
        self.label(controls, "Large blue/purple regions come forward.\nPreview stays in memory; save only when you choose.",
                   style="Muted.TLabel", wraplength=255).pack(anchor="w", pady=5)

        content = ttk.Frame(main)
        content.pack(side="left", fill="both", expand=True)
        self.label(content, "One camera. Multiple focal planes.",
                   font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(12, 5))
        self.label(content, "Keep the camera and scene still. Use textured objects at different distances.",
                   wraplength=700, style="Muted.TLabel").pack(anchor="w", pady=(0, 14))
        self.notebook = ttk.Notebook(content)
        self.notebook.pack(fill="both", expand=True)
        self.views = {}
        for key, title in [("live", "Live camera"), ("depth", "Relative depth"),
                           ("composite", "All in focus"), ("confidence", "Confidence"),
                           ("regions", "Regions")]:
            view = tk.Label(self.notebook, bg="#080c12", fg=MUTED,
                            text="Connect a camera or try the synthetic demo.", font=("Segoe UI", 12))
            self.notebook.add(view, text=title)
            view.bind("<Configure>", lambda event, key=key: self.render(key))
            self.views[key] = view
        self.reverse = tk.BooleanVar(value=False)
        ttk.Checkbutton(content, text="Reverse depth colors", variable=self.reverse,
                        command=self.reverse_colors).pack(anchor="w", pady=(12, 4))
        self.label(content, "Depth: sweep start (blue) → sweep end (red). Dark gray = unknown.\n"
                   "Relative focus coordinate only; camera calibration is needed for physical distances.",
                   wraplength=720, style="Muted.TLabel").pack(anchor="w", pady=4)
        self.details = tk.StringVar(value="Captures and depth results stay in memory. Choose Save session to keep them.")
        self.label(content, "", textvariable=self.details, wraplength=760).pack(anchor="w", pady=(8, 5))
        footer = ttk.Frame(self.root, padding=(24, 8, 24, 16))
        footer.pack(fill="x")
        self.status = tk.StringVar(value="Ready · Start with the demo, or connect a camera with motorized manual focus.")
        self.label(footer, "", textvariable=self.status, wraplength=970).pack(anchor="w", pady=(0, 8))
        self.progress_bar = ttk.Progressbar(footer, maximum=100)
        self.progress_bar.pack(side="left", fill="x", expand=True)
        self.cancel_button = ttk.Button(footer, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="right", padx=(15, 0))
        self.update_controls()

    def options(self):
        window, confidence = int(self.window.get()), float(self.confidence.get())
        if window < 3 or window > 101 or window % 2 == 0 or not 0 <= confidence <= 1:
            raise ValueError("Use an odd sharpness window 3–101 and confidence 0–1.")
        size = int(self.region_size.get())
        if not 8 <= size <= 128:
            raise ValueError("Region size must be 8–128 pixels.")
        return {"window": window, "min_confidence": confidence, "align": self.align.get(),
                "method": "regions" if self.depth_method.get() == "Edge regions" else "pixels",
                "region_size": size, "merge_regions": self.merge_regions.get()}

    def start_job(self, kind, data):
        if self.busy or self.closing:
            return
        self.worker.cancel.clear()
        self.busy = True
        self.progress_bar["value"] = 0
        self.status.set("Working…")
        self.update_controls()
        self.worker.jobs.put((kind, data))

    def guarded(self, action):
        try:
            action()
        except (ValueError, TypeError) as error:
            messagebox.showerror("Check settings", str(error), parent=self.root)

    def connect(self):
        def action():
            if self.connected:
                self.start_job("close", {})
                return
            width, height = map(int, self.resolution.get().split(" x "))
            index = int(self.camera_index.get())
            if index < 0:
                raise ValueError("Camera index must be nonnegative.")
            self.start_job("open", {"index": index, "backend": self.backend.get(),
                                    "width": width, "height": height})
        self.guarded(action)

    def focus(self):
        self.guarded(lambda: self.start_job("focus", float(self.manual.get())))

    def capture(self):
        def action():
            sweep = SweepSettings(float(self.start.get()), float(self.end.get()), int(self.steps.get()),
                                  float(self.settle.get()), int(self.samples.get()))
            sweep.validate()
            self.start_job("capture", {"sweep": sweep, "output": self.output, "options": self.options()})
        self.guarded(action)

    def demo(self):
        self.guarded(lambda: self.start_job("demo", {"output": self.output, "options": self.options()}))

    def reprocess(self):
        self.guarded(lambda: self.start_job("process", {"options": self.options()}))

    def load(self):
        folder = filedialog.askdirectory(title="Choose session folder containing stack.json", parent=self.root)
        if folder:
            self.guarded(lambda: self.start_job("load", {"folder": folder, "options": self.options()}))

    def choose_output(self):
        folder = filedialog.askdirectory(title="Choose output folder", parent=self.root)
        if folder:
            self.output = Path(folder)
            self.worker.output = self.output
            self.output_text.set(str(self.output))

    def save_session(self):
        folder = filedialog.askdirectory(title="Save photos and depth results in a new session folder", parent=self.root)
        if folder:
            self.start_job("save", {"output": folder})

    def popout_options(self):
        cutoff, minimum = float(self.blue_cutoff.get()), float(self.min_region.get())
        if not 0 < cutoff < 1 or not 0 < minimum <= 50:
            raise ValueError("Blue cutoff must be 0–1; minimum region size must be 0–50%.")
        return {"cutoff": cutoff, "min_area_fraction": minimum / 100,
                "reverse": self.reverse.get()}

    def popout(self, save=False):
        def action():
            options = self.popout_options()
            if save:
                path = filedialog.asksaveasfilename(title="Save an offline interactive 3D view",
                                                   initialfile="CameraTricks-popout.html",
                                                   defaultextension=".html", filetypes=[("HTML", "*.html")],
                                                   parent=self.root)
                if path:
                    self.start_job("save-popout", {"path": path, "options": options})
            else:
                self.start_job("popout", {"options": options})
        self.guarded(action)

    def cancel(self):
        self.worker.cancel.set()
        self.status.set("Cancelling after the current camera operation…")

    def update_controls(self):
        for widget, normal in self.controls:
            widget.configure(state="disabled" if self.busy else normal)
        if not self.busy:
            self.capture_button.configure(state="normal" if self.connected else "disabled")
            self.focus_button.configure(state="normal" if self.connected else "disabled")
            self.process_button.configure(state="normal" if self.has_stack else "disabled")
            self.settings_button.configure(state="normal" if self.connected else "disabled")
            for button in (self.save_button, self.popout_button, self.save_popout_button):
                button.configure(state="normal" if self.result is not None else "disabled")
        self.connect_button.configure(text="Disconnect camera" if self.connected else "Connect camera")
        self.cancel_button.configure(state="normal" if self.busy else "disabled")

    def poll(self):
        if self.closing:
            return
        try:
            while True:
                kind, data = self.worker.events.get_nowait()
                if kind == "idle":
                    self.busy = False
                    self.update_controls()
                elif kind == "progress":
                    self.progress_bar["value"] = data[0]
                    self.status.set(data[1])
                elif kind == "connected":
                    self.connected = True
                    self.connection_text.set(f"{data['backend']} · {data['width']} × {data['height']}")
                    auto = data.get("autofocus_enabled")
                    mode = "auto" if auto is True else "manual" if auto is False else "unknown"
                    limits = data.get("focus_range")
                    if limits:
                        self.start.set(str(limits["minimum"]))
                        self.end.set(str(limits["maximum"]))
                        self.manual.set(f"{data['focus']:g}")
                        self.focus_range_text.set(f"Detected focus {limits['minimum']}–{limits['maximum']}, "
                                                  f"step {limits['step']}. Values are snapped automatically.")
                    else:
                        self.focus_range_text.set("Focus range unavailable. Try Media Foundation if focus writes fail.")
                    self.status.set(f"Connected · focus {data['focus']:g} · focus mode {mode}. "
                                    f"Control: {data.get('focus_control', 'OpenCV')}. Test preview focus before capture.")
                elif kind == "disconnected":
                    self.connected = False
                    self.connection_text.set("Camera offline")
                    self.status.set(data)
                    self.update_controls()
                elif kind == "session":
                    self.has_stack = True
                    self.result = None
                    self.result_folder = data
                    self.details.set(f"Opened: {data}" if data else "Captured in memory · not saved")
                elif kind == "saved":
                    self.result_folder = data
                    self.details.set(f"Session saved: {data}")
                    self.status.set("Photos and depth results saved by request.")
                elif kind == "viewer":
                    if not self.smoke:
                        webbrowser.open(data)
                    self.status.set("3D preview opened in your browser. Drag to orbit; use Save 3D view to keep it.")
                elif kind == "result":
                    self.result, folder, count = data
                    self.images["depth"] = colorize(self.result, self.reverse.get())
                    self.images["composite"] = self.result.all_in_focus
                    self.images["confidence"] = cv2.cvtColor(np.uint8(self.result.confidence * 255), cv2.COLOR_GRAY2BGR)
                    if self.result.region_labels is not None:
                        self.images["regions"] = region_overlay(self.result.all_in_focus, self.result.region_labels)
                    else:
                        self.images.pop("regions", None)
                        self.views["regions"].configure(image="", text="Select Edge regions and reprocess to see boundaries.")
                    for key in ("depth", "composite", "confidence", "regions"):
                        self.render(key)
                    self.notebook.select(1)
                    self.progress_bar["value"] = 100
                    location = f"Opened from {folder}; reprocessed results are unsaved." if folder else "In memory · not saved"
                    method = (f"{self.result.region_summary['regions']} edge regions"
                              if self.result.mode == "regions" else "local pixel estimates")
                    self.details.set(f"{count} photos · {method} · {self.result.valid.mean():.1%} reliable pixels\n{location}")
                    self.status.set(" · ".join(self.result.warnings) or "Depth ready in memory. Open 3D pop-out or choose Save session.")
                elif kind == "error":
                    self.status.set(data)
                    self.errors.append(data)
                    if not self.smoke:
                        messagebox.showerror("CameraTricks", data, parent=self.root)
                elif kind == "status":
                    self.status.set(data)
        except queue.Empty:
            pass
        try:
            self.images["live"] = self.worker.preview.get_nowait()
            self.render("live")
        except queue.Empty:
            pass
        self.root.after(50, self.poll)

    def render(self, key):
        if key not in self.images:
            return
        view = self.views[key]
        width, height = view.winfo_width(), view.winfo_height()
        if width < 10 or height < 10:
            return
        image = Image.fromarray(cv2.cvtColor(self.images[key], cv2.COLOR_BGR2RGB))
        image.thumbnail((width - 8, height - 8), Image.Resampling.LANCZOS)
        self.photos[key] = ImageTk.PhotoImage(image)
        view.configure(image=self.photos[key], text="")

    def reverse_colors(self):
        if self.result is not None:
            self.images["depth"] = colorize(self.result, self.reverse.get())
            self.render("depth")

    def close(self):
        self.closing = True
        self.worker.cancel.set()
        self.worker.stop.set()
        self.root.withdraw()
        self.finish_close()

    def finish_close(self):
        if self.worker.is_alive():
            self.root.after(100, self.finish_close)
        else:
            self.root.destroy()


def run(output=Path("captures"), smoke=False):
    root = tk.Tk()
    app = App(root, output, smoke=smoke)
    if smoke:
        smoke_stage = 0
        def callback_error(error_type, error, traceback):
            app.errors.append(str(error))
            app.close()
        root.report_callback_exception = callback_error
        # Real event-loop smoke test exercises worker events, image rendering and teardown.
        root.after(200, app.demo)
        def finish():
            nonlocal smoke_stage
            if app.busy:
                root.after(100, finish)
            elif app.result is not None and smoke_stage == 0 and not app.errors:
                smoke_stage = 1
                app.popout()
                root.after(100, finish)
            else:
                if app.result is None:
                    app.errors.append("UI demo failed")
                if app.worker.popout_preview is None:
                    app.errors.append("UI 3D preview failed")
                app.close()
        root.after(1000, finish)
    root.mainloop()
    if smoke and (app.errors or app.result is None):
        raise RuntimeError("; ".join(app.errors) or "UI smoke test produced no result")
