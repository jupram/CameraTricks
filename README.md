# CameraTricks

A local OpenCV desktop app that sweeps a camera's motorized focus, automatically
captures photos, and estimates **relative depth from focus**. No neural network,
cloud service, or second camera is involved.

## Run on Windows

The portable build is `dist/CameraTricks.exe`. Double-click it to start the app;
Python does not need to be installed on the destination computer. Captures stay
in memory until you explicitly choose **Save session**. If the old executable is
running during a rebuild, the new one is written to `dist/CameraTricks-3D.exe` so
the running session is preserved. To rebuild it from source:

```powershell
.\build.ps1
```

With dependencies already installed, use `.\build.ps1 -Offline` to package without
dependency downloads. The build opts out of Visual Studio developer-shell, .NET,
and PowerShell telemetry for its own process and children.

Install Python 3.10+ (with Tcl/Tk) or [uv](https://docs.astral.sh/uv/), then run:

```powershell
.\run.ps1
```

Or create/install the environment yourself:

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e .
.venv\Scripts\python.exe -m focusdepth
```

On macOS/Linux: `python3 -m venv .venv`, `.venv/bin/pip install -e .`,
then `.venv/bin/python -m focusdepth`. Linux may require the distro's `python3-tk`
and GUI libraries. The camera backend must support focus control.

## Capture a depth map

1. Mount the camera so it cannot move. Use good constant lighting and a static,
   textured scene with objects at multiple distances, preferably close to the lens.
2. Choose a camera index, backend and resolution, then **Connect camera**.
   Auto tries DirectShow first on Windows and falls back to the default backend.
3. Use **Preview focus → Set preview focus** at a few values. Confirm that the
   *optical sharpness changes*. Readback alone cannot prove physical lens motion.
4. Set **Start focus** and **End focus** for your device, covering the full scene
   and slightly beyond it. Windows DirectShow detects the driver's range and step
   size and snaps requests to valid positions. With other backends or if detection
   fails, `0–255` is a starting guess, not a universal range.
5. Set 25 photos, 0.4 seconds settling and 3 frames per photo initially.
   Increase settling if the lens lags. The app continuously drains frames while
   settling, discards additional frames, and median-combines each photo's samples.
6. Click **Capture sweep + build depth**. Explore the depth, all-in-focus and
   confidence tabs. **Edge regions** is the default depth method; the **Regions**
   tab shows its boundaries. Adjust settings and **Reprocess current stack** to
   compare with **Local pixels** without capturing again.

Try **Try synthetic demo** first if you want to see the pipeline without a camera.
**Cancel** stops at the next camera read or processing slice; an already blocking
driver call must finish first. Focus/autofocus settings are restored after the
sweep, including cancellation and failure. Setting preview focus deliberately
leaves the camera in manual-focus mode.

## Edge-region depth

**Edge regions** segments the preliminary all-in-focus image using seeded
watershed, then pools sharpness evidence inside each patch across the focus sweep.
Each reliable patch receives one focus coordinate and takes its texture from that
patch's sharpest registered frame. This replaces independent pixel winners with
spatial consensus. Unreliable patches keep the pixel-sharpest texture as a fallback,
but do not receive invented depth.

**Region size (pixels)** sets the approximate seed spacing; start at 32. Smaller
values preserve finer depth changes, while larger values pool more evidence. The
partition follows image edges and uses spatial limits on oversized basins. Interior
samples and capped texture weights reduce contamination from neighbouring objects
and prevent a single very sharp outlier dominating a whole patch.

**Merge matching neighbouring regions** joins patches only when their focus
curves closely agree. A limited peak span prevents a chain of small merges from
flattening a continuous near-to-far gradient. Disable merging to inspect the initial
watershed partition in **Regions**. Flat patches, ambiguous peaks, sweep-endpoint
maxima and unsupported registration borders remain unknown.

This is image segmentation, not semantic object recognition. A patch can still
cross a depth boundary when its image edge is weak. Reduce region size in that
case, or compare with **Local pixels**, the original 15×15-neighbourhood estimator.
No model download, extra OpenCV package, or capture autosaving is required.

## Outputs

Capture, demo and reprocessing keep photos and derived results in memory by
default. **Save session** opens a folder chooser and writes a timestamped session
with the photos and depth results. Selecting an output folder alone does not save
captures. Loading or reprocessing a saved session does not overwrite it; use
**Save session** to keep a new copy. Unsaved captures are released on the next
capture or when the app closes. Existing saved sessions are left intact.

| File | Contents |
| --- | --- |
| `slices/*.png`, `stack.json` | Lossless photos, actual focus readbacks, requested settings and capture metadata |
| `depth_color.png` | Blue = sweep start; red = sweep end; dark gray = unknown |
| `relative_depth.npy` | Float32 relative focus coordinate `[0,1]`; unknown pixels are NaN |
| `focus_value.npy` | Interpolated camera lens-control coordinate; unknown pixels are NaN |
| `depth_16bit.png` | 0 = unknown; decode valid pixels as `(value - 1) / 65534` |
| `valid_mask.png` | 255 = reliable estimate; 0 = unknown |
| `confidence.npy`, `confidence.png` | Heuristic peak separation, not a calibrated probability |
| `all_in_focus.png` | Sharpest registered region textures, or pixel textures in Local pixels mode |
| `region_labels.npy`, `regions.png` | Edge-region IDs and a boundary overlay, when explicitly saving a region-mode result |
| `result.json` | Processing settings, registration diagnostics, coverage and warnings |
| `camera-diagnostics.json` | Saved in the output root on control failures: backend, native API error, supported range and recent focus commands; no photos |

The reverse-colors checkbox changes the depth preview and which color end the
pop-out selector uses. Numeric coordinates and saved depth colors always use the
documented sweep-start-to-end convention.

## Interactive 3D pop-out

After capture or loading a stack, scroll to **04 / 3D pop-out** and click
**Open 3D pop-out**. The browser viewer uses bundled Three.js and works offline.
Its loopback-only preview is served from memory; no photo or HTML file is saved.
Keep the desktop app open while using the preview.

Large blue/purple regions are selected from valid depth pixels. Small specks are
removed, small gaps are closed, and enclosed unknown gaps can be inferred without
overwriting the measured depth. **Blue/purple cutoff** and **Min region (% image)**
adjust selection; reopen the viewer after changing these values.

Small enclosed holes are also filled when noisy depth classified them as
background. Their original photo pixels are included in the foreground cutout
and lifted with the surrounding region, so the subject is not painted over or
blurred. Larger openings with background-depth evidence remain open. This mask
cleanup affects only the artistic 3D view; measured depth and confidence stay intact.

The 3D view uses the **All-in-focus photo** as its texture: each reliable region
uses its sharpest registered frame in region mode; Local pixels uses the greatest
local sharpness at each pixel. Both foreground cutouts and the full photo relief
use this focus-stacked image, so the subject does not inherit blur from the middle
focus setting. Filled pinholes use the same sharp source pixels. Subject motion
during the sweep can still cause stacking artifacts.

Drag to orbit and scroll to zoom. **Foreground lift** brings the selected regions
forward, while **Background push** moves the rest behind the picture frame. Choose
**Layered pop-out** for cutout parallax or **Smooth photo relief** for a continuous
mesh. **Selected foreground** highlights what is being lifted, and **Flat / 3D**
compares the effect with the photo. This is an artistic 2.5D interpretation; hidden
background is inpainted, and geometry does not represent calibrated distance.

Choose **Save 3D view** to explicitly save one self-contained HTML file, or the
viewer's **Save this angle as PNG** button to keep a rendered image. Neither
operation automatically saves the photo stack. Closing the app stops its preview
server. Third-party Three.js code and its MIT license are in `focusdepth/assets/vendor/`.

Headless processing and tests:

```powershell
.venv\Scripts\python.exe -m focusdepth --demo
.venv\Scripts\python.exe -m focusdepth --demo --method pixels
.venv\Scripts\python.exe -m focusdepth --demo --region-size 24 --no-merge-regions
.venv\Scripts\python.exe -m focusdepth --demo --save
.venv\Scripts\python.exe -m focusdepth --demo --export-3d demo-popout.html
.venv\Scripts\python.exe -m focusdepth --process captures\YOUR_SESSION
.venv\Scripts\python.exe -m focusdepth --process captures\YOUR_SESSION --save
.venv\Scripts\python.exe -m focusdepth --process captures\YOUR_SESSION --no-align
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Headless commands also keep results in memory unless `--save`, `--output`, or
`--export-3d` explicitly requests the corresponding output. In GUI mode `--output`
only sets the folder preference; saving still requires **Save session**.

## What depth means here

This is **shape/depth from focus**, not metric ranging. The app computes local
Sobel-gradient energy over the sweep. Region mode pools these curves over image
patches; Local pixels chooses independently at each pixel. A local parabola refines
the winning focus coordinate. Adjacent positions can share a broad peak; confidence
compares the winner to non-neighbouring alternatives. Flat regions, ambiguous
peaks, border regions, and maxima at sweep endpoints remain unknown.

Affine ECC registration compensates for modest lens breathing and vibration;
the reference is the middle slice. It is not a fix for moving subjects, strong
perspective changes, rolling shutter or large breathing. If any slice cannot be
registered reliably, depth is marked unknown for that incomplete sweep and a
warning is shown. Inspect the registration diagnostics, stabilize the setup, or
disable alignment when the photos already line up. Registration does not make a
moving-scene stack physically consistent.

Actual distance in metres needs a camera/lens-specific calibration from best
focus settings to known distances; focus settings are usually nonlinear in
distance. Larger focus values are not universally closer or farther. A webcam
with a large depth of field may show little useful depth separation, particularly
at long distances. Fixed-focus, digitally focused and unsupported cameras cannot
perform a physical focus sweep.

Keep exposure/white balance stable with your camera's driver controls when
possible; changing illumination can alter sharpness scores. OpenCV focus-control
acceptance and readback checks are useful diagnostics but not proof of physical
lens movement. Cameras can clamp/quantize settings; duplicate readbacks are
deduplicated, and unchanged/nonmonotonic focus controls stop capture with an error.

DirectShow autofocus readbacks are Windows mode flags: `2` means manual and
`1`/`3` mean automatic. The app normalizes these independently of the boolean
`0`/`1` autofocus setter, including when restoring settings after a sweep.

For DirectShow focus writes the app uses native Windows `IAMCameraControl` with
an explicit manual flag (`2`), since OpenCV's focus setter passes flags `0`, which
some drivers reject. It queries the supported minimum, maximum and increment,
clamps and snaps values, and removes duplicate planned positions before capture.
If the native interface is unavailable, the app retains OpenCV control and shows
the reason in diagnostics. A rejected write does not establish fixed-focus
hardware. Try the **Media Foundation** backend or **Camera driver controls…** if
the driver rejects both control paths.

This first version keeps the original stack and float sharpness planes in memory.
Use 720p or below and modest slice counts; GUI capture rejects stacks estimated
to exceed roughly 900 MB before processing overhead.

OpenCV references: [VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html),
[camera properties](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html),
[ECC registration](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html).
