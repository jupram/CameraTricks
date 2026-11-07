import argparse
from pathlib import Path
import sys

from .demo import make_demo
from .depth import build_depth
from .storage import load_stack, save_stack, save_result
from .popout import export_popout


def main():
    parser = argparse.ArgumentParser(description="CameraTricks · OpenCV depth from focus")
    parser.add_argument("--demo", action="store_true", help="Generate/process a synthetic stack without a camera")
    parser.add_argument("--process", type=Path, help="Reprocess a saved session folder without opening the GUI")
    default_output = (Path(sys.executable).resolve().parent / "captures"
                      if getattr(sys, "frozen", False) else Path("captures"))
    parser.add_argument("--output", type=Path, help="Explicitly save headless results here; GUI output-folder preference")
    parser.add_argument("--save", action="store_true", help="Explicitly save a headless demo or processed session")
    parser.add_argument("--export-3d", type=Path, help="Explicitly export an offline 3D HTML view in headless mode")
    parser.add_argument("--no-align", action="store_true", help="Skip registration for headless processing")
    parser.add_argument("--method", choices=["regions", "pixels"], default="regions",
                        help="Headless depth method (default: edge-bounded regions)")
    parser.add_argument("--region-size", type=int, default=32, help="Approximate patch size, 8–128 pixels")
    parser.add_argument("--no-merge-regions", action="store_true", help="Keep the initial watershed patches separate")
    parser.add_argument("--smoke-ui", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.demo and args.process:
        parser.error("Choose either --demo or --process.")
    if args.demo or args.process:
        if args.demo:
            stack, _ = make_demo()
        else:
            stack = load_stack(args.process)
        align = not args.no_align and not args.demo
        processing = {"align": align, "method": args.method, "region_size": args.region_size,
                      "merge_regions": not args.no_merge_regions}
        result = build_depth(stack.frames, stack.focus_values, **processing)
        if args.save or args.output is not None:
            folder = (args.process if args.process and args.output is None
                      else save_stack(stack, args.output or default_output))
            save_result(result, folder, {**processing, "window": 15, "min_confidence": 0.12})
            print(f"Saved {folder.resolve()}")
        else:
            print("Processed in memory; no captures or results saved.")
        if args.export_3d:
            print(f"Saved 3D view: {export_popout(result, args.export_3d)}")
        print(f"Reliable depth: {result.valid.mean():.1%}")
        if result.mode == "regions":
            print(f"Edge regions: {result.region_summary['regions']} "
                  f"({result.region_summary['reliable_regions']} with reliable depth)")
        for warning in result.warnings:
            print(f"Warning: {warning}")
    else:
        if args.save or args.export_3d:
            parser.error("Use --save / --export-3d with --demo or --process.")
        from .gui import run
        run(output=args.output or default_output, smoke=args.smoke_ui)


if __name__ == "__main__":
    main()
