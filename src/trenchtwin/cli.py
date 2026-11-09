"""TrenchTwin command-line interface."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path


def _cmd_demo(args: argparse.Namespace) -> None:

    from trenchtwin.config import AnalysisConfig
    from trenchtwin.core import AnalysisError, analyze
    from trenchtwin.export import (
        analysis_to_dict,
        profile_csv,
        sections_csv,
        to_dxf,
        to_geojson,
        utilities_csv,
    )
    from trenchtwin.io import write_cloud
    from trenchtwin.report import render_html
    from trenchtwin.synthetic import default_scene

    print("Generating synthetic demo scene…")
    cloud, _ = default_scene()
    print(f"  {len(cloud):,} points")

    config = AnalysisConfig()
    print("Running analysis…")
    try:
        result = analyze(cloud, config)
    except AnalysisError as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        sys.exit(1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or "demo"

    print(f"Writing exports to {out}/")

    (out / "report.html").write_text(render_html(result, title=f"TrenchTwin — {name}"))
    print("  report.html")

    (out / "analysis.json").write_text(json.dumps(analysis_to_dict(result), indent=2))
    print("  analysis.json")

    (out / "trench.geojson").write_text(json.dumps(to_geojson(result), indent=2))
    print("  trench.geojson")

    (out / "drawing.dxf").write_text(to_dxf(result))
    print("  drawing.dxf")

    (out / "sections.csv").write_text(sections_csv(result))
    print("  sections.csv")

    (out / "profile.csv").write_text(profile_csv(result))
    print("  profile.csv")

    (out / "utilities.csv").write_text(utilities_csv(result))
    print("  utilities.csv")

    write_cloud(cloud, out / "classified.ply", labels=result.labels)
    print("  classified.ply")

    if importlib.util.find_spec("laspy") is not None:
        write_cloud(cloud, out / "classified.las", labels=result.labels)
        print("  classified.las")
        import laspy

        if laspy.LazBackend.detect_available():
            write_cloud(cloud, out / "classified.laz", labels=result.labels)
            print("  classified.laz")

    print(f"\nStatus: {result.status.value.upper()}")
    print(f"  Length:     {result.geometry.length:.2f} m")
    print(f"  Depth:      {result.geometry.depth_mean:.2f} m (mean)")
    print(f"  Width:      {result.geometry.width_bottom:.2f} m (bottom)")
    utility_summary = (
        "fitting skipped" if result.pipe_fitting_skipped else str(len(result.utilities))
    )
    print(f"  Utilities:  {utility_summary}")
    for u in result.utilities:
        print(f"    {u.id}: {u.diameter_mm:.0f} mm, cover {u.cover:.2f} m")
    print(f"  Volume:     {result.geometry.volume:.2f} m³")
    total_ms = result.timings_ms.get("total", 0)
    print(f"  Timing:     {total_ms:.0f} ms")


def _cmd_process(args: argparse.Namespace) -> None:
    from trenchtwin.config import AnalysisConfig
    from trenchtwin.core import AnalysisError, analyze
    from trenchtwin.export import (
        analysis_to_dict,
        profile_csv,
        sections_csv,
        to_dxf,
        to_geojson,
        utilities_csv,
    )
    from trenchtwin.io import CloudFormatError, read_cloud, write_cloud
    from trenchtwin.report import render_html

    path = Path(args.file)
    georef_options = (
        args.fit_scale,
        args.exclude_outliers,
        args.georef_tolerance is not None,
        args.georef_vertical_tolerance is not None,
    )
    if any(georef_options) and not args.control_points:
        print(
            "Error: --fit-scale, --exclude-outliers, --georef-tolerance and "
            "--georef-vertical-tolerance need --control-points",
            file=sys.stderr,
        )
        sys.exit(2)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading {path}…")
    try:
        cloud = read_cloud(path, crs=args.crs or None)
    except CloudFormatError as exc:
        print(f"Error reading cloud: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"  {len(cloud):,} points")

    georef_fit = None
    if args.control_points:
        from trenchtwin.georef import (
            DEFAULT_TOLERANCE_M,
            DEFAULT_VERTICAL_TOLERANCE_M,
            fit_control_points,
            georeference_cloud,
            load_control_points,
        )

        try:
            georef_fit = fit_control_points(
                load_control_points(args.control_points),
                crs=cloud.crs if args.crs else None,  # the file's own CRS no longer applies
                estimate_scale=args.fit_scale,
                tolerance_m=args.georef_tolerance or DEFAULT_TOLERANCE_M,
                vertical_tolerance_m=args.georef_vertical_tolerance or DEFAULT_VERTICAL_TOLERANCE_M,
                exclude_outliers=args.exclude_outliers,
            )
        except (OSError, ValueError) as exc:
            print(f"Error in control points: {exc}", file=sys.stderr)
            sys.exit(1)
        cloud = georeference_cloud(cloud, georef_fit)
        print("Georeferencing:")
        for line in georef_fit.format_text().splitlines():
            print(f"  {line}" if line else "")

    config_dict = json.loads(args.config) if args.config else None
    try:
        config = AnalysisConfig.from_dict(config_dict)
    except ValueError as exc:
        print(f"Invalid config: {exc}", file=sys.stderr)
        sys.exit(1)

    print("Running analysis…")
    try:
        result = analyze(cloud, config)
    except AnalysisError as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        sys.exit(1)
    if georef_fit is not None:
        from trenchtwin.georef import attach_georef

        result = attach_georef(result, georef_fit)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = path.stem

    (out / "report.html").write_text(render_html(result, title=f"TrenchTwin — {name}"))
    (out / "analysis.json").write_text(json.dumps(analysis_to_dict(result), indent=2))
    (out / "trench.geojson").write_text(json.dumps(to_geojson(result), indent=2))
    (out / "drawing.dxf").write_text(to_dxf(result))
    (out / "sections.csv").write_text(sections_csv(result))
    (out / "profile.csv").write_text(profile_csv(result))
    (out / "utilities.csv").write_text(utilities_csv(result))
    write_cloud(cloud, out / "classified.ply", labels=result.labels)
    print("  classified.ply")
    if importlib.util.find_spec("laspy") is not None:
        write_cloud(cloud, out / "classified.las", labels=result.labels)
        print("  classified.las")
        import laspy

        if laspy.LazBackend.detect_available():
            write_cloud(cloud, out / "classified.laz", labels=result.labels)
            print("  classified.laz")

    print(f"Status: {result.status.value.upper()} | {out}/")
    print(
        f"  Length {result.geometry.length:.2f} m  Depth {result.geometry.depth_mean:.2f} m"
        f"  Utilities {len(result.utilities)}"
    )


def _cmd_serve(args: argparse.Namespace) -> None:
    import os

    import uvicorn

    from trenchtwin.api import _store, create_app

    if args.data_dir:
        os.environ["TRENCHTWIN_DATA_DIR"] = args.data_dir
        _store.set_data_dir(args.data_dir)  # the store read the variable at import
    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port)


def _positive_metres(text: str) -> float:
    """argparse type: a positive, finite length in metres."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of metres") from None
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive length in metres")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="trenchtwin",
        description="TrenchTwin — trench point cloud processing.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # demo
    p_demo = sub.add_parser("demo", help="Generate a synthetic demo scene and export all outputs.")
    p_demo.add_argument("--out", default="out", help="Output directory (default: out)")
    p_demo.add_argument("--name", default="demo", help="Project name")

    # process
    p_proc = sub.add_parser("process", help="Process a point cloud file.")
    p_proc.add_argument("file", help="Input file (.xyz .ply .las .laz …)")
    p_proc.add_argument("--out", default="out", help="Output directory")
    p_proc.add_argument(
        "--crs",
        default=None,
        help="CRS string, e.g. EPSG:25830 (with --control-points: the CRS of the map coordinates)",
    )
    p_proc.add_argument("--config", default=None, help="JSON string of AnalysisConfig overrides")
    p_proc.add_argument(
        "--control-points",
        default=None,
        metavar="CSV",
        help="Georeference with control points: CSV with columns name,x,y,z,e,n,h "
        "(see docs/GEOREFERENCING.md)",
    )
    p_proc.add_argument(
        "--fit-scale",
        action="store_true",
        help="With --control-points: also fit a scale factor (default: fixed at 1)",
    )
    p_proc.add_argument(
        "--exclude-outliers",
        action="store_true",
        help="With --control-points: refit without an identified outlier",
    )
    p_proc.add_argument(
        "--georef-tolerance",
        type=_positive_metres,
        default=None,
        metavar="M",
        help="With --control-points: horizontal residual tolerance in metres (default 0.05)",
    )
    p_proc.add_argument(
        "--georef-vertical-tolerance",
        type=_positive_metres,
        default=None,
        metavar="M",
        help="With --control-points: vertical residual tolerance in metres (default 0.10)",
    )

    # serve
    p_serve = sub.add_parser("serve", help="Start the API + 3D viewer.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--data-dir", default=None, help="Override TRENCHTWIN_DATA_DIR")

    args = parser.parse_args(argv)
    if args.command == "demo":
        _cmd_demo(args)
    elif args.command == "process":
        _cmd_process(args)
    elif args.command == "serve":
        _cmd_serve(args)


if __name__ == "__main__":
    main()
