"""TrenchTwin command-line interface."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trenchtwin.model import Analysis, PointCloud

#: One output file: its name and a function that writes it to the given path.
_Output = tuple[str, Callable[[Path], object]]


def _one_line(exc: BaseException, limit: int = 200) -> str:
    """``Type: first line of the message``, shortened, for a one-line error report."""
    lines = str(exc).strip().splitlines()
    text = f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _write_outputs(out: Path, outputs: Sequence[_Output], *, verbose: bool) -> list[str]:
    """Write each output; one that fails is reported on stderr and skipped.

    A failure in one deliverable (say the PDF) must not cost the user the others, so every
    output is attempted. A failed output leaves no file behind (neither a partial one nor
    one from an earlier run). Returns the names of the outputs that could not be written.
    """
    failed: list[str] = []
    for name, write in outputs:
        path = out / name
        try:
            write(path)
        except Exception as exc:  # report it, keep the other outputs
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            print(f"Error: could not write {name}: {_one_line(exc)}", file=sys.stderr)
            failed.append(name)
            continue
        if verbose:
            print(f"  {name}")
    return failed


def _outputs(cloud: PointCloud, result: Analysis, name: str) -> list[_Output]:
    """Every output of a run, the data first: analysis.json, GeoJSON, CSV and the classified
    clouds come before the drawn deliverables (HTML/PDF report, DXF drawing)."""
    from trenchtwin.export import (
        analysis_to_dict,
        profile_csv,
        sections_csv,
        to_dxf,
        to_geojson,
        utilities_csv,
    )
    from trenchtwin.io import write_cloud
    from trenchtwin.report import render_html, render_pdf

    def text(render: Callable[[], str]) -> Callable[[Path], object]:
        # UTF-8 whatever the locale: the DXF R2018 and the HTML report declare UTF-8, and a
        # cp1252 (Windows) or Latin-1 default would garble "m³", "ß" or "Ø" in them.
        return lambda path: path.write_text(render(), encoding="utf-8")

    def classified(path: Path) -> None:
        write_cloud(cloud, path, labels=result.labels)

    clouds = ["classified.ply"]
    if importlib.util.find_spec("laspy") is not None:
        import laspy

        clouds.append("classified.las")
        if laspy.LazBackend.detect_available():
            clouds.append("classified.laz")

    return [
        ("analysis.json", text(lambda: json.dumps(analysis_to_dict(result), indent=2))),
        ("trench.geojson", text(lambda: json.dumps(to_geojson(result), indent=2))),
        ("sections.csv", text(lambda: sections_csv(result))),
        ("profile.csv", text(lambda: profile_csv(result))),
        ("utilities.csv", text(lambda: utilities_csv(result))),
        *((c, classified) for c in clouds),
        ("report.html", text(lambda: render_html(result, title=f"TrenchTwin — {name}"))),
        ("report.pdf", lambda path: path.write_bytes(render_pdf(result, title=name))),
        ("drawing.dxf", text(lambda: to_dxf(result, title=name))),
    ]


def _exit_if_failed(failed: list[str]) -> None:
    if failed:
        print(f"Failed to write: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)


def _cmd_demo(args: argparse.Namespace) -> None:

    from trenchtwin.config import AnalysisConfig
    from trenchtwin.core import AnalysisError, analyze
    from trenchtwin.synthetic import default_scene
    from trenchtwin.truth import compare_to_truth, format_truth_table

    print("Generating synthetic demo scene…")
    cloud, truth = default_scene()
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
    failed = _write_outputs(out, _outputs(cloud, result, name), verbose=True)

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

    print("\nMeasured vs. ground truth (synthetic scene):")
    print(format_truth_table(compare_to_truth(result, truth)))
    _exit_if_failed(failed)


def _cmd_process(args: argparse.Namespace) -> None:
    from trenchtwin.config import AnalysisConfig
    from trenchtwin.core import AnalysisError, analyze
    from trenchtwin.io import CloudFormatError, load_scan
    from trenchtwin.io._crs import normalize_crs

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
        # With control points, --crs names the map coordinates: the scan itself is local.
        scan_crs = None if args.control_points else args.crs or None
        scan = load_scan(path, crs=scan_crs, up_axis=args.up_axis, units=args.units)
    except CloudFormatError as exc:
        print(f"Error reading cloud: {exc}", file=sys.stderr)
        sys.exit(1)
    except OSError as exc:
        print(f"Error: cannot read {path}: {exc.strerror or exc}", file=sys.stderr)
        sys.exit(1)
    cloud = scan.cloud
    print(f"  {len(cloud):,} points; {scan.describe()}")
    for warning in scan.warnings:
        print(f"  Warning: {warning}", file=sys.stderr)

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
                crs=normalize_crs(args.crs, strict=True),  # the file's own CRS no longer applies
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
        # Settings that are certainly right are not blamed for an implausible result.
        result = analyze(cloud, config, settled=scan.settled)
    except AnalysisError as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        sys.exit(1)
    if georef_fit is not None:
        from trenchtwin.georef import attach_georef

        result = attach_georef(result, georef_fit)
    result.warnings.extend(scan.warnings)  # the result depends on these automatic choices

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = path.stem

    failed = _write_outputs(out, _outputs(cloud, result, name), verbose=False)

    print(f"Status: {result.status.value.upper()} | {out}/")
    print(
        f"  Length {result.geometry.length:.2f} m  Depth {result.geometry.depth_mean:.2f} m"
        f"  Utilities {len(result.utilities)}"
    )
    _exit_if_failed(failed)


def _cmd_serve(args: argparse.Namespace) -> None:
    import os

    import uvicorn

    from trenchtwin.api import _store, create_app
    from trenchtwin.api._app import SEGMENTATION_WEIGHTS_ENV

    if args.data_dir:
        os.environ["TRENCHTWIN_DATA_DIR"] = args.data_dir
        _store.set_data_dir(args.data_dir)  # the store read the variable at import
    if args.segmentation_weights:
        weights = Path(args.segmentation_weights)
        if not weights.is_file():
            print(f"No segmentation model at {weights}", file=sys.stderr)
            sys.exit(2)
        os.environ[SEGMENTATION_WEIGHTS_ENV] = str(weights.resolve())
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


def _choice(aliases: dict[str, str]) -> Callable[[str], str]:
    """argparse type: case and blanks ignored, ``aliases`` mapped (``choices`` then checks)."""

    def convert(text: str) -> str:
        text = text.strip().lower()
        return aliases.get(text, text)

    return convert


def _join_negative_axes(argv: list[str]) -> list[str]:
    """``--up-axis -y`` → ``--up-axis=-y``: argparse takes ``-y`` for an option otherwise."""
    out: list[str] = []
    for token in argv:
        if out and out[-1] == "--up-axis" and token.strip().lower() in ("-x", "-y", "-z"):
            out[-1] = f"--up-axis={token}"
        else:
            out.append(token)
    return out


def main(argv: list[str] | None = None) -> None:
    from trenchtwin.io import UNITS, UP_AXES, UP_AXIS_ALIASES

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
    p_proc.add_argument("file", help="Input file (.ply .obj .las .laz .xyz .txt .csv .pts)")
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
    p_proc.add_argument(
        "--up-axis",
        default="auto",
        type=_choice(UP_AXIS_ALIASES),
        choices=UP_AXES,
        metavar="{" + ",".join(UP_AXES) + "}",
        help="Vertical axis of the file (default: auto, detected from the trench's shape; "
        "+x, +y and +z are accepted too). Phone apps (ARKit) export y-up.",
    )
    p_proc.add_argument(
        "--units",
        default="auto",
        type=_choice({}),
        choices=UNITS,
        help="Length unit of the file (default: auto, detected from point spacing and size).",
    )

    # serve
    p_serve = sub.add_parser("serve", help="Start the API + 3D viewer.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--data-dir", default=None, help="Override TRENCHTWIN_DATA_DIR")
    p_serve.add_argument(
        "--segmentation-weights",
        default=None,
        help="Trained utility segmentation model for every analysis (needs trenchtwin[learned])",
    )

    args = parser.parse_args(_join_negative_axes(sys.argv[1:] if argv is None else argv))
    if args.command == "demo":
        _cmd_demo(args)
    elif args.command == "process":
        _cmd_process(args)
    elif args.command == "serve":
        _cmd_serve(args)


if __name__ == "__main__":
    main()
