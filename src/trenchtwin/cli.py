"""TrenchTwin command-line interface."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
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
        return lambda path: path.write_text(render())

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
    print(f"  Utilities:  {len(result.utilities)}")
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
    from trenchtwin.io import CloudFormatError, read_cloud

    path = Path(args.file)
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

    from trenchtwin.api import create_app

    if args.data_dir:
        os.environ["TRENCHTWIN_DATA_DIR"] = args.data_dir
    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port)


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
    p_proc.add_argument("--crs", default=None, help="CRS string, e.g. EPSG:25830")
    p_proc.add_argument("--config", default=None, help="JSON string of AnalysisConfig overrides")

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
