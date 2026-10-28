"""Command line interface: ``trenchtwin demo | process | serve | benchmark``.

* ``demo``      generate the synthetic demo scene, process it and write every output next to a
                short table of measurements vs. ground truth.
* ``process``   run the pipeline on a point cloud file (.ply, .las/.laz, .xyz/.txt/.csv, .obj).
* ``serve``     start the REST API (uvicorn).
* ``benchmark`` run ``benchmarks/run_benchmark.py`` (source checkout only).

``demo`` and ``process`` write ``twin.dxf``, ``twin.geojson``, ``report.pdf``,
``viewer_data.json`` and ``scene.ply`` (the cleaned cloud) into the output directory.
"""
from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from . import __version__
from .models import Pipe, TwinResult

__all__ = ["OUTPUT_FILES", "app", "write_outputs"]

#: File names written by ``demo`` and ``process`` (keys of the dict returned by ``write_outputs``).
OUTPUT_FILES = ("twin.dxf", "twin.geojson", "report.pdf", "viewer_data.json", "scene.ply")

app = typer.Typer(
    name="trenchtwin",
    help="Turn a point cloud of an open trench into an as-built digital twin.",
    add_completion=False,
    no_args_is_help=True,
)

OutOption = Annotated[
    Path | None,
    typer.Option("--out", "-o", help="Output directory (created if missing).", show_default=False),
]
SeedOption = Annotated[int, typer.Option("--seed", help="Seed for the randomised stages.")]


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
def write_outputs(
    result: TwinResult,
    out_dir: str | Path,
    origin: tuple[float, float] = (0.0, 0.0),
    crs: str = "EPSG:25832",
    rotation_deg: float = 0.0,
) -> dict[str, Path]:
    """Write DXF, GeoJSON, PDF report, viewer bundle and cleaned cloud into ``out_dir``.

    ``origin`` and ``rotation_deg`` map local XY into the supplied ``crs`` coordinate frame in
    DXF and GeoJSON only. The caller must determine the transform and coordinate system.

    Returns:
        Mapping of file name (see :data:`OUTPUT_FILES`) to the path written.
    """
    from .export import export_dxf, export_geojson, export_viewer_bundle
    from .io import save_ply
    from .report import build_pdf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / name for name in OUTPUT_FILES}
    export_dxf(result, paths["twin.dxf"], origin=origin, rotation_deg=rotation_deg, crs=crs)
    export_geojson(result, paths["twin.geojson"], origin=origin, crs=crs,
                   rotation_deg=rotation_deg)
    build_pdf(result, paths["report.pdf"])
    export_viewer_bundle(result, out)
    save_ply(result.cloud, paths["scene.ply"])
    return paths


def _fail(message: str, code: int = 1) -> typer.Exit:
    """Print ``message`` to stderr and return the exception to raise."""
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a plain-text table; the first column is left aligned, the others right aligned."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(row: Sequence[str]) -> str:
        cells = [row[0].ljust(widths[0])] + [c.rjust(w) for c, w in zip(row[1:], widths[1:])]
        return "  ".join(cells).rstrip()

    rule = "  ".join("-" * w for w in widths)
    return "\n".join([fmt(headers), rule, *(fmt(r) for r in rows)])


def _num(value: float, decimals: int = 3) -> str:
    return f"{value:.{decimals}f}"


def _signed(value: float, decimals: int = 3) -> str:
    return f"{value:+.{decimals}f}"


def _pct(measured: float, truth: float) -> str:
    return f"{(measured - truth) / truth * 100.0:+.1f}%" if abs(truth) > 1e-12 else "-"


def _line_distance(point: np.ndarray, line_point: np.ndarray, direction: np.ndarray) -> float:
    """Distance from ``point`` to the infinite line through ``line_point`` along ``direction``."""
    d = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(d))
    rel = np.asarray(point, dtype=float) - np.asarray(line_point, dtype=float)
    if norm < 1e-12:
        return float(np.linalg.norm(rel))
    d = d / norm
    return float(np.linalg.norm(rel - (rel @ d) * d))


def _pipe_centre(pipe: Pipe) -> np.ndarray:
    mid = (np.asarray(pipe.start, dtype=float) + np.asarray(pipe.end, dtype=float)) / 2.0
    return mid if np.isfinite(mid).all() else np.asarray(pipe.axis_point, dtype=float)


def _match_pipes(pipes: Sequence[Pipe], truth_pipes: Sequence[dict]) -> list[tuple[int, int]]:
    """Optimal one-to-one matching ``(detected index, truth index)`` by axis distance."""
    if not pipes or not truth_pipes:
        return []
    from scipy.optimize import linear_sum_assignment

    cost = np.array(
        [
            [_line_distance(_pipe_centre(p), t["axis_point"], t["direction"]) for t in truth_pipes]
            for p in pipes
        ]
    )
    rows, cols = linear_sum_assignment(cost)
    return sorted((int(r), int(c)) for r, c in zip(rows, cols))


def _qa_lines(result: TwinResult) -> list[str]:
    qa = result.qa
    n_err = sum(1 for i in qa.issues if i.severity == "error")
    n_warn = sum(1 for i in qa.issues if i.severity == "warning")
    verdict = "PASSED" if qa.passed else "FAILED"
    lines = [f"QA: {verdict} ({n_err} error(s), {n_warn} warning(s), {len(qa.issues)} issue(s))"]
    for issue in qa.issues:
        lines.append(f"  [{issue.severity}] {issue.code}: {issue.message}")
    return lines


def _measurement_rows(result: TwinResult) -> list[list[str]]:
    """Rows ``[metric, measured]`` for a result without ground truth."""
    m = result.measurements
    rows = [
        ["Length (m)", _num(m.length_m)],
        ["Mean width (m)", _num(m.mean_width_m)],
        ["Max depth (m)", _num(m.max_depth_m)],
        ["Mean depth (m)", _num(m.mean_depth_m)],
        ["Volume (m3)", _num(m.volume_m3)],
        ["Pipes detected", str(m.n_pipes)],
        ["Points used", str(m.point_count)],
    ]
    for i, d in enumerate(m.pipe_diameters_mm, start=1):
        rows.append([f"Pipe {i} diameter (mm)", _num(d, 1)])
    return rows


def _gross_volume(truth: dict[str, Any]) -> float:
    """Gross excavated volume of the truth scene (``width * length * depth``, pipes not subtracted).

    ``truth["volume_m3"]`` is net of the pipes, but ``Measurements.volume_m3`` integrates the
    ground-to-floor depth and does not subtract pipes (``docs/ARCHITECTURE.md``, section 7), so
    only the gross value is a like-for-like truth for it (the benchmark scores the same way).
    """
    pipe_volume = sum(
        np.pi * float(p["radius"]) ** 2 * float(truth["length"]) for p in truth.get("pipes", [])
    )
    return float(truth["volume_m3"]) + float(pipe_volume)


VOLUME_NOTE = "Volume: gross excavated volume (pipes not subtracted); the truth uses the same."


def _truth_rows(result: TwinResult, truth: dict[str, Any]) -> list[list[str]]:
    """Rows ``[metric, measured, truth, error, error %]`` comparing measurements to ``truth``."""
    m = result.measurements

    def row(label: str, measured: float, expected: float, decimals: int = 3) -> list[str]:
        return [
            label,
            _num(measured, decimals),
            _num(expected, decimals),
            _signed(measured - expected, decimals),
            _pct(measured, expected),
        ]

    rows = [
        row("Length (m)", m.length_m, truth["length"]),
        row("Mean width (m)", m.mean_width_m, truth["width"]),
        row("Max depth (m)", m.max_depth_m, truth.get("max_depth_m", truth["depth"])),
        row("Mean depth (m)", m.mean_depth_m, truth["depth"]),
        row("Volume (m3)", m.volume_m3, _gross_volume(truth)),
    ]
    truth_pipes = list(truth.get("pipes", []))
    rows.append(
        [
            "Pipes detected",
            str(len(result.pipes)),
            str(len(truth_pipes)),
            f"{len(result.pipes) - len(truth_pipes):+d}",
            "",
        ]
    )
    matches = _match_pipes(result.pipes, truth_pipes)
    matched_det = {d for d, _ in matches}
    matched_truth = {t for _, t in matches}
    for d, t in matches:
        pipe, tp = result.pipes[d], truth_pipes[t]
        rows.append(
            row(f"Pipe {d + 1} diameter (mm)", 2000.0 * pipe.radius, 2000.0 * tp["radius"], 1)
        )
        err_mm = 1000.0 * _line_distance(_pipe_centre(pipe), tp["axis_point"], tp["direction"])
        rows.append(
            [f"Pipe {d + 1} axis offset (mm)", _num(err_mm, 1), "0.0", _signed(err_mm, 1), ""]
        )
    for d, pipe in enumerate(result.pipes):
        if d not in matched_det:
            diameter = _num(2000.0 * pipe.radius, 1)
            rows.append([f"Pipe {d + 1} diameter (mm)", diameter, "-", "-", ""])
    for t, tp in enumerate(truth_pipes):
        if t not in matched_truth:
            diameter = _num(2000.0 * tp["radius"], 1)
            rows.append([f"Missed pipe {t + 1} diameter (mm)", "-", diameter, "-", ""])
    return rows


def _echo_files(paths: dict[str, Path]) -> None:
    typer.echo("Files:")
    for path in paths.values():
        size_kb = path.stat().st_size / 1024.0
        typer.echo(f"  {path}  ({size_kb:,.0f} kB)")


# --------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------
def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"trenchtwin {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", help="Show the version and exit.", callback=_version_callback, is_eager=True
        ),
    ] = False,
) -> None:
    """Turn a point cloud of an open trench into an as-built digital twin."""


@app.command()
def demo(out: OutOption = None, seed: SeedOption = 0) -> None:
    """Generate the synthetic demo scene, process it and write all outputs (default: out/demo)."""
    from .pipeline import process as run_pipeline
    from .synthetic import default_scene

    out_dir = out if out is not None else Path("out") / "demo"
    cloud, truth = default_scene(seed=seed)
    typer.echo(f"Demo scene: {len(cloud):,} points, 10 m trench, 2 pipes (seed {seed}).")
    try:
        result = run_pipeline(cloud, seed=seed)
        paths = write_outputs(result, out_dir)
    except ValueError as exc:
        raise _fail(str(exc)) from exc

    typer.echo("")
    typer.echo(
        _table(["Measurement", "Measured", "Truth", "Error", "Error %"], _truth_rows(result, truth))
    )
    typer.echo(VOLUME_NOTE)
    typer.echo("")
    for line in _qa_lines(result):
        typer.echo(line)
    typer.echo("")
    _echo_files(paths)


@app.command()
def process(
    file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Point cloud (.ply .las .laz .xyz .txt .csv .obj).",
        ),
    ],
    out: OutOption = None,
    seed: SeedOption = 0,
    clean: Annotated[
        bool, typer.Option("--clean/--no-clean", help="Voxel-downsample and remove outliers first.")
    ] = True,
    crs: Annotated[
        str, typer.Option(help="Caller-supplied CRS label in GeoJSON and DXF summary.")
    ] = "EPSG:25832",
    origin_x: Annotated[
        float, typer.Option(help="Map easting of local (0, 0) after rotation (DXF and GeoJSON).")
    ] = 0.0,
    origin_y: Annotated[
        float, typer.Option(help="Map northing of local (0, 0) after rotation (DXF and GeoJSON).")
    ] = 0.0,
    rotation_deg: Annotated[
        float, typer.Option(help="Counter-clockwise local-to-map XY rotation in degrees.")
    ] = 0.0,
) -> None:
    """Process a point cloud file and write all outputs (default: out/<file name>)."""
    from .io import load_cloud

    out_dir = out if out is not None else Path("out") / file.stem
    try:
        cloud = load_cloud(file)
        typer.echo(f"Loaded {len(cloud):,} points from {file}.")
        from .pipeline import process as run_pipeline

        result = run_pipeline(cloud, clean=clean, seed=seed)
        paths = write_outputs(result, out_dir, origin=(origin_x, origin_y), crs=crs,
                              rotation_deg=rotation_deg)
    except (ValueError, OSError) as exc:
        raise _fail(str(exc)) from exc

    typer.echo("")
    typer.echo(_table(["Measurement", "Measured"], _measurement_rows(result)))
    typer.echo("")
    for line in _qa_lines(result):
        typer.echo(line)
    typer.echo("")
    _echo_files(paths)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="TCP port.", min=1, max=65535)] = 8000,
) -> None:
    """Start the REST API (uvicorn) serving trenchtwin.api:app."""
    import uvicorn

    uvicorn.run("trenchtwin.api:app", host=host, port=port)


def _benchmark_script() -> Path | None:
    """Locate ``benchmarks/run_benchmark.py`` (source checkout or current directory)."""
    candidates = (
        Path(__file__).resolve().parents[2] / "benchmarks" / "run_benchmark.py",
        Path.cwd() / "benchmarks" / "run_benchmark.py",
    )
    return next((c for c in candidates if c.is_file()), None)


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def benchmark(ctx: typer.Context) -> None:
    """Run the accuracy benchmark (benchmarks/run_benchmark.py); extra arguments are passed on."""
    script = _benchmark_script()
    if script is None:
        raise _fail("benchmarks/run_benchmark.py not found (the benchmark needs a source checkout)")
    proc = subprocess.run([sys.executable, str(script), *ctx.args], check=False)
    if proc.returncode != 0:
        raise typer.Exit(proc.returncode)


if __name__ == "__main__":  # pragma: no cover
    app()
