"""Accuracy benchmark: analyze() on synthetic scenes vs exact ground truth.

Usage:
    python -m trenchtwin.bench
    python -m trenchtwin.bench --markdown docs/BENCHMARK.md
    python -m trenchtwin.bench --json out/bench.json
    python -m trenchtwin.bench --opentrench scan.ply --repeats 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

_OPENTRENCH_UTILITY_CLASSES = (0, 1, 3)

SCENES = [
    {
        "name": "basic",
        "length": 10.0,
        "width": 1.2,
        "depth": 1.5,
        "yaw_deg": 17.0,
        "tilt_deg": 2.0,
        "density": 1500.0,
        "seed": 0,
    },
    {
        "name": "rotated",
        "length": 8.0,
        "width": 1.0,
        "depth": 1.2,
        "yaw_deg": 91.0,
        "tilt_deg": 3.0,
        "density": 1200.0,
        "seed": 1,
    },
    {
        "name": "low-density",
        "length": 6.0,
        "width": 1.2,
        "depth": 1.4,
        "yaw_deg": 45.0,
        "tilt_deg": 1.0,
        "density": 600.0,
        "seed": 2,
    },
    {
        "name": "tilted",
        "length": 12.0,
        "width": 1.4,
        "depth": 1.8,
        "yaw_deg": 163.0,
        "tilt_deg": 5.0,
        "density": 1000.0,
        "seed": 3,
    },
    # Stress scenes. All use existing generator parameters (pipes / noise_std /
    # outlier_fraction); no per-scene tolerance overrides: every scene measured within the
    # global tolerances on the current pipeline, so a failure here is a real regression.
    {
        "name": "noisy",
        "length": 10.0,
        "width": 1.2,
        "depth": 1.5,
        "yaw_deg": 31.0,
        "tilt_deg": 2.0,
        "density": 1400.0,
        "noise_std": 0.010,  # ~3x the basic scene: robust estimators must absorb it
        "seed": 4,
    },
    {
        "name": "very-low-density",
        "length": 8.0,
        "width": 1.2,
        "depth": 1.5,
        "yaw_deg": 62.0,
        "tilt_deg": 1.5,
        "density": 400.0,  # ~4x sparser than low-density
        "seed": 5,
    },
    {
        "name": "two-pipes",
        "length": 10.0,
        "width": 1.2,
        "depth": 1.5,
        "yaw_deg": 23.0,
        "tilt_deg": 2.0,
        "density": 1500.0,
        # Two different diameters at different offsets/heights: multi-utility matching.
        "pipes": [
            {"radius": 0.055, "offset": -0.28, "z": -1.5 + 0.055},
            {"radius": 0.080, "offset": 0.25, "z": -1.5 + 0.080},
        ],
        "seed": 6,
    },
    {
        "name": "deep-wide",
        "length": 18.0,
        "width": 1.8,
        "depth": 2.6,
        "yaw_deg": 47.0,
        "tilt_deg": 2.0,
        "density": 1200.0,
        "seed": 7,
    },
    {
        "name": "cluttered",
        "length": 9.0,
        "width": 1.2,
        "depth": 1.5,
        "yaw_deg": 75.0,
        "tilt_deg": 2.0,
        "density": 1400.0,
        "outlier_fraction": 0.02,  # 10x the default: statistical outlier removal must cope
        "seed": 8,
    },
    {
        "name": "pipe-free",
        "length": 10.0,
        "width": 1.2,
        "depth": 1.5,
        "yaw_deg": 17.0,
        "tilt_deg": 2.0,
        "density": 1500.0,
        "pipes": [],
        "seed": 9,
    },
]

# Tolerances (from CLAUDE.md quality bar)
TOL_LENGTH_M = 0.10
TOL_DEPTH_M = 0.05
TOL_WIDTH_M = 0.05
TOL_VOLUME_PCT = 5.0
TOL_PIPE_POS_M = 0.05
TOL_PIPE_DIAMETER_MM = 6.0


@dataclass
class SceneResult:
    name: str
    length_err_m: float
    depth_err_m: float
    width_err_m: float
    volume_err_pct: float
    pipes_expected: int
    pipes_detected: int
    pipe_pos_err_m: float | None
    pipe_diameter_err_mm: float | None
    time_ms: float
    passed: bool


def _run_scene(scene: dict) -> SceneResult:
    import inspect

    from trenchtwin.config import AnalysisConfig
    from trenchtwin.core import analyze
    from trenchtwin.synthetic import generate_trench

    # Optional scene parameters default to the generator's own defaults, read
    # from its signature so the bench can never silently diverge from it.
    gen_defaults = {
        name: param.default for name, param in inspect.signature(generate_trench).parameters.items()
    }
    cloud, truth = generate_trench(
        length=scene["length"],
        width=scene["width"],
        depth=scene["depth"],
        yaw_deg=scene["yaw_deg"],
        tilt_deg=scene["tilt_deg"],
        density=scene["density"],
        seed=scene["seed"],
        # Optional scene parameters fall back to the generator's own defaults.
        noise_std=scene.get("noise_std", gen_defaults["noise_std"]),
        outlier_fraction=scene.get("outlier_fraction", gen_defaults["outlier_fraction"]),
        pipes=scene.get("pipes"),
    )
    t0 = time.perf_counter()
    result = analyze(cloud, AnalysisConfig())
    elapsed_ms = (time.perf_counter() - t0) * 1000

    g = result.geometry
    length_err = abs(g.length - truth["length"])
    depth_err = abs(g.depth_mean - truth["depth"])
    width_err = abs(g.width_bottom - truth["width"])
    vol_truth = truth["volume_m3"]
    volume_err_pct = abs(g.volume - vol_truth) / max(vol_truth, 1e-9) * 100.0

    truth_pipes = truth["pipes"]
    n_expected = len(truth_pipes)
    n_detected = len(result.utilities)

    pipe_pos_err: float | None = None
    pipe_diameter_err: float | None = None
    if truth_pipes and result.utilities:
        expected_axes = np.array([pipe["axis_point"] for pipe in truth_pipes])
        detected_axes = np.array([utility.axis_point for utility in result.utilities])
        position_errors = np.linalg.norm(expected_axes[:, None] - detected_axes, axis=2)
        expected_diameters = np.array([pipe["radius"] * 2000 for pipe in truth_pipes])
        detected_diameters = np.array([utility.diameter_mm for utility in result.utilities])
        diameter_errors = np.abs(expected_diameters[:, None] - detected_diameters)
        scores = np.maximum(
            position_errors / TOL_PIPE_POS_M, diameter_errors / TOL_PIPE_DIAMETER_MM
        )
        # Prefer a complete in-tolerance assignment whenever one exists.
        pairs = linear_sum_assignment(scores + (scores > 1) * n_expected)
        pipe_pos_err = float(position_errors[pairs].max())
        pipe_diameter_err = float(diameter_errors[pairs].max())

    ok = (
        length_err <= TOL_LENGTH_M
        and depth_err <= TOL_DEPTH_M
        and width_err <= TOL_WIDTH_M
        and volume_err_pct <= TOL_VOLUME_PCT
        and not result.pipe_fitting_skipped
        and n_detected == n_expected
        and (pipe_pos_err is None or pipe_pos_err <= TOL_PIPE_POS_M)
        and (pipe_diameter_err is None or pipe_diameter_err <= TOL_PIPE_DIAMETER_MM)
    )

    return SceneResult(
        name=scene["name"],
        length_err_m=round(length_err, 4),
        depth_err_m=round(depth_err, 4),
        width_err_m=round(width_err, 4),
        volume_err_pct=round(volume_err_pct, 2),
        pipes_expected=n_expected,
        pipes_detected=n_detected,
        pipe_pos_err_m=round(pipe_pos_err, 4) if pipe_pos_err is not None else None,
        pipe_diameter_err_mm=round(pipe_diameter_err, 2) if pipe_diameter_err is not None else None,
        time_ms=round(elapsed_ms, 0),
        passed=ok,
    )


def _ascii_table(results: list[SceneResult]) -> str:
    hdr = ["Scene", "L err", "D err", "W err", "Vol%", "Pipes", "Pos err", "Diam err", "ms", ""]
    rows = []
    for r in results:
        rows.append(
            [
                r.name,
                f"{r.length_err_m:.3f}",
                f"{r.depth_err_m:.3f}",
                f"{r.width_err_m:.3f}",
                f"{r.volume_err_pct:.1f}",
                f"{r.pipes_detected}/{r.pipes_expected}",
                f"{r.pipe_pos_err_m:.3f}" if r.pipe_pos_err_m is not None else "—",
                f"{r.pipe_diameter_err_mm:.1f}" if r.pipe_diameter_err_mm is not None else "—",
                f"{r.time_ms:.0f}",
                "✓" if r.passed else "✗",
            ]
        )
    col_w = [max(len(hdr[j]), max(len(row[j]) for row in rows)) for j in range(len(hdr))]
    sep = "+" + "+".join("-" * (w + 2) for w in col_w) + "+"

    def fmt_row(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(col_w[j]) for j, c in enumerate(cells)) + " |"

    lines = [sep, fmt_row(hdr), sep.replace("-", "=")]
    for row in rows:
        lines.append(fmt_row(row))
    lines.append(sep)
    all_ok = all(r.passed for r in results)
    lines.append(f"\nOverall: {'PASS ✓' if all_ok else 'FAIL ✗'}")
    lines.append(
        f"Tolerances: L≤{TOL_LENGTH_M}m  D≤{TOL_DEPTH_M}m  W≤{TOL_WIDTH_M}m  "
        f"Vol≤{TOL_VOLUME_PCT}%  PipePos≤{TOL_PIPE_POS_M}m  PipeDiam≤{TOL_PIPE_DIAMETER_MM}mm"
    )
    return "\n".join(lines)


def _markdown_table(results: list[SceneResult]) -> str:
    lines = [
        "# TrenchTwin Benchmark",
        "",
        f"Generated by `python -m trenchtwin.bench`. "
        f"{len(results)} synthetic scenes with exact ground truth.",
        "",
        f"**Tolerances:** length ≤ {TOL_LENGTH_M} m, depth ≤ {TOL_DEPTH_M} m, "
        f"width ≤ {TOL_WIDTH_M} m, volume ≤ {TOL_VOLUME_PCT} %, "
        f"pipe position ≤ {TOL_PIPE_POS_M} m, pipe diameter ≤ {TOL_PIPE_DIAMETER_MM} mm.",
        "",
        "A scene must complete the pipe search and report exactly the expected number of pipes. "
        "Position and diameter columns show the worst error among one-to-one matches. "
        "Time measures analysis only, starting from an in-memory point cloud.",
        "",
        "| Scene | L err (m) | D err (m) | W err (m) | Vol err (%) | Pipes | Pos err (m) "
        "| Diam err (mm) | Time (ms) | Pass |",
        "|-------|----------:|----------:|----------:|------------:|-------|------------:|-------------:|----------:|:----:|",
    ]
    for r in results:
        pos = f"{r.pipe_pos_err_m:.3f}" if r.pipe_pos_err_m is not None else "—"
        diameter = f"{r.pipe_diameter_err_mm:.1f}" if r.pipe_diameter_err_mm is not None else "—"
        mark = "✓" if r.passed else "✗"
        lines.append(
            f"| {r.name} | {r.length_err_m:.3f} | {r.depth_err_m:.3f} | {r.width_err_m:.3f} "
            f"| {r.volume_err_pct:.1f} | {r.pipes_detected}/{r.pipes_expected} "
            f"| {pos} | {diameter} | {r.time_ms:.0f} | {mark} |"
        )
    all_ok = all(r.passed for r in results)
    lines += ["", f"**Overall: {'PASS ✓' if all_ok else 'FAIL ✗'}**", ""]
    return "\n".join(lines)


def run_benchmark() -> list[SceneResult]:
    results = []
    for scene in SCENES:
        print(f"  {scene['name']}…", end=" ", flush=True)
        r = _run_scene(scene)
        results.append(r)
        print("✓" if r.passed else "✗")
    return results


def _opentrench_classes(path: Path, count: int) -> NDArray[np.uint8]:
    from trenchtwin.io import read_labels

    classes = read_labels(path)
    if classes is None or len(classes) != count or np.any(classes > 4):
        raise ValueError(f"{path.name}: expected OpenTrench3D point classes (0–4).")
    return classes


def _opentrench_scores(
    reference: NDArray[np.uint8], predicted: NDArray[np.bool_]
) -> dict[str, int | float | None]:
    utility = np.isin(reference, _OPENTRENCH_UTILITY_CLASSES)
    true_positive = int(np.count_nonzero(utility & predicted))
    false_positive = int(np.count_nonzero((reference == 2) & predicted))
    reference_count = int(np.count_nonzero(utility))
    predicted_count = true_positive + false_positive
    union = reference_count + false_positive
    return {
        "scored_points": int(np.count_nonzero(reference != 4)),
        "reference_utility_points": reference_count,
        "true_positive_points": true_positive,
        "false_positive_points": false_positive,
        "false_negative_points": reference_count - true_positive,
        "point_precision": true_positive / predicted_count if predicted_count else None,
        "point_recall": true_positive / reference_count if reference_count else None,
        "point_iou": true_positive / union if union else None,
    }


def _guided_scores(
    xyz: NDArray[np.float64],
    hints: NDArray[np.bool_],
    reference: NDArray[np.uint8],
    predicted: NDArray[np.bool_],
    fitted_runs: int,
) -> dict[str, int | float | bool | None]:
    from trenchtwin.core._guided import recover_guided_pipe

    attempted = fitted_runs == 0
    recovered_runs = 0
    elapsed_ms = None
    if attempted:
        started = time.perf_counter()
        recovered = recover_guided_pipe(xyz, hints)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        if recovered is not None:
            _, indices = recovered
            predicted = predicted.copy()
            predicted[indices] = True
            recovered_runs = 1
    return {
        **_opentrench_scores(reference, predicted),
        "attempted": attempted,
        "recovered_runs": recovered_runs,
        "search_ms": elapsed_ms,
    }


def _run_opentrench(
    path: Path, repeats: int, prediction_path: Path | None = None, *, guided: bool = False
) -> dict[str, object]:
    from trenchtwin.core import analyze
    from trenchtwin.io import read_cloud
    from trenchtwin.model import Label

    cloud = read_cloud(path)
    reference = _opentrench_classes(path, len(cloud))
    comparison: dict[str, object] = {}
    hints = None
    if prediction_path is not None:
        if prediction_path.suffix.lower() != ".ply" or prediction_path.samefile(path):
            raise ValueError("Predictions must be a separate PLY file with OpenTrench3D classes.")
        prediction_cloud = read_cloud(prediction_path)
        if not (
            np.array_equal(prediction_cloud.xyz, cloud.xyz)
            and np.array_equal(prediction_cloud.offset, cloud.offset)
        ):
            raise ValueError(
                f"{prediction_path.name}: expected the same vertex coordinates in the same order."
            )
        classes = _opentrench_classes(prediction_path, len(cloud))
        hints = np.isin(classes, _OPENTRENCH_UTILITY_CLASSES)
        comparison["external_predictions"] = {
            "file": prediction_path.name,
            **_opentrench_scores(reference, hints),
        }

    # Classes are kept outside the input to analyze(). Class 4 is unscored.
    observed_times = []
    result = analyze(cloud)
    observed_times.append(result.timings_ms["total"])
    for _ in range(repeats - 1):
        result = analyze(cloud)
        observed_times.append(result.timings_ms["total"])
    predicted = result.labels == Label.UTILITY
    if guided and hints is not None:
        comparison["guided_fallback"] = _guided_scores(
            cloud.xyz, hints, reference, predicted, len(result.utilities)
        )
    return {
        "scan": path.name,
        "points": len(cloud),
        **_opentrench_scores(reference, predicted),
        "fitted_runs": len(result.utilities),
        "pipe_fitting_skipped": result.pipe_fitting_skipped,
        "qa": result.status.value,
        "repeats": repeats,
        "analysis_ms_p50": round(float(np.median(observed_times)), 2),
        "analysis_ms_p95": round(float(np.percentile(observed_times, 95)), 2),
        **comparison,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TrenchTwin accuracy benchmark")
    parser.add_argument("--markdown", metavar="PATH", help="Write markdown results to PATH")
    parser.add_argument("--json", metavar="PATH", help="Write JSON results to PATH")
    parser.add_argument("--opentrench", metavar="PLY", action="append", type=Path)
    parser.add_argument(
        "--opentrench-predictions",
        metavar="PLY",
        action="append",
        type=Path,
        help="External predicted classes, one PLY per reference in the same order",
    )
    parser.add_argument(
        "--opentrench-guided",
        action="store_true",
        help="Evaluate the experimental geometry check of predicted pipe points",
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="Runs per labelled OpenTrench3D scan"
    )
    args = parser.parse_args(argv)
    if args.opentrench_guided and not args.opentrench_predictions:
        parser.error("--opentrench-guided requires --opentrench-predictions")

    if args.opentrench:
        if args.markdown or args.repeats < 1:
            parser.error("--opentrench takes a positive repeat count and JSON output only")
        predictions = args.opentrench_predictions or [None] * len(args.opentrench)
        if len(predictions) != len(args.opentrench):
            parser.error("--opentrench-predictions requires one PLY per reference scan")
        try:
            rows = [
                _run_opentrench(path, args.repeats, prediction, guided=args.opentrench_guided)
                for path, prediction in zip(args.opentrench, predictions, strict=True)
            ]
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        payload = json.dumps(rows, indent=2)
        if args.json:
            p = Path(args.json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return
    if args.repeats != 1:
        parser.error("--repeats requires --opentrench")
    if args.opentrench_predictions:
        parser.error("--opentrench-predictions requires --opentrench")

    print("Running TrenchTwin benchmark…")
    results = run_benchmark()
    table = _ascii_table(results)
    print(table)

    if args.markdown:
        p = Path(args.markdown)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_markdown_table(results), encoding="utf-8")
        print(f"\nMarkdown written to {p}")

    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
        print(f"JSON written to {p}")

    sys.exit(0 if all(r.passed for r in results) else 1)


if __name__ == "__main__":
    main()
