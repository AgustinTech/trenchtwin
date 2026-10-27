"""Regenerate the exploratory synthetic robustness report.

Run ``.venv/bin/python benchmarks/run_robustness.py`` from the repository root. The report is
deterministic for a given package version, except for elapsed time (which is intentionally omitted).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

if __package__:
    from .robustness_scenes import CASE_NAMES, CURVE_AMPLITUDE_M, LENGTH_M, make_scene
else:
    from robustness_scenes import CASE_NAMES, CURVE_AMPLITUDE_M, LENGTH_M, make_scene
from trenchtwin.pipeline import process

SEEDS = (17, 23, 41)
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = REPO_ROOT / "docs" / "ROBUSTNESS.md"


def evaluate(case: str, seed: int) -> dict[str, object]:
    """Score a stress scene after inference, with no references passed to the pipeline."""
    scene = make_scene(case, seed)
    row: dict[str, object] = {"case": case, "seed": seed, "points": len(scene.cloud)}
    try:
        result = process(scene.cloud, seed=seed)
    except Exception as exc:  # noqa: BLE001 - every pipeline exception is a failed stress case
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    row["error"] = None
    row["depth_err_cm"] = 100 * (result.trench.depth - scene.depth_m)
    row["width_err_cm"] = 100 * (result.trench.width - scene.width_m)
    row["length_err_cm"] = 100 * (result.trench.length - scene.length_m)
    row["qa_passed"] = result.qa.passed
    row["n_pipes"] = len(result.pipes)

    if case == "curved":
        line = np.asarray(result.trench.centre_line, dtype=float) - scene.reference_centre
        u = line @ scene.reference_axis
        v = line @ scene.reference_lateral
        expected_v = CURVE_AMPLITUDE_M * np.cos(math.pi * u / LENGTH_M)
        row["centreline_max_err_cm"] = float(100 * np.max(np.abs(v - expected_v)))
    else:
        row["centreline_max_err_cm"] = None

    if scene.pipe_midpoint is None:
        row["pipe_match"] = "0/0"
        row["false_pipes"] = len(result.pipes)
        row["radius_err_mm"] = None
        row["axis_err_deg"] = None
        return row

    assert scene.pipe_direction is not None and scene.pipe_radius_m is not None
    distances = []
    for pipe in result.pipes:
        delta = np.asarray(pipe.axis_point, dtype=float) - scene.pipe_midpoint
        transverse = delta - float(delta @ scene.pipe_direction) * scene.pipe_direction
        distances.append(float(np.linalg.norm(transverse)))
    nearest = int(np.argmin(distances)) if distances else -1
    if nearest < 0 or distances[nearest] > 0.12:
        row["pipe_match"] = "0/1"
        row["false_pipes"] = len(result.pipes)
        row["radius_err_mm"] = None
        row["axis_err_deg"] = None
        return row
    pipe = result.pipes[nearest]
    row["pipe_match"] = "1/1"
    row["false_pipes"] = len(result.pipes) - 1
    row["radius_err_mm"] = 1000 * (pipe.radius - scene.pipe_radius_m)
    direction = np.asarray(pipe.direction, dtype=float)
    row["axis_err_deg"] = math.degrees(
        math.acos(float(np.clip(abs(direction @ scene.pipe_direction), -1, 1)))
    )
    return row


def _number(value: object, signed: bool = False) -> str:
    """Format a metric, keeping undefined metrics explicit."""
    if value is None:
        return "—"
    return f"{value:+.1f}" if signed else f"{value:.1f}"


def render_report(rows: list[dict[str, object]]) -> str:
    """Render all per-seed outcomes and the construction/interpretation notes."""
    lines = [
        "# Synthetic robustness probes",
        "",
        "This is an exploratory stress test of TrenchTwin 0.1.0, not field validation. Reproduce it",
        "from the repository root with `.venv/bin/python benchmarks/run_robustness.py`. The scene",
        "builder and scoring code are in `benchmarks/robustness_scenes.py` and",
        "`benchmarks/run_robustness.py`; seeds are 17, 23 and 41. The input to `process` is only a",
        "`PointCloud`: construction labels and references are never supplied to the detector.",
        "",
        "All cases start from a 6 m by 1.2 m by 1.4 m synthetic trench at 31° yaw, sampled at",
        "900 points/m². The baseline has one DN110 pipe, 4 mm surface noise and 0.2% uniform outliers.",
        "The other cases change the *observed points* as follows:",
        "",
        "- **Curved:** a 0.8 m sinusoidal lateral bend, applied to ground, walls and floor using",
        "  the curve normal; no pipe. Length reference is the numerical centre-line arc length.",
        "- **Partial occlusion:** remove all observations where the trench-frame longitudinal",
        "  coordinate is within 1 m of the centre and the lateral coordinate is positive.",
        "- **Clutter and noise:** 30 mm surface noise, 5% uniform outliers and 2,500 points on",
        "  an irregular raised rubble patch in the trench.",
        "- **Angled pipe:** a separately sampled upper-half cylinder 8° off the trench direction,",
        "  with the corresponding floor visibility gap. Its ends remain inside the trench.",
        "",
        "Pipe match means a detected axis is within 12 cm transverse to the known axis. Radius",
        "and direction errors are reported only for a match. Errors below are signed: estimated",
        "minus reference. A successful pipeline return or a passing QA verdict does not imply",
        "accurate geometry; QA has no rule for a curved centre line.",
        "",
        "| Case | Seed | Input points | Pipeline | Depth Δ (cm) | Width Δ (cm) | Length Δ (cm) | Pipe match | False pipes | Radius Δ (mm) | Axis Δ (°) | Curved centre-line max Δ (cm) | QA |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        error = row["error"]
        lines.append(
            "| {case} | {seed} | {points:,} | {status} | {depth} | {width} | {length} | "
            "{pipe} | {false} | {radius} | {axis} | {centre} | {qa} |".format(
                case=row["case"],
                seed=row["seed"],
                points=row["points"],
                status="failed" if error else "returned",
                depth=_number(row.get("depth_err_cm"), signed=True),
                width=_number(row.get("width_err_cm"), signed=True),
                length=_number(row.get("length_err_cm"), signed=True),
                pipe=row.get("pipe_match", "—"),
                false=row.get("false_pipes", "—"),
                radius=_number(row.get("radius_err_mm"), signed=True),
                axis=_number(row.get("axis_err_deg")),
                centre=_number(row.get("centreline_max_err_cm")),
                qa=("—" if error else ("pass" if row["qa_passed"] else "fail")),
            )
        )
    failures = [row for row in rows if row["error"]]
    lines.extend(["", "## Interpretation", ""])
    if failures:
        lines.append("Pipeline exceptions observed:")
        lines.append("")
        for row in failures:
            lines.append(f"- {row['case']}, seed {row['seed']}: `{row['error']}`")
        lines.append("")
    curved = [row for row in rows if row["case"] == "curved" and row["error"] is None]
    angled = [row for row in rows if row["case"] == "angled_pipe" and row["error"] is None]
    clutter = [row for row in rows if row["case"] == "clutter_noise" and row["error"] is None]
    occluded = [row for row in rows if row["case"] == "partial_occlusion" and row["error"] is None]
    curved_false = sum(int(row["false_pipes"]) for row in curved)
    clutter_matched = sum(row["pipe_match"] == "1/1" for row in clutter)
    clutter_false = sum(int(row["false_pipes"]) for row in clutter)
    angled_matched = sum(row["pipe_match"] == "1/1" for row in angled)
    angled_qa_passed = sum(bool(row["qa_passed"]) for row in angled)
    occluded_matched = sum(row["pipe_match"] == "1/1" for row in occluded)
    lines.extend(
        [
            f"In this run the curved case produced {curved_false} false pipe detections across",
            "three seeds; a straight centre line and rectangular footprint substantially",
            "misrepresent the bend. The clutter/noise case matched",
            f"{clutter_matched}/{len(clutter)} real pipes and produced {clutter_false} false",
            f"detections. The angled case matched {angled_matched}/{len(angled)} pipes; QA",
            f"nevertheless passed in {angled_qa_passed}/{len(angled)} cases, so a green QA badge",
            "cannot certify pipe-detection completeness. The partial occlusion case retained",
            f"its pipe in {occluded_matched} of {len(occluded)} cases under this one deliberately",
            "moderate mask.",
            "",
        ]
    )
    lines.extend(
        [
            "The curved and angled cases are outside the current straight-trench/near-parallel-pipe",
            "contract. The table exposes both silent inaccuracies and explicit failures; it must not",
            "be read as a population accuracy estimate. Three fixed seeds and one geometry per case",
            "cannot represent scanner-specific depth noise, missing returns, registration drift,",
            "colour, reflective pipes, water, soil or real site clutter. The original benchmark in",
            "[BENCHMARK.md](BENCHMARK.md) covers the generator's supported straight geometry only.",
            "",
            "A real LiDAR trench scan with independent tape/total-station reference remains necessary",
            "before any claim about field measurement error. Use this report to target such a scan,",
            "especially the curvature, occlusion and angled-pipe cases.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Run the fixed cases and write a reproducible Markdown report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    rows = [evaluate(case, seed) for case in CASE_NAMES for seed in SEEDS]
    args.out.write_text(render_report(rows), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
