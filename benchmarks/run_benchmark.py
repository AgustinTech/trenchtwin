"""Accuracy benchmark of the TrenchTwin pipeline on synthetic trench scans.

Generates scenes over a full-factorial grid of noise level x trench yaw x ground tilt x number of
pipes (several seeds per cell), runs :func:`trenchtwin.pipeline.process` on each, compares the
result with the exact ground truth of the generator and writes

* ``docs/BENCHMARK.md``        markdown report (tables are generated, never edited by hand),
* ``benchmarks/results.json``  every number behind the report, including one record per scene.

Usage (from the repository root)::

    .venv/bin/python benchmarks/run_benchmark.py            # full grid, writes both files
    .venv/bin/python benchmarks/run_benchmark.py --seeds 2  # fewer seeds, faster
    .venv/bin/python benchmarks/run_benchmark.py --quick    # tiny smoke run, writes nothing
                                                            # unless --md / --json are given

``make benchmark`` and ``trenchtwin benchmark`` run the same script.

Everything here is synthetic: read the "Limitations" section of the report before quoting a number.
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

import trenchtwin
from trenchtwin.pipeline import process
from trenchtwin.synthetic import generate_trench

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD = REPO_ROOT / "docs" / "BENCHMARK.md"
DEFAULT_JSON = REPO_ROOT / "benchmarks" / "results.json"

#: A detected pipe matches a true pipe when their axes are closer than this in the cross-section.
PIPE_MATCH_GATE_M = 0.10
#: The trench is "accurate" when depth, width and length are each within this fraction of truth.
TRENCH_REL_TOL = 0.10
#: Scene seeds are ``SEED_STRIDE * condition_index + seed_index`` (never reused across cells).
SEED_STRIDE = 1000
#: Per-scene random shift (+-) of every pipe's lateral offset, so seeds see different layouts.
PIPE_JITTER_M = 0.03

# Pipe layouts (radius, lateral offset) for 0..4 pipes in a 1.2 m wide trench; every pipe lies on
# the floor. Radii are DN110 / DN125 / DN160 pipes.
_LAYOUTS: dict[int, list[tuple[float, float]]] = {
    0: [],
    1: [(0.055, 0.0)],
    2: [(0.055, -0.28), (0.080, 0.25)],
    3: [(0.055, -0.40), (0.0625, -0.05), (0.080, 0.30)],
    4: [(0.055, -0.45), (0.0625, -0.15), (0.080, 0.17), (0.055, 0.45)],
}

#: factor name -> (key in a scene record, label used in the report)
FACTORS: dict[str, tuple[str, str]] = {
    "noise": ("noise_std", "Noise sigma [m]"),
    "yaw": ("yaw_deg", "Yaw [deg]"),
    "tilt": ("tilt_deg", "Ground tilt [deg]"),
    "pipes": ("n_pipes_truth", "Pipes in scene"),
}

# metric key in a summary -> (record key, unit scale from metres, decimals, label)
_METRICS: dict[str, tuple[str, float, int, str]] = {
    "depth": ("depth_err_m", 1000.0, 1, "mm"),
    "width": ("width_err_m", 1000.0, 1, "mm"),
    "length": ("length_err_m", 1000.0, 1, "mm"),
    "volume": ("volume_err_m3", 1.0, 3, "m3"),
    "volume_net": ("volume_net_err_m3", 1.0, 3, "m3"),
    "radius": ("pipe_radius_err_m", 1000.0, 1, "mm"),
    "lateral": ("pipe_lateral_err_m", 1000.0, 1, "mm"),
    "height": ("pipe_height_err_m", 1000.0, 1, "mm"),
    "runtime": ("runtime_s", 1.0, 2, "s"),
}


@dataclass(frozen=True)
class Config:
    """Benchmark grid and scene geometry. The full factorial grid of the four sweeps is run."""

    noise: tuple[float, ...] = (0.002, 0.005, 0.01)
    yaw: tuple[float, ...] = (0.0, 37.0, 90.0, 163.0)
    tilt: tuple[float, ...] = (0.0, 3.0, 8.0)
    pipes: tuple[int, ...] = (0, 1, 2, 3, 4)
    seeds: int = 3
    length: float = 10.0
    width: float = 1.2
    depth: float = 1.5
    density: float = 1500.0
    ground_extent: float = 3.0
    outlier_fraction: float = 0.002

    @property
    def n_conditions(self) -> int:
        """Number of grid cells."""
        return len(self.noise) * len(self.yaw) * len(self.tilt) * len(self.pipes)

    @property
    def n_scenes(self) -> int:
        """Total number of scenes (cells x seeds)."""
        return self.n_conditions * self.seeds


QUICK_CONFIG = Config(noise=(0.005,), yaw=(37.0,), tilt=(3.0,), pipes=(0, 2), seeds=1)


# --------------------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------------------
def build_pipes(n_pipes: int, depth: float, seed: int) -> list[dict[str, float]]:
    """Pipe list for :func:`generate_trench`: ``n_pipes`` (0..4) pipes resting on the floor.

    The lateral offsets are shifted by a seeded uniform amount of at most ``PIPE_JITTER_M``.
    """
    if n_pipes not in _LAYOUTS:
        raise ValueError(f"n_pipes must be one of {sorted(_LAYOUTS)}, got {n_pipes}")
    layout = _LAYOUTS[n_pipes]
    jitter = np.random.default_rng([seed, 7]).uniform(-PIPE_JITTER_M, PIPE_JITTER_M, len(layout))
    return [
        {"radius": r, "offset": float(off + j), "z": -depth + r}
        for (r, off), j in zip(layout, jitter, strict=True)
    ]


def match_pipes(
    truth_pipes: Sequence[dict], detected: Sequence[Any], gate: float = PIPE_MATCH_GATE_M
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimally pair detected pipes with true pipes in the cross-section of the trench.

    The cost of a pair is the distance between the two axes projected on the plane perpendicular
    to the true axis (lateral offset and height; the position along the axis is irrelevant).
    Pairs farther apart than ``gate`` are rejected.

    Returns ``(pairs, missed, false)``: ``pairs`` holds ``(truth_index, detected_index)``,
    ``missed`` the true pipes without a partner and ``false`` the detected pipes without one.
    """
    n_t, n_d = len(truth_pipes), len(detected)
    if n_t == 0 or n_d == 0:
        return [], list(range(n_t)), list(range(n_d))
    cost = np.zeros((n_t, n_d))
    for i, tp in enumerate(truth_pipes):
        dv, dz = _cross_section_offset(tp, [d.axis_point for d in detected])
        cost[i] = np.hypot(dv, dz)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if cost[i, j] <= gate]
    matched_t = {i for i, _ in pairs}
    matched_d = {j for _, j in pairs}
    missed = [i for i in range(n_t) if i not in matched_t]
    false = [j for j in range(n_d) if j not in matched_d]
    return sorted(pairs), missed, false


def _cross_section_offset(
    truth_pipe: dict, points: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Lateral and vertical offsets ``point - true axis`` for each point (metres)."""
    direction = np.asarray(truth_pipe["direction"], dtype=float)
    lateral = np.cross([0.0, 0.0, 1.0], direction)
    lateral /= np.linalg.norm(lateral)
    delta = np.asarray(points, dtype=float) - np.asarray(truth_pipe["axis_point"], dtype=float)
    return delta @ lateral, delta[:, 2]


def evaluate_scene(cloud: Any, truth: dict, seed: int) -> dict[str, Any]:
    """Run :func:`process` on one scene and compare with ``truth``.

    Errors are signed (``measured - true``, metres, cubic metres); ``None`` when the pipeline
    raised. Pipe errors are lists over the matched pipes. See the report for the success rule.
    """
    started = time.perf_counter()
    try:
        result = process(cloud, seed=seed)
    except Exception as exc:  # noqa: BLE001 - any failure of the pipeline is a failed detection
        return _failed_record(truth, time.perf_counter() - started, exc)
    runtime = time.perf_counter() - started

    tr, ms = result.trench, result.measurements
    pipe_vol = sum(math.pi * p["radius"] ** 2 * truth["length"] for p in truth["pipes"])
    gross_volume = truth["volume_m3"] + pipe_vol  # width * length * depth, pipes not subtracted
    depth_err = tr.depth - truth["depth"]
    width_err = tr.width - truth["width"]
    length_err = tr.length - truth["length"]

    pairs, missed, false = match_pipes(truth["pipes"], result.pipes)
    radius_err, lateral_err, height_err, length_pipe_err = [], [], [], []
    for ti, di in pairs:
        tp, dp = truth["pipes"][ti], result.pipes[di]
        dv, dz = _cross_section_offset(tp, [dp.axis_point])
        radius_err.append(dp.radius - tp["radius"])
        lateral_err.append(float(dv[0]))
        height_err.append(float(dz[0]))
        length_pipe_err.append(
            float(np.linalg.norm(np.asarray(dp.end) - np.asarray(dp.start)))
            - float(np.linalg.norm(np.asarray(tp["end"]) - np.asarray(tp["start"])))
        )

    trench_ok = (
        abs(depth_err) <= TRENCH_REL_TOL * truth["depth"]
        and abs(width_err) <= TRENCH_REL_TOL * truth["width"]
        and abs(length_err) <= TRENCH_REL_TOL * truth["length"]
    )
    modes = []
    if not trench_ok:
        modes.append("trench_inaccurate")
    if missed:
        modes.append("pipe_missed")
    if false:
        modes.append("pipe_false")
    return {
        "error": None,
        "success": not modes,
        "trench_ok": bool(trench_ok),
        "failure_modes": modes,
        "runtime_s": runtime,
        "n_points_input": len(cloud),
        "n_points_used": len(result.cloud),
        "depth_err_m": depth_err,
        "mean_depth_err_m": ms.mean_depth_m - truth["depth"],
        "width_err_m": width_err,
        "length_err_m": length_err,
        "volume_err_m3": ms.volume_m3 - gross_volume,
        "volume_net_err_m3": ms.volume_m3 - truth["volume_m3"],
        "n_pipes_truth": len(truth["pipes"]),
        "n_pipes_detected": len(result.pipes),
        "n_pipes_matched": len(pairs),
        "n_pipes_missed": len(missed),
        "n_pipes_false": len(false),
        "pipe_radius_err_m": radius_err,
        "pipe_lateral_err_m": lateral_err,
        "pipe_height_err_m": height_err,
        "pipe_length_err_m": length_pipe_err,
    }


def _failed_record(truth: dict, runtime: float, exc: Exception) -> dict[str, Any]:
    """Scene record for a run in which ``process`` raised."""
    n_truth = len(truth["pipes"])
    return {
        "error": f"{type(exc).__name__}: {exc}",
        "success": False,
        "trench_ok": False,
        "failure_modes": ["exception"],
        "runtime_s": runtime,
        "n_points_input": None,
        "n_points_used": None,
        "depth_err_m": None,
        "mean_depth_err_m": None,
        "width_err_m": None,
        "length_err_m": None,
        "volume_err_m3": None,
        "volume_net_err_m3": None,
        "n_pipes_truth": n_truth,
        "n_pipes_detected": 0,
        "n_pipes_matched": 0,
        "n_pipes_missed": n_truth,
        "n_pipes_false": 0,
        "pipe_radius_err_m": [],
        "pipe_lateral_err_m": [],
        "pipe_height_err_m": [],
        "pipe_length_err_m": [],
    }


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------
def _stats(values: Sequence[float]) -> dict[str, float | int] | None:
    """Mean / p95 / max of the absolute values plus the signed mean (bias); None if empty."""
    if len(values) == 0:
        return None
    arr = np.asarray(values, dtype=float)
    mag = np.abs(arr)
    return {
        "n": int(arr.size),
        "mean": float(mag.mean()),
        "p95": float(np.percentile(mag, 95)),
        "max": float(mag.max()),
        "bias": float(arr.mean()),
    }


def _collect(records: Sequence[dict], key: str) -> list[float]:
    """All non-None values of ``key``; list-valued fields are flattened."""
    out: list[float] = []
    for rec in records:
        val = rec.get(key)
        if val is None:
            continue
        if isinstance(val, list):
            out.extend(val)
        else:
            out.append(val)
    return out


def summarise(records: Sequence[dict]) -> dict[str, Any]:
    """Aggregate scene records into rates and error statistics (see the report for definitions)."""
    n = len(records)
    n_truth = sum(r["n_pipes_truth"] for r in records)
    n_matched = sum(r["n_pipes_matched"] for r in records)
    modes: dict[str, int] = {}
    for rec in records:
        for mode in rec["failure_modes"]:
            modes[mode] = modes.get(mode, 0) + 1
    out: dict[str, Any] = {
        "n": n,
        "success_rate": sum(r["success"] for r in records) / n if n else None,
        "trench_ok_rate": sum(r["trench_ok"] for r in records) / n if n else None,
        "pipe_recall": n_matched / n_truth if n_truth else None,
        "pipes_truth": n_truth,
        "pipes_matched": n_matched,
        "false_pipes": sum(r["n_pipes_false"] for r in records),
        "failure_modes": modes,
    }
    for name, (key, *_rest) in _METRICS.items():
        out[name] = _stats(_collect(records, key))
    return out


def group_by(records: Sequence[dict], key: str) -> dict[Any, list[dict]]:
    """Group scene records by the value of ``key`` (sorted by value)."""
    groups: dict[Any, list[dict]] = {}
    for rec in records:
        groups.setdefault(rec[key], []).append(rec)
    return dict(sorted(groups.items()))


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy scalars, tuples and non-finite floats for ``json.dump``."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return round(val, 6) if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------
def _warm_up() -> None:
    """Run one small scene so lazy imports and caches do not inflate the first timed scene."""
    cloud, _ = generate_trench(length=4.0, density=400.0, pipes=[], seed=12345)
    with contextlib.suppress(Exception):  # warm-up only, its outcome does not matter
        process(cloud)


def environment() -> dict[str, Any]:
    """Software / hardware description stored with the results."""
    return {
        "trenchtwin": trenchtwin.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_benchmark(
    config: Config | None = None, progress: Callable[[int, int], None] | None = None
) -> dict[str, Any]:
    """Run the whole grid and return the results dict (what ``results.json`` contains).

    ``progress(done_conditions, total_conditions)`` is called after every grid cell.
    """
    cfg = config or Config()
    _warm_up()
    started = time.perf_counter()
    grid = list(itertools.product(cfg.noise, cfg.yaw, cfg.tilt, cfg.pipes))
    scenes: list[dict[str, Any]] = []
    for ci, (noise, yaw, tilt, n_pipes) in enumerate(grid):
        for si in range(cfg.seeds):
            seed = SEED_STRIDE * ci + si
            cloud, truth = generate_trench(
                length=cfg.length,
                width=cfg.width,
                depth=cfg.depth,
                pipes=build_pipes(n_pipes, cfg.depth, seed),
                ground_extent=cfg.ground_extent,
                density=cfg.density,
                noise_std=noise,
                outlier_fraction=cfg.outlier_fraction,
                tilt_deg=tilt,
                yaw_deg=yaw,
                seed=seed,
            )
            rec = evaluate_scene(cloud, truth, seed)
            rec.update(
                condition=ci, seed=seed, noise_std=noise, yaw_deg=yaw, tilt_deg=tilt,
                n_pipes_truth=n_pipes,
            )
            scenes.append(rec)
        if progress is not None:
            progress(ci + 1, len(grid))

    conditions = []
    for ci, (noise, yaw, tilt, n_pipes) in enumerate(grid):
        cell = [s for s in scenes if s["condition"] == ci]
        conditions.append(
            {"noise_std": noise, "yaw_deg": yaw, "tilt_deg": tilt, "n_pipes": n_pipes}
            | summarise(cell)
        )
    overall = summarise(scenes)
    results: dict[str, Any] = {
        "meta": environment() | {"total_wall_s": time.perf_counter() - started},
        "config": asdict(cfg)
        | {
            "pipe_match_gate_m": PIPE_MATCH_GATE_M,
            "trench_rel_tol": TRENCH_REL_TOL,
            "pipe_jitter_m": PIPE_JITTER_M,
            "n_conditions": cfg.n_conditions,
            "n_scenes": cfg.n_scenes,
        },
        "overall": overall,
        "failure_modes": overall["failure_modes"],
        "by_factor": {
            name: {str(k): summarise(v) for k, v in group_by(scenes, key).items()}
            for name, (key, _label) in FACTORS.items()
        },
        "conditions": conditions,
        "scenes": scenes,
    }
    return _jsonable(results)


# --------------------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------------------
def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100.0 * x:.1f}%"


def _mp(stats: dict | None, metric: str) -> str:
    """``mean / p95`` cell of one metric, converted to its report unit."""
    if not stats:
        return "-"
    _key, scale, digits, _unit = _METRICS[metric]
    return f"{stats['mean'] * scale:.{digits}f} / {stats['p95'] * scale:.{digits}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return out + [""]


def _signed(value: float, digits: int) -> str:
    """``+1.2`` / ``-0.3`` / ``0.0`` (no negative zero)."""
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0.0 else text


def _num(value: float) -> str:
    """Compact label for a factor value (0.002, 37, 3 ...)."""
    return f"{value:g}"


def _summary_rows(groups: dict[str, dict]) -> tuple[list[list[str]], list[list[str]]]:
    geo, pipe = [], []
    for label, s in groups.items():
        geo.append([
            label, str(s["n"]), _pct(s["success_rate"]), _pct(s["trench_ok_rate"]),
            _pct(s["pipe_recall"]), f"{s['false_pipes'] / s['n']:.2f}" if s["n"] else "-",
            _mp(s["depth"], "depth"), _mp(s["width"], "width"), _mp(s["length"], "length"),
            _mp(s["volume"], "volume"),
        ])
        pipe.append([
            label, f"{s['pipes_matched']} / {s['pipes_truth']}", _mp(s["radius"], "radius"),
            _mp(s["lateral"], "lateral"), _mp(s["height"], "height"), _mp(s["runtime"], "runtime"),
        ])
    return geo, pipe


_GEO_HEAD = [
    "Success", "Trench OK", "Pipe recall", "False pipes / scene",
    "Depth [mm]", "Width [mm]", "Length [mm]", "Volume [m3]",
]
_PIPE_HEAD = ["Pipes matched", "Radius [mm]", "Lateral [mm]", "Height [mm]", "Runtime [s]"]


def _factor_section(title: str, label: str, groups: dict[str, dict]) -> list[str]:
    geo, pipe = _summary_rows(groups)
    out = [f"### {title}", ""]
    out += _table([label, "Scenes", *_GEO_HEAD], geo)
    out += _table([label, *_PIPE_HEAD], pipe)
    return out


_MODE_NAMES = {
    "exception": "pipeline raised (e.g. no trench found)",
    "trench_inaccurate": "trench depth/width/length off by more than the tolerance",
    "pipe_missed": "at least one true pipe not detected",
    "pipe_false": "at least one detected pipe without a true pipe",
}


def _findings(res: dict) -> list[str]:
    """Plain-language bullets derived from the numbers (so they cannot drift from the tables)."""
    o, cfg = res["overall"], res["config"]
    n_failed = o["n"] - round(o["success_rate"] * o["n"])
    out = [
        (
            f"{o['n']} scenes ({cfg['n_conditions']} conditions x {cfg['seeds']} seeds): "
            f"{_pct(o['success_rate'])} fully successful (trench within "
            f"{cfg['trench_rel_tol'] * 100:g}% of truth, every pipe found within "
            f"{cfg['pipe_match_gate_m'] * 100:g} cm, no extra pipes)."
        )
    ]
    modes = res["failure_modes"]
    if not modes:
        out.append(
            "No failed scene in this grid. That says the pipeline is consistent on this "
            "synthetic generator, not that it will work on real scans (see Limitations)."
        )
    else:
        listing = ", ".join(f"{_MODE_NAMES.get(m, m)}: {c} scenes" for m, c in sorted(modes.items()))
        out.append(f"{n_failed} scenes failed ({listing}; one scene can have several).")
        for name, (_key, label) in FACTORS.items():
            rates = {k: v["success_rate"] for k, v in res["by_factor"][name].items()}
            if len(set(rates.values())) > 1:
                low = min(rates, key=lambda k: rates[k])
                high = max(rates, key=lambda k: rates[k])
                out.append(
                    f"Success by {label.lower()}: lowest at {_num(float(low))} "
                    f"({_pct(rates[low])}), highest at {_num(float(high))} ({_pct(rates[high])})."
                )
        failing = [c for c in res["conditions"] if c["success_rate"] < 1.0]
        always = [c for c in failing if c["success_rate"] == 0.0]
        out.append(
            f"{len(failing)} of {len(res['conditions'])} grid cells have at least one failure; "
            f"{len(always)} of them failed in every seed."
        )
    for metric, noun in (("depth", "depth"), ("width", "width"), ("lateral", "pipe lateral")):
        st = o[metric]
        if st:
            _k, scale, digits, unit = _METRICS[metric]
            out.append(
                f"Worst single {noun} error: {st['max'] * scale:.{digits}f} {unit} "
                f"(mean {st['mean'] * scale:.{digits}f} {unit})."
            )
    return out


_LIMITATIONS = """\
- **Synthetic data only.** The scenes come from `trenchtwin.synthetic`, the generator the
  detectors were developed and unit-tested against, so this benchmark is partly circular and
  optimistic: it checks that the pipeline recovers what the generator puts in, not that it copes
  with real scans.
- **Simple noise model.** Noise is independent Gaussian displacement along the surface normal,
  plus uniformly random outliers. Real phone scans (LiDAR / photogrammetry / SLAM) have spatially
  correlated error, range- and angle-dependent noise, drift, warped or scaled geometry and
  clustered artefacts. None of this is modelled.
- **No occlusion model beyond top-down visibility.** Walls, floor and the upper half of pipes are
  sampled with uniform density. There is no shadowing, no holes, no uneven coverage, no motion
  blur and no registration error between passes.
- **Perfect scale and frame.** The cloud is metric and exact in scale, so the scale errors of
  monocular phone reconstructions are not tested. Georeferencing is not tested either.
- **One trench geometry.** Every scene is 10 m x 1.2 m x 1.5 m with vertical walls, a flat
  floor, a straight axis and straight cylinders parallel to it, resting on the floor. No bends,
  branches, house-connection stubs, sloped or collapsed walls, shoring, bedding, cables, ducts,
  fittings, spoil heaps, vegetation, water, vehicles or people. The pipe layouts are fixed
  patterns (lateral positions jittered by +-3 cm); other layouts may behave differently.
- **Exact ground truth.** Truth comes from the generator, without the survey uncertainty a real
  reference (total station, tape) would carry.
- **Small samples.** Each grid cell has only a few seeds, so its p95 is essentially its maximum
  and differences between cells can be chance. The pooled tables (overall and per factor) are
  more reliable. No confidence intervals are computed.
- **The success rule is a benchmark choice.** The 10 % trench tolerance and the 10 cm
  pipe-matching gate are arbitrary; other gates change the success rates. Error statistics of
  pipes only include matched pipes, so they look better than the recall alone suggests.
- **Runtime** is the wall-clock time of `process()` on one machine in one run (no repetition,
  input already in memory, no file I/O, scenes of roughly 0.2 M points after generation). Real
  scans with millions of points and other hardware will differ.
- **Scope.** Only trench geometry, pipe detection and volume are scored. QA rules, exports
  (DXF, GeoJSON, PDF) and the API are not benchmarked.
"""


def _setup_section(res: dict) -> list[str]:
    cfg, meta = res["config"], res["meta"]
    return [
        "## Setup",
        "",
        (
            f"- Scenes: {cfg['n_scenes']} = {cfg['n_conditions']} grid cells x {cfg['seeds']} "
            "seeds (full factorial). Each scene comes from `trenchtwin.synthetic.generate_trench` "
            "with its own seed (random placement, noise, outliers) and is processed by "
            "`trenchtwin.pipeline.process` with default settings."
        ),
        (
            f"- Noise sigma [m]: {', '.join(_num(v) for v in cfg['noise'])}. "
            f"Yaw of the trench axis [deg]: {', '.join(_num(v) for v in cfg['yaw'])}. "
            f"Ground tilt [deg]: {', '.join(_num(v) for v in cfg['tilt'])}. "
            f"Pipes: {', '.join(str(v) for v in cfg['pipes'])}."
        ),
        (
            f"- Scene: {cfg['length']:g} m long, {cfg['width']:g} m wide, {cfg['depth']:g} m "
            f"deep trench, vertical walls, flat floor, {cfg['ground_extent']:g} m of ground "
            f"around it, {cfg['density']:g} points/m2, {cfg['outlier_fraction'] * 100:g}% random "
            "outliers. Pipes (DN110 / DN125 / DN160, radius 0.055 / 0.0625 / 0.080 m) rest on "
            "the floor along the axis; their lateral offsets are jittered by up to "
            f"+-{cfg['pipe_jitter_m'] * 100:g} cm per scene."
        ),
        (
            f"- Machine: {meta['platform']} ({meta['machine']}, {meta['cpu_count']} CPUs), "
            f"Python {meta['python']}, NumPy {meta['numpy']}, trenchtwin {meta['trenchtwin']}. "
            f"Generated {meta['generated_utc']} UTC; whole run {meta['total_wall_s']:.1f} s."
        ),
        "",
        (
            "Reproduce: `make benchmark` (or `trenchtwin benchmark`, or "
            "`.venv/bin/python benchmarks/run_benchmark.py`). Seeds are fixed, so everything "
            "except the runtime columns is reproducible. Raw numbers, including one record per "
            "scene: `benchmarks/results.json`."
        ),
        "",
    ]


def _method_section(res: dict) -> list[str]:
    cfg = res["config"]
    return [
        "## Method",
        "",
        (
            "- **Error** = absolute difference `|measured - truth|`. Tables show `mean / p95` "
            "over the scenes where `process()` returned (a scene in which it raised has no "
            "measurements and only counts against the success rate). Pipe errors cover matched "
            "pipes only."
        ),
        (
            "- **Depth** is `trench.depth` (ground height at the trench centre minus floor "
            "height) against the generator's centre depth. **Width** and **length** are "
            "`trench.width` and `trench.length`. **Volume** is `measurements.volume_m3` against "
            "the gross excavated volume `width x length x depth`; this is what `measure.py` "
            "integrates (pipes are not subtracted). The bias table below also gives the volume "
            "against the net volume (gross minus pipe volume)."
        ),
        (
            "- **Pipe matching**: detected and true pipes are paired optimally (Hungarian "
            "algorithm) on the distance between their axes in the cross-section; pairs farther "
            f"apart than {cfg['pipe_match_gate_m'] * 100:g} cm are rejected. **Radius** error is "
            "fitted minus true radius, **lateral** the offset across the trench axis, "
            "**height** the vertical offset of the axis."
        ),
        (
            "- **Scene success** = no exception from `process()`, depth, width and length each "
            f"within {cfg['trench_rel_tol'] * 100:g}% of truth (*Trench OK*), every true pipe "
            "matched and no extra pipe detected. *Pipe recall* = matched / true pipes; *False "
            "pipes* are detected pipes without a true partner."
        ),
        (
            "- **Runtime** is the wall-clock time of `process()` (cleaning, trench, pipes, "
            "measurement, QA), single process, after one untimed warm-up scene."
        ),
        "",
    ]


_BIAS_QUANTITIES = (
    "depth", "width", "length", "volume", "volume_net", "radius", "lateral", "height",
)
_BIAS_LABELS = {"volume_net": "volume (net of pipes)"}


def _bias_table(o: dict) -> list[str]:
    rows = []
    for name in _BIAS_QUANTITIES:
        st = o[name]
        if not st:
            continue
        _key, scale, digits, unit = _METRICS[name]
        rows.append([
            _BIAS_LABELS.get(name, name), _signed(st["bias"] * scale, digits),
            f"{st['max'] * scale:.{digits}f}", unit, str(st["n"]),
        ])
    return _table(["Quantity", "Bias (signed mean)", "Max abs error", "Unit", "Samples"], rows)


def _failure_section(res: dict) -> list[str]:
    failing = [c for c in res["conditions"] if c["success_rate"] < 1.0]
    out = ["### Grid cells with failures", ""]
    if not failing:
        return [*out, "None: every scene of every grid cell succeeded.", ""]
    failing.sort(key=lambda c: (c["success_rate"], c["noise_std"], c["yaw_deg"]))
    shown = failing[:40]
    rows = [
        [
            _num(c["noise_std"]), _num(c["yaw_deg"]), _num(c["tilt_deg"]), str(c["n_pipes"]),
            str(c["n"]), _pct(c["success_rate"]), _pct(c["pipe_recall"]),
            ", ".join(f"{m} x{n}" for m, n in sorted(c["failure_modes"].items())) or "-",
        ]
        for c in shown
    ]
    out += _table(
        ["Noise [m]", "Yaw [deg]", "Tilt [deg]", "Pipes", "Scenes", "Success", "Pipe recall",
         "Failure modes (scenes)"],
        rows,
    )
    if len(failing) > len(shown):
        rest = len(failing) - len(shown)
        out += [f"{rest} more cells with failures appear only in the full table below.", ""]
    return out


def _all_cells_section(res: dict) -> list[str]:
    conditions, seeds = res["conditions"], res["config"]["seeds"]
    rows = [
        [
            _num(c["noise_std"]), _num(c["yaw_deg"]), _num(c["tilt_deg"]), str(c["n_pipes"]),
            str(c["n"]), _pct(c["success_rate"]), _mp(c["depth"], "depth"),
            _mp(c["width"], "width"), _mp(c["length"], "length"), _mp(c["volume"], "volume"),
            _mp(c["radius"], "radius"), _mp(c["lateral"], "lateral"), _mp(c["runtime"], "runtime"),
        ]
        for c in conditions
    ]
    summary = (
        f"<summary>Per-condition table ({len(conditions)} cells, {seeds} seeds each; "
        "error columns are mean / p95)</summary>"
    )
    head = ["### Every grid cell", "", "<details>", summary, ""]
    table = _table(
        ["Noise [m]", "Yaw [deg]", "Tilt [deg]", "Pipes", "Scenes", "Success", "Depth [mm]",
         "Width [mm]", "Length [mm]", "Volume [m3]", "Radius [mm]", "Lateral [mm]",
         "Runtime [s]"],
        rows,
    )
    return [*head, *table, "</details>", ""]


def render_markdown(res: dict) -> str:
    """Render the results dict as the ``docs/BENCHMARK.md`` report."""
    o = res["overall"]
    lines: list[str] = [
        "# TrenchTwin accuracy benchmark",
        "",
        (
            "> Generated by `benchmarks/run_benchmark.py` (`make benchmark`); do not edit by "
            "hand, re-run the script. All numbers come from **synthetic** scenes; read the "
            "[Limitations](#limitations) before quoting them."
        ),
        "",
        "## Summary",
        "",
        *[f"- {f}" for f in _findings(res)],
        "",
        *_setup_section(res),
        *_method_section(res),
        "## Results",
        "",
        "### Overall",
        "",
    ]
    geo, pipe = _summary_rows({"all scenes": o})
    lines += _table(["", "Scenes", *_GEO_HEAD], geo)
    lines += _table(["", *_PIPE_HEAD], pipe)
    lines += ["Signed mean error (bias) and largest absolute error over all scenes:", ""]
    lines += _bias_table(o)

    sections = {
        "noise": "By noise level",
        "yaw": "By trench yaw",
        "tilt": "By ground tilt",
        "pipes": "By number of pipes",
    }
    for name, title in sections.items():
        label = FACTORS[name][1]
        groups = {_num(float(k)): v for k, v in res["by_factor"][name].items()}
        lines += _factor_section(f"{title} (pooled over the other factors)", label, groups)
    lines += _failure_section(res)
    lines += _all_cells_section(res)
    lines += ["## Limitations", "", _LIMITATIONS]
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------
def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_benchmark.py",
        description="Run the TrenchTwin accuracy benchmark on synthetic trench scans.",
    )
    parser.add_argument("--seeds", type=int, help="seeds per grid cell (default 3)")
    parser.add_argument("--noise", type=float, nargs="+", help="noise sigmas in metres")
    parser.add_argument("--yaw", type=float, nargs="+", help="trench yaw angles in degrees")
    parser.add_argument("--tilt", type=float, nargs="+", help="ground tilts in degrees")
    parser.add_argument("--pipes", type=int, nargs="+", help="pipe counts (0..4)")
    parser.add_argument("--md", type=Path, help=f"markdown output (default {DEFAULT_MD})")
    parser.add_argument("--json", type=Path, help=f"JSON output (default {DEFAULT_JSON})")
    parser.add_argument(
        "--quick", action="store_true",
        help="tiny smoke grid; writes files only when --md / --json are given",
    )
    parser.add_argument("--quiet", action="store_true", help="no progress output")
    return parser.parse_args(argv)


def _config_from_args(args: argparse.Namespace) -> Config:
    base = QUICK_CONFIG if args.quick else Config()
    changes = {
        name: (tuple(value) if isinstance(value, list) else value)
        for name, value in (
            ("seeds", args.seeds), ("noise", args.noise), ("yaw", args.yaw),
            ("tilt", args.tilt), ("pipes", args.pipes),
        )
        if value is not None
    }
    cfg = Config(**(asdict(base) | changes))
    if cfg.seeds < 1 or min(len(cfg.noise), len(cfg.yaw), len(cfg.tilt), len(cfg.pipes)) < 1:
        raise SystemExit("run_benchmark.py: every sweep needs at least one value and seeds >= 1")
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: run the benchmark and write the report and JSON; returns the exit code."""
    args = _parse_args(argv)
    cfg = _config_from_args(args)
    if args.quick:
        md_path, json_path = args.md, args.json
    else:
        md_path, json_path = args.md or DEFAULT_MD, args.json or DEFAULT_JSON

    def progress(done: int, total: int) -> None:
        step = max(1, total // 10)
        if not args.quiet and (done % step == 0 or done == total):
            print(f"  {done}/{total} grid cells", file=sys.stderr, flush=True)

    if not args.quiet:
        print(f"Benchmark: {cfg.n_scenes} scenes ({cfg.n_conditions} cells x {cfg.seeds} seeds)",
              file=sys.stderr, flush=True)
    results = run_benchmark(cfg, progress)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(results, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(results), encoding="utf-8")

    o = results["overall"]
    print(
        f"{o['n']} scenes in {results['meta']['total_wall_s']:.1f} s: "
        f"success {_pct(o['success_rate'])}, pipe recall {_pct(o['pipe_recall'])}, "
        f"mean runtime {_mp(o['runtime'], 'runtime').split(' / ')[0]} s"
    )
    for path in (md_path, json_path):
        if path is not None:
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
