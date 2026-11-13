"""Score the CPU baseline and the combined labels on every capture of each OpenTrench3D area.

Each ``--area NAME SCAN...`` is one area. Every area in turn is left out: a baseline trained on
the captures of the other areas scores all of its captures. ``--test-area`` areas are never
trained on; a baseline trained on every ``--area`` capture scores them. IoU is pooled over an
area's captures and reported as TrenchTwin alone / classifier alone / combined, with the mean
over areas. Per-capture features, TrenchTwin's pipes and its pipe-search region are cached in
``--cache``, so further configurations are cheap.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trenchtwin.bench import _OPENTRENCH_UTILITY_CLASSES, _opentrench_classes
from trenchtwin.core import AnalysisError
from trenchtwin.io import read_cloud

_spec = importlib.util.spec_from_file_location(
    "opentrench_baseline", Path(__file__).with_name("opentrench_baseline.py")
)
assert _spec is not None
assert _spec.loader is not None
baseline = importlib.util.module_from_spec(_spec)
sys.modules["opentrench_baseline"] = baseline
_spec.loader.exec_module(baseline)

Scores = NDArray[np.int64]  # rows TrenchTwin, classifier, combined; columns TP, FP, reference


def _cached(cache: Path, area: str, scan: Path) -> tuple[str, Any]:
    """The capture's cached arrays, computed on first use."""
    key = f"{area}__{scan.stem}"
    if not (cache / f"{key}.npz").exists():
        cloud = read_cloud(scan)
        index, inverse, features = baseline._voxel_features(cloud)
        classes = _opentrench_classes(scan, len(cloud)).astype(np.uint8)
        try:
            pipes, region = baseline._pipes_and_search_region(cloud)
        except AnalysisError as exc:
            print(f"{scan.name}: no TrenchTwin labels ({exc})", flush=True)
            pipes = region = np.zeros(len(cloud), dtype=bool)
        np.save(cache / f"{key}_X.npy", features)
        part = cache / f"{key}.part.npz"
        np.savez(
            part,
            inv=inverse.astype(np.int32),
            cls=classes,
            cls_vox=classes[index],
            pipes=pipes,
            region=region,
        )
        part.replace(cache / f"{key}.npz")
    return key, np.load(cache / f"{key}.npz")


def _model(cache: Path, train: list[tuple[str, Any]], args: argparse.Namespace) -> Any:
    from sklearn.ensemble import ExtraTreesClassifier

    rng = np.random.default_rng(args.seed)
    features, labels = [], []
    for key, data in sorted(train, key=lambda item: item[0]):
        voxels = np.load(cache / f"{key}_X.npy", mmap_mode="r")
        classes = data["cls_vox"]
        for is_utility, selected in (
            (True, np.isin(classes, _OPENTRENCH_UTILITY_CLASSES)),
            (False, classes == 2),
        ):
            candidates = np.flatnonzero(selected)
            count = min(len(candidates), args.samples_per_class)
            sample = np.sort(rng.choice(candidates, count, replace=False))
            features.append(np.asarray(voxels[sample]))
            labels.append(np.full(len(sample), is_utility))
    model = ExtraTreesClassifier(
        n_estimators=64,
        max_depth=args.max_depth or None,
        min_samples_leaf=args.min_samples_leaf,
        n_jobs=4,
        random_state=args.seed,
        class_weight="balanced",
    )
    return model.fit(np.vstack(features), np.concatenate(labels))


def _scores(cache: Path, model: Any, captures: list[tuple[str, Any]], threshold: float) -> Scores:
    scores = np.zeros((3, 3), dtype=np.int64)
    for key, data in captures:
        voxels = np.load(cache / f"{key}_X.npy", mmap_mode="r")
        predicted = (model.predict_proba(np.asarray(voxels))[:, 1] >= threshold)[data["inv"]]
        utility = np.isin(data["cls"], _OPENTRENCH_UTILITY_CLASSES)
        excavation = data["cls"] == 2
        pipes = data["pipes"]
        for row, labels in enumerate((pipes, predicted, pipes | (predicted & data["region"]))):
            scores[row] += (
                np.count_nonzero(labels & utility),
                np.count_nonzero(labels & excavation),
                np.count_nonzero(utility),
            )
    return scores


def _iou(scores: Scores) -> NDArray[np.float64]:
    return 100 * scores[:, 0] / np.maximum(scores[:, 2] + scores[:, 1], 1)


def _report(title: str, per_area: dict[str, Scores]) -> None:
    ious = np.array([_iou(scores) for scores in per_area.values()])
    cells = " ".join(
        f"{name} {'/'.join(f'{v:.2f}' for v in _iou(s))}" for name, s in per_area.items()
    )
    mean = "/".join(f"{v:.2f}" for v in ious.mean(axis=0))
    print(f"{title}: {cells} | mean over areas {mean}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", nargs="+", action="append", required=True, metavar="NAME SCAN")
    parser.add_argument("--test-area", nargs="+", action="append", default=[], metavar="NAME SCAN")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--train-only",
        type=Path,
        nargs="+",
        help="Train only on these scans (of the areas not being scored)",
    )
    parser.add_argument("--samples-per-class", type=int, default=4000)
    parser.add_argument("--max-depth", type=int, default=0, help="Tree depth limit, 0 for none")
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    names = [group[0] for group in args.area + args.test_area]
    if len(set(names)) != len(names) or any(len(group) < 2 for group in args.area + args.test_area):
        parser.error("Each area needs a distinct name and at least one scan.")
    args.cache.mkdir(parents=True, exist_ok=True)
    only = {path.resolve() for path in args.train_only or []}

    def load(groups: list[list[str]]) -> dict[str, list[tuple[str, Any, Path]]]:
        return {
            name: [(*_cached(args.cache, name, Path(scan)), Path(scan)) for scan in scans]
            for name, *scans in groups
        }

    areas, tests = load(args.area), load(args.test_area)

    def training(excluded: str | None) -> list[tuple[str, Any]]:
        return [
            (key, data)
            for name, captures in areas.items()
            if name != excluded
            for key, data, scan in captures
            if not only or scan.resolve() in only
        ]

    held_out = {}
    for name, captures in areas.items():
        model = _model(args.cache, training(name), args)
        held_out[name] = _scores(
            args.cache, model, [(k, d) for k, d, _ in captures], args.threshold
        )
    _report("leave one area out", held_out)
    if tests:
        model = _model(args.cache, training(None), args)
        _report(
            "test areas",
            {
                name: _scores(args.cache, model, [(k, d) for k, d, _ in caps], args.threshold)
                for name, caps in tests.items()
            },
        )


if __name__ == "__main__":
    main()
