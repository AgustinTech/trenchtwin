"""Train and run a CPU segmentation baseline for the OpenTrench3D comparison."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from trenchtwin.bench import _OPENTRENCH_UTILITY_CLASSES, _opentrench_classes
from trenchtwin.io import read_cloud, write_cloud
from trenchtwin.model import PointCloud

VOXEL_M = 0.02
NEIGHBOURHOODS = (16, 48)
SEED = 42
# --combine: classifier points this far above TrenchTwin's floor line, inside its pipe search,
# join its pipes; a vertex takes the search mask of the analysed point within REGION_REACH_M
COMBINE_FLOOR_M = 0.03
REGION_REACH_M = 0.03


def _voxel_features(
    cloud: PointCloud,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float32]]:
    if cloud.rgb is None:
        raise ValueError("The baseline requires RGB point colours.")
    grid = np.floor((cloud.xyz - cloud.xyz.min(axis=0)) / VOXEL_M).astype(np.int64)
    key = np.ravel_multi_index(grid.T, tuple(grid.max(axis=0) + 1))
    _, index, inverse = np.unique(key, return_index=True, return_inverse=True)
    if len(index) < max(NEIGHBOURHOODS):
        raise ValueError(f"The baseline requires at least {max(NEIGHBOURHOODS)} occupied voxels.")
    xyz = cloud.xyz[index]
    rgb = cloud.rgb[index].astype(np.float32) / 255
    tree = cKDTree(xyz)
    features = np.empty((len(index), 3 + 10 * len(NEIGHBOURHOODS)), dtype=np.float32)
    features[:, :3] = rgb
    for start in range(0, len(index), 8192):
        stop = min(start + 8192, len(index))
        query = xyz[start:stop]
        distances, neighbours = tree.query(query, k=max(NEIGHBOURHOODS), workers=4)
        relative = xyz[neighbours] - query[:, None, :]
        for slot, count in enumerate(NEIGHBOURHOODS):
            local = relative[:, :count]
            mean = local.mean(axis=1, keepdims=True)
            centred = local - mean
            covariance = np.einsum("nki,nkj->nij", centred, centred) / count
            eigenvalues, directions = np.linalg.eigh(covariance)
            low, middle, high = np.maximum(eigenvalues, 0).T
            size = np.maximum(high, 1e-12)
            offset = 3 + 10 * slot
            features[start:stop, offset : offset + 10] = np.column_stack(
                (
                    (high - middle) / size,
                    (middle - low) / size,
                    low / size,
                    np.abs(directions[:, 2, 0]),
                    distances[:, count - 1],
                    -mean[:, 0, 2],
                    np.ptp(local[:, :, 2], axis=1),
                    rgb[neighbours[:, :count]].std(axis=1),
                )
            )
    return index, inverse, features


def _pipes_and_search_region(cloud: PointCloud) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """TrenchTwin's utility vertices, and the vertices its pipe search along the trench covered
    more than ``COMBINE_FLOOR_M`` above the floor line (none when it ran no such search, as in
    a bent trench). The search region is internal to the analysis, so it is recorded here."""
    from unittest import mock

    from trenchtwin.core import _pipeline, analyze
    from trenchtwin.model import Label

    searched: list[tuple[NDArray[np.float64], Any]] = []
    search = _pipeline.detect_pipes

    def record(points: Any, trench: Any, *args: Any, **kwargs: Any) -> Any:
        if not kwargs.get("strict_support") and not searched:
            searched.append((np.asarray(points.points, dtype=np.float64), trench))
        return search(points, trench, *args, **kwargs)

    with mock.patch.object(_pipeline, "detect_pipes", record):
        pipes = analyze(cloud).labels == Label.UTILITY
    region = np.zeros(len(cloud), dtype=bool)
    if searched:
        points, trench = searched[0]
        distance, nearest = cKDTree(points).query(cloud.xyz, distance_upper_bound=REGION_REACH_M)
        hit = np.isfinite(distance)
        region[hit] = np.asarray(trench.mask, dtype=bool)[nearest[hit]]
        line = np.asarray(trench.centre_line, dtype=np.float64)
        axis = (line[-1, :2] - line[0, :2]) / np.linalg.norm(line[-1, :2] - line[0, :2])
        along = (cloud.xyz[:, :2] - line[0, :2]) @ axis
        across = cloud.xyz[:, :2] - line[0, :2] - np.outer(along, axis)
        floor = np.interp(along, (line[:, :2] - line[0, :2]) @ axis, line[:, 2])
        floor += across @ np.asarray(trench.floor_cross, dtype=np.float64)
        region &= cloud.xyz[:, 2] > floor + COMBINE_FLOOR_M
    return pipes, region


def main() -> None:
    from sklearn.ensemble import ExtraTreesClassifier
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--combine",
        action="store_true",
        help="Also write TrenchTwin's pipes plus the predicted points inside its pipe search",
    )
    parser.add_argument(
        "--samples-per-class", type=int, default=25_000, help="Training voxels per class and scan"
    )
    parser.add_argument("--max-depth", type=int, default=16, help="Tree depth limit, 0 for none")
    parser.add_argument("--min-samples-leaf", type=int, default=8)
    args = parser.parse_args()
    if any(train.samefile(test) for train in args.train for test in args.test):
        parser.error("Training and test scans must come from different sites.")
    if len({path.name for path in args.test}) != len(args.test):
        parser.error("Test files must have distinct names for writing predictions.")

    rng = np.random.default_rng(SEED)
    train_features = []
    train_labels = []
    model = ExtraTreesClassifier(
        n_estimators=64,
        max_depth=args.max_depth or None,
        min_samples_leaf=args.min_samples_leaf,
        n_jobs=4,
        random_state=SEED,
        class_weight="balanced",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        started = perf_counter()
        for path in args.train:
            cloud = read_cloud(path)
            indices, _, features = _voxel_features(cloud)
            classes = _opentrench_classes(path, len(cloud))[indices]
            for is_utility, selected in (
                (True, np.isin(classes, _OPENTRENCH_UTILITY_CLASSES)),
                (False, classes == 2),
            ):
                candidates = np.flatnonzero(selected)
                sample = rng.choice(
                    candidates, min(len(candidates), args.samples_per_class), replace=False
                )
                train_features.append(features[sample])
                train_labels.append(np.full(len(sample), is_utility))
        labels = np.concatenate(train_labels)
        if labels.all() or not labels.any():
            parser.error("Training requires examples of utilities and excavation.")
        model.fit(np.vstack(train_features), labels)
        print(f"Training and training features: {perf_counter() - started:.2f} s", flush=True)

        for path in args.test:
            cloud = read_cloud(path)
            started = perf_counter()
            _, inverse, features = _voxel_features(cloud)
            utility = model.predict_proba(features)[:, 1] >= 0.5
            labels = np.where(utility[inverse], 0, 2).astype(np.uint8)
            print(
                f"{path.name}: features and inference {perf_counter() - started:.3f} s", flush=True
            )
            write_cloud(cloud, args.out / f"pred_{path.name}", labels=labels)
            if args.combine:
                pipes, region = _pipes_and_search_region(cloud)
                combined = pipes | (utility[inverse] & region)
                labels = np.where(combined, 0, 2).astype(np.uint8)
                write_cloud(cloud, args.out / f"combined_{path.name}", labels=labels)


if __name__ == "__main__":
    main()
