"""Train and run a CPU segmentation baseline for the OpenTrench3D comparison."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from trenchtwin.bench import _OPENTRENCH_UTILITY_CLASSES, _opentrench_classes
from trenchtwin.io import read_cloud, write_cloud
from trenchtwin.model import PointCloud

VOXEL_M = 0.02
NEIGHBOURHOODS = (16, 48)
SEED = 42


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


def main() -> None:
    from sklearn.ensemble import ExtraTreesClassifier
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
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
        max_depth=16,
        min_samples_leaf=8,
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
                sample = rng.choice(candidates, min(len(candidates), 25_000), replace=False)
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


if __name__ == "__main__":
    main()
