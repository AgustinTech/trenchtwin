"""Train and score the learned utility segmentation (``trenchtwin.core._segnet``) on OpenTrench3D.

Research script (needs ``trenchtwin[learned]``). A capture list has one ``AREA PATH`` line per
capture (AREA such as W1 or H2); every capture is voxelised once at 2 cm.

    python scripts/opentrench_segment.py prep dev.txt out/seg/dev
    python scripts/opentrench_segment.py train out/seg/model.pt --holdout  # val held out
    python scripts/opentrench_segment.py eval out/seg/model.pt --split val
    python scripts/opentrench_segment.py train out/seg/model.pt  # all development captures
    python scripts/opentrench_segment.py eval out/seg/model.pt --split test  # once per model

Scores are pooled over captures at full resolution, as the real-scan loop scores TrenchTwin:
IoU = TP / (utility points + trench points labelled utility).
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from trenchtwin.bench import _opentrench_classes
from trenchtwin.core import _segnet as sn
from trenchtwin.io import read_cloud

DATA = Path("out/seg")
#: kd-tree threads in a loader worker; the workers already run in parallel
_QUERY_WORKERS = -1


def _prep_one(job: tuple[str, str, Path]) -> str:
    area, path, out = job
    dst = out / f"{area}__{Path(path).stem}.npz"
    if not dst.exists():
        cloud = read_cloud(path)
        if cloud.rgb is None:
            raise SystemExit(f"{path} has no RGB")
        cls = _opentrench_classes(Path(path), len(cloud)).astype(np.uint8)
        xyz, rgb, inv = sn.voxelize(np.asarray(cloud.xyz, dtype=np.float64), cloud.rgb)
        votes = np.bincount(inv * 5 + cls, minlength=len(xyz) * 5).reshape(len(xyz), 5)
        np.savez(
            dst,
            xyz=xyz,
            rgb=rgb,
            label=votes.argmax(1).astype(np.uint8),
            inv=inv.astype(np.int32),
            cls=cls,
            area=area,
        )
    return dst.name


def prep(listing: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(*line.split(" ", 1), out) for line in listing.read_text().splitlines() if line]
    with Pool(8) as pool:
        for i, name in enumerate(pool.imap_unordered(_prep_one, jobs)):
            if i % 50 == 0:
                print(i, name, flush=True)


def files(data: Path, split: str) -> list[Path]:
    """Captures of a split; ``val`` is every 5th development capture of each area."""
    if split == "test":
        return sorted((data / "test").glob("*.npz"))
    dev = sorted((data / "dev").glob("*.npz"))
    if split == "dev":
        return dev
    val = {
        f
        for a in {f.name.split("__")[0] for f in dev}
        for f in [g for g in dev if g.name.startswith(a + "__")][::5]
    }
    return sorted(val) if split == "val" else sorted(set(dev) - val)


def _lidar_like(
    xyz: np.ndarray, rgb: np.ndarray, lab: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A region degraded towards a phone-LiDAR capture, voxelised again at 2 cm.

    Each with its own probability: holes, smoothing (the low-resolution depth sensor's maps are
    interpolated), colour from a misregistered pixel, another exposure, depth noise.
    """
    tree = cKDTree(xyz)
    keep = np.ones(len(xyz), dtype=bool)
    if rng.random() < 0.3:  # holes: blobs of 0.1-0.3 m
        centres = xyz[rng.choice(len(xyz), int(rng.integers(1, 12)))]
        dist, near = cKDTree(centres).query(xyz)
        keep = dist > rng.uniform(0.1, 0.3, len(centres))[near]
    p, c, lab = xyz[keep].astype(np.float64), rgb[keep].astype(np.float64), lab[keep]
    if rng.random() < 0.3:
        k = int(rng.integers(4, 13))
        p = p[cKDTree(p).query(p, k=k, workers=_QUERY_WORKERS)[1]].mean(axis=1)
    if rng.random() < 0.5:
        d = rng.normal(size=3)
        d *= rng.uniform(0, 0.03) / np.linalg.norm(d)
        c = rgb[tree.query(p + d, workers=_QUERY_WORKERS)[1]].astype(np.float64)
    if rng.random() < 0.5:
        c = c * rng.uniform(0.7, 1.3, 3)
    if rng.random() < 0.6:
        p = p + rng.normal(0, rng.uniform(0, 0.015), p.shape)
    vx, vc, inv = sn.voxelize(p, np.clip(c, 0, 255).astype(np.uint8))
    votes = np.bincount(inv * 5 + lab, minlength=len(vx) * 5).reshape(len(vx), 5)
    return vx, vc, votes.argmax(1).astype(lab.dtype)


class Crops(torch.utils.data.Dataset):  # type: ignore[type-arg]
    """Random training tiles: half centred on a utility voxel, rotated, scaled, colour-jittered."""

    def __init__(self, paths: list[Path], length: int, seed: int, lidar: bool = False) -> None:
        self.paths, self.length, self.seed, self.lidar = paths, length, seed, lidar
        self.cache: dict[int, tuple[Any, Any, Any]] = {}

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, item: int) -> sn.Sample:
        rng = np.random.default_rng((self.seed, item))
        i = int(rng.integers(len(self.paths)))
        if i not in self.cache:
            d = np.load(self.paths[i])
            self.cache[i] = (d["xyz"], d["rgb"], d["label"])
        xyz, rgb, lab = self.cache[i]
        util = np.flatnonzero(np.isin(lab, sn.UTILITY_CLASSES))
        centre = xyz[
            rng.choice(util) if util.size and rng.random() < 0.5 else rng.integers(len(xyz))
        ]
        if self.lidar and rng.random() < 0.7:  # 30 % stay clean
            m = int(1.5 * sn.TILE)
            near = (
                np.argpartition(((xyz - centre) ** 2).sum(1), m)[:m]
                if len(xyz) > m
                else np.arange(len(xyz))
            )
            xyz, rgb, lab = _lidar_like(xyz[near], rgb[near], lab[near], rng)
        if len(xyz) > sn.TILE:
            keep = np.argpartition(((xyz - centre) ** 2).sum(1), sn.TILE)[: sn.TILE]
        else:
            keep = np.concatenate([np.arange(len(xyz)), rng.choice(len(xyz), sn.TILE - len(xyz))])
        xyz, rgb, lab = xyz[keep], rgb[keep], lab[keep]
        a = rng.uniform(0, 2 * np.pi)
        rot = np.array(
            [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], np.float32
        )
        p = (xyz - xyz.mean(0)) @ rot.T * rng.uniform(0.9, 1.1, 3).astype(np.float32)
        if rng.random() < 0.5:
            p[:, 0] = -p[:, 0]
        p = p + np.clip(rng.normal(0, 0.002, p.shape), -0.01, 0.01).astype(np.float32)
        c = rgb.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.normal(0, 10, 3)
        if rng.random() < 0.1:
            c[:] = 128
        sample = sn.hierarchy(p, rng, _QUERY_WORKERS)
        sample["feat"], sample["label"] = sn.features(p, np.clip(c, 0, 255)), lab.astype(np.int64)
        return sample


def _worker_init(_: int) -> None:
    global _QUERY_WORKERS
    _QUERY_WORKERS = 1
    torch.set_num_threads(1)


def train(
    data: Path, out: Path, holdout: bool, iters: int, batch: int, seed: int, lidar: bool
) -> None:
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    loader = torch.utils.data.DataLoader(
        Crops(files(data, "train" if holdout else "dev"), iters * batch, seed, lidar),
        batch_size=batch,
        collate_fn=sn.collate,
        num_workers=8,
        persistent_workers=True,
        prefetch_factor=4,
        multiprocessing_context="spawn",
        worker_init_fn=_worker_init,
    )
    net = sn.SegNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=iters, pct_start=0.05)
    # trench points are the bulk of every capture; the rarer utility classes weigh more
    weight = torch.tensor([1.0, 1.5, 0.5, 1.5, 1.0], device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1)
    t0, avg = time.perf_counter(), 0.0
    for it, b in enumerate(loader):
        b = sn.to_device(b, device)
        loss = loss_fn(net(b), b["label"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        avg = 0.98 * avg + 0.02 * float(loss.detach()) if it else float(loss.detach())
        if it % 200 == 0 or it == iters - 1:
            print(f"it {it} loss {avg:.4f} {time.perf_counter() - t0:.0f}s", flush=True)
            torch.save(net.state_dict(), out)


def evaluate(data: Path, model: Path, split: str, threshold: float) -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = sn.load(str(model), device)
    rows = []
    for path in files(data, split):
        t = time.perf_counter()
        d = np.load(path)
        prob = sn.voxel_utility_probability(net, d["xyz"], d["rgb"], device)
        util, cls = prob[d["inv"]] >= threshold, d["cls"]
        ref = np.isin(cls, sn.UTILITY_CLASSES)
        rows.append(
            (
                str(d["area"]),
                int(ref.sum()),
                int((util & ref).sum()),
                int((util & (cls == 2)).sum()),
            )
        )
        iou = 100 * rows[-1][2] / max(rows[-1][1] + rows[-1][3], 1)
        print(f"{path.stem:<28} IoU {iou:6.2f}  {time.perf_counter() - t:5.1f}s", flush=True)

    def score(rs: list[tuple[str, int, int, int]]) -> float:
        return 100 * sum(r[2] for r in rs) / max(sum(r[1] + r[3] for r in rs), 1)

    areas = sorted({r[0] for r in rows})
    per = {a: score([r for r in rows if r[0] == a]) for a in areas}
    tp, ref_n, fp = (sum(r[i] for r in rows) for i in (2, 1, 3))
    print(
        f"{split}: n {len(rows)}  IoU {score(rows):.2f}  P {100 * tp / max(tp + fp, 1):.2f}  "
        f"R {100 * tp / max(ref_n, 1):.2f}  mean {np.mean(list(per.values())):.2f} | "
        + "  ".join(f"{a} {v:.1f}" for a, v in per.items())
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("listing", type=Path)
    p.add_argument("out", type=Path)
    t = sub.add_parser("train")
    t.add_argument("model", type=Path)
    t.add_argument("--data", type=Path, default=DATA)
    t.add_argument("--holdout", action="store_true", help="Keep the val captures out of training")
    t.add_argument("--iters", type=int, default=10_000)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument(
        "--lidar", action="store_true", help="Also train on phone-LiDAR-like degradations"
    )
    e = sub.add_parser("eval")
    e.add_argument("model", type=Path)
    e.add_argument("--data", type=Path, default=DATA)
    e.add_argument("--split", choices=("val", "dev", "test"), default="val")
    e.add_argument("--threshold", type=float, default=sn.THRESHOLD)
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.listing, a.out)
    elif a.cmd == "train":
        train(a.data, a.model, a.holdout, a.iters, a.batch, a.seed, a.lidar)
    else:
        evaluate(a.data, a.model, a.split, a.threshold)


if __name__ == "__main__":
    main()
