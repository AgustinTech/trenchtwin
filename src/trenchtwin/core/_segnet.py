"""Learned utility segmentation: a PointNeXt-style point network in plain PyTorch.

Optional (``pip install trenchtwin[learned]``): the analysis imports this module only when
``AnalysisConfig.segmentation_weights`` names a trained model. The network labels points of a
coloured scan as utility or not; pipe geometry still comes from the fitted cylinders. It was
trained on OpenTrench3D photogrammetry captures (CC BY-NC 4.0, ``scripts/opentrench_segment.py``),
so it needs RGB and is validated on that data only.

Neighbourhoods are computed on the CPU (``scipy.spatial.cKDTree``); the network itself only
gathers and applies per-point MLPs, so it runs on any PyTorch device without compiled ops.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from torch import nn

#: Input voxel size (m); every stage below it halves the resolution twice.
VOXEL_M = 0.02
GRIDS_M = (0.04, 0.08, 0.16, 0.32)
WIDTHS = (32, 64, 128, 256, 512)
BLOCKS = (1, 2, 3, 2, 2)
NEIGHBOURS = 16
#: Voxels per network pass; larger scans are covered by overlapping tiles.
TILE = 40_000
#: OpenTrench3D classes counted as utility (main, other, inactive).
UTILITY_CLASSES = (0, 1, 3)
N_CLASSES = 5
#: Utility probability above which a point is labelled utility; chosen on the held-out
#: development captures (IoU 84.5 % at 0.60, within 0.4 points from 0.55 to 0.65).
THRESHOLD = 0.6

Sample = dict[str, Any]


def _cell_keys(xyz: NDArray[np.floating[Any]], size: float) -> NDArray[np.int64]:
    cell = np.floor((xyz - xyz.min(axis=0)) / size).astype(np.int64)
    return (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]


def voxelize(
    xyz: NDArray[np.float64], rgb: NDArray[np.uint8]
) -> tuple[NDArray[np.float32], NDArray[np.uint8], NDArray[np.int64]]:
    """Mean position and colour per 2 cm voxel, plus each point's voxel index."""
    _, inverse, counts = np.unique(
        _cell_keys(xyz, VOXEL_M), return_inverse=True, return_counts=True
    )
    n = len(counts)
    pos = np.stack([np.bincount(inverse, xyz[:, i], n) for i in range(3)], axis=1) / counts[:, None]
    col = np.stack(
        [np.bincount(inverse, rgb[:, i].astype(np.float64), n) for i in range(3)], axis=1
    )
    return pos.astype(np.float32), (col / counts[:, None]).astype(np.uint8), inverse


def hierarchy(p: NDArray[np.float32], rng: np.random.Generator, workers: int = -1) -> Sample:
    """Grid-subsampled stages with neighbour, pooling and interpolation indices.

    Each stage keeps one point per cell, trimmed or padded with repeats to a quarter of the
    stage above, so a tile always has the same tensor shapes (MPS compiles a graph per shape).
    """
    pos = [p]
    for size in GRIDS_M:
        prev = pos[-1]
        order = rng.permutation(len(prev))
        _, first = np.unique(_cell_keys(prev, size)[order], return_index=True)
        pick = order[first]
        target = len(p) // 4 ** len(pos)
        if len(pick) >= target:
            pick = rng.permutation(pick)[:target]
        else:
            pick = np.concatenate([pick, rng.choice(len(prev), target - len(pick))])
        pos.append(prev[pick])
    trees = [cKDTree(x) for x in pos]
    local, down, up, upw = [], [], [], []
    for s, x in enumerate(pos):
        local.append(trees[s].query(x, k=min(NEIGHBOURS, len(x)), workers=workers)[1])
        if s:
            k = min(NEIGHBOURS, len(pos[s - 1]))
            down.append(trees[s - 1].query(x, k=k, workers=workers)[1])
        if s < len(pos) - 1:
            dist, idx = trees[s + 1].query(x, k=3, workers=workers)
            w = 1.0 / (dist + 1e-8)
            up.append(idx)
            upw.append((w / w.sum(axis=1, keepdims=True)).astype(np.float32))
    return {"pos": pos, "local": local, "down": down, "up": up, "upw": upw}


def features(xyz: NDArray[np.float32], rgb: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    """Per-point input: colour centred on grey and height above the tile's lowest point."""
    return np.column_stack([rgb / 255.0 - 0.5, xyz[:, 2:3] - np.min(xyz[:, 2])]).astype(np.float32)


def collate(samples: list[Sample]) -> Sample:
    """Concatenate samples into one flat batch, offsetting every index to the joined stages."""
    n_stage = len(samples[0]["pos"])
    parts: dict[str, list[list[NDArray[Any]]]] = {
        k: [[] for _ in range(n_stage)] for k in ("pos", "local", "down", "up", "upw")
    }
    offsets = np.zeros(n_stage, np.int64)
    for b in samples:
        for s in range(n_stage):
            parts["pos"][s].append(b["pos"][s])
            parts["local"][s].append(b["local"][s] + offsets[s])
            if s:
                parts["down"][s - 1].append(b["down"][s - 1] + offsets[s - 1])
            if s < n_stage - 1:
                parts["up"][s].append(b["up"][s] + offsets[s + 1])
                parts["upw"][s].append(b["upw"][s])
        offsets += [len(x) for x in b["pos"]]
    out: Sample = {
        k: [
            np.concatenate(v).astype(np.int32 if k in ("local", "down", "up") else np.float32)
            for v in stages
            if v
        ]
        for k, stages in parts.items()
    }
    out["feat"] = np.concatenate([b["feat"] for b in samples])
    out["label"] = np.concatenate([b["label"] for b in samples])
    return out


def to_device(batch: Sample, device: torch.device) -> Sample:
    """Move a collated batch to ``device``; int32 indices become int64 there."""

    def move(x: NDArray[Any]) -> torch.Tensor:
        t = torch.from_numpy(x).to(device)
        return t.long() if t.dtype == torch.int32 else t

    return {k: [move(x) for x in v] if isinstance(v, list) else move(v) for k, v in batch.items()}


def _mlp(c_in: int, c_out: int, act: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(c_in, c_out, bias=False), nn.BatchNorm1d(c_out)]
    return nn.Sequential(*layers, nn.ReLU()) if act else nn.Sequential(*layers)


def _grouped(
    f: torch.Tensor,
    p_from: torch.Tensor,
    p_to: torch.Tensor,
    idx: torch.Tensor,
    radius: float,
    layer: nn.Module,
) -> torch.Tensor:
    """Max over each point's neighbours of an MLP on (neighbour feature, relative position)."""
    g = torch.cat([f[idx], (p_from[idx] - p_to[:, None]) / radius], dim=-1)
    m, k, c = g.shape
    out: torch.Tensor = layer(g.reshape(m * k, c)).reshape(m, k, -1).amax(dim=1)
    return out


class _Block(nn.Module):
    """PointMetaBase block: the MLP runs before grouping (once per point, not per neighbour),
    a position embedding is added per neighbour, max pooling, then a 4x pointwise expansion."""

    def __init__(self, c: int, radius: float) -> None:
        super().__init__()
        self.radius = radius
        self.pre = nn.Linear(c, c, bias=False)
        self.pos = nn.Linear(3, c, bias=False)
        self.norm = nn.BatchNorm1d(c)
        self.ffn = nn.Sequential(_mlp(c, 4 * c), _mlp(4 * c, c, act=False))

    def forward(self, f: torch.Tensor, p: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        h = self.pre(f)[idx] + self.pos((p[idx] - p[:, None]) / self.radius)
        h = torch.relu(self.norm(h.amax(dim=1)))
        return torch.relu(f + self.ffn(h))


class SegNet(nn.Module):
    """Encoder-decoder over the grid hierarchy; logits for the OpenTrench3D classes."""

    def __init__(self, c_in: int = 4, n_classes: int = N_CLASSES) -> None:
        super().__init__()
        self.radii = (2.5 * VOXEL_M, *(2.5 * g for g in GRIDS_M))
        self.stem = _mlp(c_in, WIDTHS[0])
        self.down = nn.ModuleList(_mlp(WIDTHS[s - 1] + 3, WIDTHS[s]) for s in range(1, 5))
        self.blocks = nn.ModuleList(
            nn.ModuleList(_Block(WIDTHS[s], self.radii[s]) for _ in range(BLOCKS[s]))
            for s in range(5)
        )
        self.up = nn.ModuleList(
            nn.Sequential(_mlp(WIDTHS[s + 1] + WIDTHS[s], WIDTHS[s]), _mlp(WIDTHS[s], WIDTHS[s]))
            for s in range(4)
        )
        self.head = nn.Sequential(
            _mlp(WIDTHS[0], WIDTHS[0]), nn.Dropout(0.3), nn.Linear(WIDTHS[0], n_classes)
        )

    def forward(self, b: Sample) -> torch.Tensor:
        pos = b["pos"]
        f = self.stem(b["feat"])
        for blk in cast(nn.ModuleList, self.blocks[0]):
            f = blk(f, pos[0], b["local"][0])
        skips = [f]
        for s in range(1, 5):
            f = _grouped(f, pos[s - 1], pos[s], b["down"][s - 1], self.radii[s], self.down[s - 1])
            for blk in cast(nn.ModuleList, self.blocks[s]):
                f = blk(f, pos[s], b["local"][s])
            skips.append(f)
        for s in range(3, -1, -1):
            f = (f[b["up"][s]] * b["upw"][s][..., None]).sum(dim=1)
            f = self.up[s](torch.cat([f, skips[s]], dim=-1))
        logits: torch.Tensor = self.head(f)
        return logits


@lru_cache(maxsize=2)
def load(weights: str, device: str = "cpu") -> SegNet:
    """The trained network stored at ``weights`` (a ``state_dict``), in eval mode."""
    net = SegNet()
    state = torch.load(Path(weights), map_location=device, weights_only=True)
    net.load_state_dict(state)
    return net.to(device).eval()


def voxel_utility_probability(
    net: SegNet, xyz: NDArray[np.float32], rgb: NDArray[np.uint8], device: str = "cpu"
) -> NDArray[np.float32]:
    """Utility probability per voxel, averaged over overlapping tiles of ``TILE`` voxels."""
    rng = np.random.default_rng(0)
    n = len(xyz)
    if n <= TILE:
        tiles = [np.concatenate([np.arange(n), rng.choice(n, TILE - n)])]
    else:
        tree, todo, tiles = cKDTree(xyz), np.ones(n, dtype=bool), []
        while todo.any():
            keep = tree.query(xyz[np.flatnonzero(todo)[0]], k=TILE)[1]
            tiles.append(keep)
            todo[keep[: int(0.6 * TILE)]] = False  # the inner 60 % is covered: tiles overlap
    prob = np.zeros(n, np.float32)
    hits = np.zeros(n, np.float32)
    with torch.no_grad():
        for keep in tiles:
            p = xyz[keep] - xyz[keep].mean(axis=0)
            sample = hierarchy(p, rng)
            sample["feat"] = features(p, rgb[keep].astype(np.float32))
            sample["label"] = np.zeros(len(keep), np.int64)
            batch = to_device(collate([sample]), torch.device(device))
            out = net(batch).float().softmax(dim=-1)[:, list(UTILITY_CLASSES)].sum(dim=1)
            np.add.at(prob, keep, out.cpu().numpy())
            np.add.at(hits, keep, 1.0)
    return (prob / np.maximum(hits, 1.0)).astype(np.float32)


def utility_probability(
    xyz: NDArray[np.float64], rgb: NDArray[np.uint8], weights: str
) -> NDArray[np.float32]:
    """Utility probability the trained network gives each point of a coloured scan (that of its
    2 cm voxel)."""
    vox_xyz, vox_rgb, inverse = voxelize(xyz, rgb)
    prob: NDArray[np.float32] = voxel_utility_probability(load(weights), vox_xyz, vox_rgb)[inverse]
    return prob


def utility_mask(
    xyz: NDArray[np.float64], rgb: NDArray[np.uint8], weights: str, threshold: float = THRESHOLD
) -> NDArray[np.bool_]:
    """Points of a coloured scan the trained network labels as utility."""
    mask: NDArray[np.bool_] = utility_probability(xyz, rgb, weights) >= threshold
    return mask
