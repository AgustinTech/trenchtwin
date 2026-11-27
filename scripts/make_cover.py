"""Render the README cover (light and dark) from the demo scan.

Usage: python scripts/make_cover.py <scan dir with cloud.npz, labels.npy, analysis.json> <out dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

THEMES = {
    "light": {
        "bg": "#F2EDE3",
        "ink": "#1E1B17",
        "muted": "#7A7266",
        "pipes": ["#B4532F", "#2F5D4E"],
    },
    "dark": {
        "bg": "#14120F",
        "ink": "#EEE7D9",
        "muted": "#9A9184",
        "pipes": ["#D9744F", "#6FA58C"],
    },
}
SERIF = "/System/Library/Fonts/Supplemental/Didot.ttc"
SERIF_TEXT = "/System/Library/Fonts/Supplemental/Baskerville.ttc"
NOISE = 5


def _font(path: str, fallback: str = "serif") -> font_manager.FontProperties:
    """A font from a file, or a generic family when the file is missing."""
    return (
        font_manager.FontProperties(fname=path)
        if Path(path).exists()
        else font_manager.FontProperties(family=fallback)
    )


def _view(s: np.ndarray, t: np.ndarray, h: np.ndarray, azim: float = -32.0, elev: float = 30.0):
    """Oblique view of trench-frame coordinates: screen x, screen y and depth (larger is nearer)."""
    a, e = np.radians(azim), np.radians(elev)
    x = s * np.cos(a) - t * np.sin(a)
    d = s * np.sin(a) + t * np.cos(a)
    return x, h * np.cos(e) - d * np.sin(e), -d


def main(scan: Path, out: Path) -> None:
    xyz = np.load(scan / "cloud.npz")["xyz"]
    labels = np.load(scan / "labels.npy")
    analysis = json.loads((scan / "analysis.json").read_text())
    frame = analysis["frame"]
    o, u, v, w = (np.asarray(frame[k], float) for k in ("origin", "u", "v", "w"))
    rel = xyz[labels != NOISE] - o
    s, t, h = rel @ u, rel @ v, rel @ w
    keep = np.abs(t) < 4.2
    s, t, h = s[keep], t[keep], h[keep]
    rng = np.random.default_rng(0)
    pick = rng.choice(s.size, size=min(s.size, 90_000), replace=False)
    s, t, h = s[pick], t[pick], h[pick]
    sx, sy, depth = _view(s, t, h)
    order = np.argsort(depth)
    sx, sy, depth, h = sx[order], sy[order], depth[order], h[order]
    near = (depth - depth.min()) / np.ptp(depth)
    low = np.clip(-h / 1.7, 0, 1)

    pipes = []
    for p in analysis["utilities"]:
        c, d = np.asarray(p["axis_point"], float) - o, np.asarray(p["direction"], float)
        half = p["visible_length"] / 2
        ends = np.array([c - d * half, c + d * half])
        pipes.append(_view(ends @ u, ends @ v, ends @ w)[:2])

    title, text = _font(SERIF), _font(SERIF_TEXT)
    for name, th in THEMES.items():
        fig = plt.figure(figsize=(12, 6), dpi=200, facecolor=th["bg"])
        ax = fig.add_axes((0.40, 0.04, 0.58, 0.92))
        ax.set_facecolor(th["bg"])
        alpha = 0.10 + 0.35 * near * (1 - 0.45 * low)
        ax.scatter(sx, sy, s=0.35, c=th["ink"], alpha=alpha, linewidths=0, rasterized=True)
        for i, (px, py) in enumerate(pipes):
            colour = th["pipes"][i % len(th["pipes"])]
            ax.plot(px, py, color=colour, lw=2.6, solid_capstyle="round")
        ax.set_aspect("equal")
        ax.axis("off")

        fig.text(
            0.07,
            0.70,
            "FIELD INSPECTION  –  AS-BUILT",
            color=th["muted"],
            fontproperties=text,
            fontsize=9.5,
        )
        fig.text(0.07, 0.53, "TrenchTwin", color=th["ink"], fontproperties=title, fontsize=50)
        fig.lines.append(
            plt.Line2D(
                [0.07, 0.15], [0.48, 0.48], color=th["pipes"][0], lw=1.4, transform=fig.transFigure
            )
        )
        fig.text(
            0.07,
            0.36,
            "From a phone scan of an open trench\nto a measured, checked as-built.",
            color=th["ink"],
            fontproperties=text,
            fontsize=15,
            linespacing=1.5,
        )
        fig.text(
            0.07,
            0.14,
            "Geometry   Pipes   QA   PDF / DXF   Viewer   API   iPhone",
            color=th["muted"],
            fontproperties=text,
            fontsize=9.5,
        )
        fig.savefig(out / f"cover-{name}.png", facecolor=th["bg"])
        plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
