"""Regenerate ``viewer/sample/viewer_data.json`` from the current pipeline and exporter.

The checked-in sample is the file that ``README.md`` points users to. It must come from this
script (``make sample``) so it cannot silently drift from the exporter, and
``tests/test_viewer.py`` rebuilds it with :func:`build_sample` and compares it to the file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from trenchtwin.export import export_viewer_bundle
from trenchtwin.pipeline import process
from trenchtwin.synthetic import generate_trench

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "viewer" / "sample"
SAMPLE_MAX_POINTS = 5500
SAMPLE_DEPTH = 0.72
SAMPLE_SEED = 0


def build_sample(out_dir: Path) -> Path:
    """Run the sample scene through the pipeline and write ``viewer_data.json`` into ``out_dir``."""
    cloud, _ = generate_trench(
        length=12.0,
        width=1.1,
        depth=SAMPLE_DEPTH,
        pipes=[
            {"radius": 0.055, "offset": -0.1, "z": -SAMPLE_DEPTH + 0.055},
            {"radius": 0.08, "offset": 0.1, "z": -SAMPLE_DEPTH + 0.08},
        ],
        density=900.0,
        yaw_deg=22.0,
        seed=SAMPLE_SEED,
    )
    result = process(cloud, seed=SAMPLE_SEED)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_viewer_bundle(result, out_dir, max_points=SAMPLE_MAX_POINTS)
    return out_dir / "viewer_data.json"


def main() -> None:
    """Write the sample into ``viewer/sample`` (or ``--out``)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=SAMPLE_DIR, help="output directory")
    args = parser.parse_args()
    print(f"wrote {build_sample(args.out)}")


if __name__ == "__main__":
    main()
