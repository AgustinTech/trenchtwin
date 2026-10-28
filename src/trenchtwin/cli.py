"""Command line: demo, process, serve."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import exports
from .pipeline import load_points, run_and_export
from .synthetic import make_trench


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="trenchtwin")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="generate a synthetic trench and process it")
    d.add_argument("--out", default="out")
    pr = sub.add_parser("process", help="process an XYZ/PLY file")
    pr.add_argument("file")
    pr.add_argument("--out", default="out")
    s = sub.add_parser("serve", help="start the REST API + viewer")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "demo":
        pts = make_trench()
        Path(a.out).mkdir(parents=True, exist_ok=True)
        exports.write_xyz(pts, Path(a.out) / "demo_trench.xyz")
        print(json.dumps(run_and_export(pts, a.out), indent=2))
    elif a.cmd == "process":
        print(json.dumps(run_and_export(load_points(a.file), a.out), indent=2))
    else:
        import uvicorn
        uvicorn.run("trenchtwin.api:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
