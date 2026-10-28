# CLAUDE.md: guide for Claude Code working on TrenchTwin

## What this project is
TrenchTwin is an open-source prototype: a point cloud of an open trench goes in; trench geometry, detected pipes,
measurements, automatic QA checks, exports (DXF, GeoJSON, PDF report), a 3D web viewer and a REST API come out.
It is a portfolio project built in ~4 weeks to show a civil-engineering software startup that builds smartphone-LiDAR
trench digital twins (sizeless.de). The audience is a technical hiring manager. Quality and honesty matter more than
feature count.

## Source of truth
- `docs/CONTRACT.md`: exact public API of every module. Follow it. If you must deviate, update the contract in the same change.
- `src/trenchtwin/models.py`: shared data types. Additive changes only.
- `docs/ARCHITECTURE.md`, `docs/BENCHMARK.md`, `README.md`, `README.de.md`: must always match the code and the real numbers.

## Environment
- Python 3.12 venv in `.venv` (created with `uv`). Use `.venv/bin/python`, `.venv/bin/pytest`, `.venv/bin/ruff`.
- Install: `uv pip install -p .venv/bin/python -e ".[dev]"`
- Units are metres, local frame, z up. The trench can have any yaw; never assume it runs along +x.
- Docker Desktop is installed locally.
- The author has an iPhone Pro with LiDAR: real scans (PLY/LAS/OBJ from 3D Scanner App, Scaniverse or Polycam)
  are the main validation path. See `docs/CAPTURE_GUIDE.md` and `docs/REAL_DATA.md`.

## Quality bar (do not lower it)
1. Before finishing any change: `.venv/bin/pytest -q` and `.venv/bin/ruff check .` are both green.
2. Every module has tests in `tests/test_<module>.py`. Fix bugs by adding a failing test first.
3. Tests must be able to fail for the right reasons: realistic tolerances, no ground truth leaking into the algorithms.
4. Deterministic: pass seeds, use `np.random.default_rng(seed)`.
5. No `print()` in library code; type hints and docstrings on public functions.
6. Never overclaim. This is validated on synthetic data only. Do not invent numbers; every figure in the README
   must come from `docs/BENCHMARK.md` (regenerate it with `benchmarks/run_benchmark.py` after algorithm changes).
7. Security: uploads are size-limited while streaming, extension allow-listed, ids validated, temp files cleaned up, job store bounded.
8. Do not commit secrets, `.venv`, generated outputs or large binaries.
9. Small, focused commits with clear messages.

## How to verify a change end-to-end
```bash
.venv/bin/pytest -q && .venv/bin/ruff check .
.venv/bin/trenchtwin demo --out /tmp/tt-demo          # writes dxf, geojson, pdf, viewer_data.json, ply
.venv/bin/trenchtwin serve &                          # then: curl localhost:8000/health
docker build -t trenchtwin . && docker run --rm -p 8000:8000 trenchtwin
cd viewer && python -m http.server 8080               # open /?data=sample/viewer_data.json, console must be clean
```

## Where to look for what is left
1. `git log --oneline` and `git status` to see the real state.
2. Run the full test suite and note failures.
3. `docs/ROADMAP.md` lists the week-by-week plan. Check each item against the code, do not trust the checkboxes.
4. Known gaps to verify and close if still open:
   - Real-scan validation: a loader path tested with a public/real LiDAR trench scan (PLY/LAS) and documented results.
   - Robustness: trenches with bends, partial occlusion, clutter, pipes at an angle.
   - Georeferencing in GeoJSON/DXF (origin, CRS) and a documented example.
   - Viewer polish (measurement tool, QA panel, phone width) and a deployed demo.
   - Demo assets: a 2-minute screen recording script, screenshots in `docs/img/`.
   - CI green on GitHub (pytest on 3.10/3.11/3.12, ruff, docker build).
