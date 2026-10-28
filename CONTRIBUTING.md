# Contributing to TrenchTwin

Thanks for your interest. TrenchTwin turns a point cloud of an open trench into a digital twin
(trench geometry, pipes, measurements, QA, DXF/GeoJSON/PDF exports, 3D viewer, REST API).

## Development setup

Requires Python 3.10 or newer.

```bash
make install     # creates .venv and installs the package with dev extras (editable)
make test        # pytest
make lint        # ruff
make demo        # run the synthetic demo scene end to end (writes to out/demo)
make serve       # REST API on http://127.0.0.1:8000
make benchmark   # accuracy benchmark, writes docs/BENCHMARK.md
make sample      # regenerate viewer/sample/viewer_data.json (tests fail if it goes stale)
make docker      # build the Docker image (needs Docker)
```

No real scan is needed to develop: all tests and the demo use synthetic scenes from
`trenchtwin.synthetic`, which also provide exact ground truth.

## Project conventions

The binding description of every module and its public API is [`docs/CONTRACT.md`](docs/CONTRACT.md);
the shared data types live in `src/trenchtwin/models.py`. Please read both before changing code.

- Units are metres, local frame, z up. The trench axis can have any yaw: never assume it runs along +x.
- Type hints everywhere, docstrings on public functions, no `print()` in library code
  (the CLI is the only place that talks to the terminal).
- Anything random takes a `seed` and uses `np.random.default_rng(seed)`, so results are reproducible.
- Style is enforced by `ruff` (line length 100). Run `make lint` before pushing.
- Changes to `models.py` alter the contract between all modules: open an issue or discuss the change
  first, and update `docs/CONTRACT.md` in the same pull request.

## Tests

- One file per module: `tests/test_<module>.py`.
- Tests must be fast (under 20 s per file) and use synthetic scenes as fixtures, not committed scans.
- Add a test with every bug fix and every new behaviour. Prefer asserting against the synthetic
  ground truth (depth, width, pipe radius and position, volume) with explicit tolerances.

## Pull requests

1. Fork and create a topic branch.
2. Keep the change focused; update docs (README, `docs/`) when behaviour changes.
3. Make sure `make lint` and `make test` pass. CI runs both on Python 3.10, 3.11 and 3.12 and also
   builds the Docker image and smoke-tests `GET /health`.
4. Describe what changed and why, and mention any accuracy impact (re-run `make benchmark` if the
   detection or measurement code changed).

## Docker

```bash
make docker
docker run --rm -p 8000:8000 trenchtwin:latest
curl http://127.0.0.1:8000/health
```

The image is multi-stage, runs as a non-root user and serves the API with `trenchtwin serve`.

## Reporting issues

Please include the TrenchTwin version, Python version, how the point cloud was captured (device, app,
format, approximate size), and, if you can share it, a small cropped scan that reproduces the problem.
Do not post scans of private property or personal data in public issues.

## License

By contributing you agree that your contributions are licensed under the MIT License (see `LICENSE`).
