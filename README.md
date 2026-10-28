# TrenchTwin

**Point cloud of an open trench in, measured and QA-checked digital twin out.**

[Deutsch](README.de.md) | [Architecture](docs/ARCHITECTURE.md) | [Module contract](docs/CONTRACT.md) | [Roadmap](docs/ROADMAP.md) | [Benchmark](docs/BENCHMARK.md) | [Robustness](docs/ROBUSTNESS.md) | [Georeferencing](docs/GEOREFERENCING.md)

TrenchTwin takes a point cloud of an open trench, such as one captured with a smartphone LiDAR
scanner, and turns it into a digital twin. It finds the trench in any orientation on tilted ground,
measures length, width, depth and excavated volume, detects the pipes lying in it (diameter,
position, cover), checks the result against configurable QA rules and writes the outputs a site or
a back office can use: an as-built **DXF** for CAD, a **GeoJSON** for GIS, a **PDF report**, and a
data bundle for a browser-based **3D viewer** with a distance measuring tool. Everything is
available as a Python library, a command line tool and a REST API, and ships with a Dockerfile and a CI
workflow (the workflow has not run on a hosted CI yet).

> **Status: working prototype, validated on synthetic data only.** The pipeline runs end to end and
> is tested against synthetic scenes with exact ground truth. It has **not** yet been validated on
> real phone scans; that is the first item on the [roadmap](docs/ROADMAP.md). No accuracy figure in
> this repository should be read as field accuracy.

## What is implemented, what is planned

| Area | State | Notes |
|---|---|---|
| Synthetic scene generator with exact ground truth | Implemented | Ground, walls, floor and upper half of pipes only, as a phone sees them; noise, outliers, yaw, tilt, seeded |
| Point cloud import and cleaning | Implemented | PLY, LAS/LAZ, XYZ/TXT/CSV, OBJ; 1 cm voxel grid and statistical outlier removal |
| Trench detection | Implemented | Any yaw, tilted ground, UTM-sized coordinates; robust ground plane, depression, wall and floor fitting |
| Pipe detection | Implemented | Straight pipes along the trench axis (up to 5 degrees of misalignment is fitted, see [Known failure modes](#known-failure-modes)); circle fits in the cross-section |
| Measurements | Implemented | Length, mean width, max/mean depth, excavated volume by grid integration, pipe diameters |
| QA rules | Implemented | Seven rule codes with configurable thresholds, see [QA rules](#qa-rules) |
| DXF, GeoJSON, PDF exports | Implemented | See [Output formats](#output-formats) |
| 3D web viewer | Implemented | Single HTML file, orbit controls, QA panel, two-click distance tool |
| CLI, REST API, Docker, CI | Implemented | `trenchtwin demo / process / serve / benchmark`; CI workflow for Python 3.10 to 3.12 (not yet run on a hosted CI) |
| Accuracy benchmark on synthetic scenes | Implemented | Generated report in [docs/BENCHMARK.md](docs/BENCHMARK.md) |
| **Validation on real scans** | **Planned** | Needs real phone scans with reference measurements |
| **Georeferencing** | **Partial** | A manual rigid XY placement (rotation plus translation) and a CRS label are applied to the DXF and GeoJSON, see [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md). Not done: GNSS, control-point estimation, reprojection |
| Curved, branching or crossing pipes; sloped walls; shored trenches; several trenches per scan | Planned | Not modelled today, see [Limitations](#limitations) |
| Persistent job store, authentication, async processing in the API | Planned | The API keeps jobs in memory |

## How it works

```mermaid
flowchart LR
    S["synthetic.py<br/>demo, tests, benchmark"] -.-> A
    A["Point cloud<br/>.ply .las .laz .xyz .txt .csv .obj"] --> B["load_cloud + clean_cloud<br/>voxel grid, outlier removal"]
    B --> C["detect_trench<br/>ground plane, depression,<br/>walls, floor"]
    C --> D["detect_pipes<br/>circle fits in the<br/>cross-section"]
    D --> E["compute_measurements<br/>length, width, depth, volume"]
    E --> F["run_qa<br/>rule checks"]
    F --> G["TwinResult<br/>cloud, trench, pipes,<br/>measurements, QA"]
    G --> H["DXF"]
    G --> I["GeoJSON"]
    G --> J["PDF report"]
    G --> K["viewer_data.json<br/>3D web viewer"]
```

The CLI (`trenchtwin process`) and the REST API (`POST /v1/process`) both call the same function,
`trenchtwin.pipeline.process`. Algorithm details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Requires Python 3.10 or newer. From the repository root:

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"          # without uv: python3.12 -m venv .venv && pip install -e ".[dev]"

trenchtwin demo --out out/demo      # synthetic scene -> pipeline -> all outputs
trenchtwin serve                    # REST API on http://127.0.0.1:8000 (keeps running; use a second terminal)
```

`trenchtwin demo` generates a synthetic scene (10 m trench, two pipes, 17 degrees of yaw, 2 degrees
of ground tilt), runs the pipeline, prints the measured values next to the known ground truth and the
QA verdict, and writes `twin.dxf`, `twin.geojson`, `report.pdf`, `viewer_data.json` and `scene.ply`
(the cleaned cloud) to `out/demo`.

**Open the viewer.** The viewer is a static page; serve the repository root locally and point it at
the bundle the demo just wrote:

```bash
python -m http.server 8080 --bind 127.0.0.1
# then open:
#   http://127.0.0.1:8080/viewer/index.html?data=/out/demo/viewer_data.json
# a pre-built sample is also included:
#   http://127.0.0.1:8080/viewer/index.html?data=/viewer/sample/viewer_data.json
```

You can also open `viewer/index.html` through any static server and use the **Open...** button or
drag and drop a `viewer_data.json` onto the page. Keys: `M` measure (click two points), `T` top view,
`R` reset view, `P` toggle the panel. The viewer loads three.js (pinned to 0.160.0) from public CDNs,
so it needs an internet connection.

**Use the API** while `trenchtwin serve` is running (interactive OpenAPI docs at
`http://127.0.0.1:8000/docs`):

```bash
curl -F "file=@out/demo/scene.ply" http://127.0.0.1:8000/v1/process      # returns job_id, measurements, qa
curl -o twin.dxf http://127.0.0.1:8000/v1/jobs/<job_id>/dxf
```

The API does not serve the viewer itself, but it allows cross-origin `GET` requests, so the static
viewer from the step above can load a job directly:
`http://127.0.0.1:8080/viewer/index.html?data=http://127.0.0.1:8000/v1/jobs/<job_id>/viewer`.

**Docker:**

```bash
make docker
docker run --rm -p 8000:8000 trenchtwin:latest
curl http://127.0.0.1:8000/health
```

## Command line

| Command | What it does |
|---|---|
| `trenchtwin demo [--out DIR]` | Generate the synthetic demo scene, process it, print measured vs. ground truth and the QA verdict, write all outputs (default `out/demo`) |
| `trenchtwin process FILE [--out DIR]` | Process a point cloud file and write all outputs (default `out/<file name>`) |
| `trenchtwin serve [--host HOST] [--port PORT]` | Start the REST API with uvicorn (default `127.0.0.1:8000`) |
| `trenchtwin benchmark` | Run `benchmarks/run_benchmark.py` and write `docs/BENCHMARK.md` (needs a source checkout) |

`demo` and `process` also accept `--seed`; `process` additionally accepts `--clean/--no-clean`,
`--crs`, `--origin-x`, `--origin-y` and `--rotation-deg` (a manual rigid XY placement and a CRS label
for the DXF and GeoJSON, see [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md); the viewer bundle, PLY and
PDF stay in local coordinates). Run `trenchtwin --help` for the authoritative list. The QA thresholds are not exposed on the command line; the defaults
below apply. They can be changed through the Python API.

## REST API

Start with `trenchtwin serve`. Jobs live in the server process: the last 25 are kept, older ones
are evicted, and everything is gone after a restart.

| Method and path | Description |
|---|---|
| `GET /health` | Liveness check |
| `POST /v1/process` | Multipart upload (`file`, at most 200 MB, extension allow-list). Returns `{"job_id", measurements, qa}` |
| `GET /v1/jobs/{id}` | The same summary again (`job_id`, measurements, qa) |
| `GET /v1/jobs/{id}/dxf` | As-built DXF |
| `GET /v1/jobs/{id}/geojson` | GeoJSON feature collection |
| `GET /v1/jobs/{id}/report.pdf` | PDF report |
| `GET /v1/jobs/{id}/viewer` | `viewer_data.json` for the 3D viewer |

Job ids are validated as UUIDs, uploaded file names are never trusted (only the lower-cased
extension is checked against the allow-list), and uploads are streamed to a temporary directory with
the size limit enforced while receiving. Errors: 400 missing or unsupported file, 404 unknown job,
413 upload too large, 422 unreadable file or no trench found. The API has no authentication; do not
expose it to untrusted networks as is.

## QA rules

`run_qa` checks the geometry against the rules below. An issue carries a code, a severity, a message
and the measured `value` and `limit`. The report **passes when there is no issue with severity
`error`**; warnings and infos do not fail it. The defaults are illustrative engineering
placeholders, not taken from a specific standard or utility specification; set them from your own
project requirements.

| Code | Severity | Check | Rule parameter (default) |
|---|---|---|---|
| `MIN_COVER` | error | Cover = ground level minus the top of the pipe, per pipe | `min_cover_m` (0.6 m) |
| `PIPE_SEPARATION` | error | Gap between the surfaces of two neighbouring pipes | `min_pipe_separation_m` (0.1 m) |
| `MIN_DEPTH` | error | Trench depth, ground to floor | `min_depth_m` (0.3 m) |
| `FLOOR_SLOPE` | warning | Absolute slope of the trench floor along the axis | `max_floor_slope_pct` (2.0 %) |
| `LOW_DENSITY` | warning | Points inside the trench per m2 of plan-view area; flags scans too sparse to trust | `min_point_density_pts_m2` (200) |
| `CLEARANCE` | warning | Clear width between the outermost pipe surface and the trench wall, checked on each side | `min_width_over_pipe_m` (0.1 m) |
| `NO_PIPES` | warning | No pipe detected, so cover, separation and clearance checks could not run | none |

```python
from trenchtwin.pipeline import process
from trenchtwin.qa import QARules

result = process(cloud, qa_rules=QARules(min_cover_m=0.8, max_floor_slope_pct=1.0))
```

## Input formats

| Extension | Notes |
|---|---|
| `.ply` | ASCII or binary, via `plyfile`; RGB colours are read if present |
| `.las`, `.laz` | Via `laspy`; reading `.laz` needs a LAZ backend: `pip install -e ".[laz]"` (already included in the Docker image) |
| `.xyz`, `.txt`, `.csv` | One point per line, whitespace, comma or semicolon separated; an optional header row is skipped; columns 4 to 6 are read as RGB if they look like 0..255 integers |
| `.obj` | Vertex (`v`) lines only; faces and normals are ignored |

Coordinates are assumed to be in metres. Unsupported or empty files raise a `ValueError`. These
loaders are tested with synthetic files; no real scanner export has been tested yet.

## Output formats

| Output | File | Content |
|---|---|---|
| DXF (R2018, metres) | `twin.dxf` | Plan view with layers `TRENCH_OUTLINE`, `PIPE_AXIS`, `PIPE_OUTLINE`, `DIMENSIONS`, `TEXT`; a `CROSS_SECTION` block beside it; a measurement and QA summary as text |
| GeoJSON | `twin.geojson` | Trench polygon and one LineString per pipe with `diameter_mm`, `depth_m` (axis below ground) and `cover_m` (crown below ground); local x/y plus a configurable offset, CRS recorded as a label (default `EPSG:25832`), no reprojection |
| PDF report | `report.pdf` | Verdict, measurements table, QA table coloured by severity, pipe table, plan view and cross-section drawings (reportlab only) |
| Viewer bundle | `viewer_data.json` | Cloud sub-sampled to at most 250,000 points, trench outline, pipes, measurements and QA for `viewer/index.html` |
| Cleaned cloud | `scene.ply` | The cloud the detections refer to, binary PLY with float64 coordinates |

## Why this exists, and design choices

Documenting an open trench before it is backfilled (where the pipes lie, how deep, with how much
cover) is typically done by hand with a tape measure and photos. A smartphone with LiDAR can capture
the whole trench in a few minutes, but a raw point cloud is not a deliverable: the site manager needs
numbers, a pass/fail check, and files for CAD and GIS. TrenchTwin is the step between the scan and
that deliverable, built as a small, inspectable prototype.

- **Classical robust geometry, not a learned model.** RANSAC, least squares and histograms on the
  point cloud. Results are deterministic (every random stage takes a seed), every number traces back
  to points, no training data is needed, and the dependency set stays small (NumPy, SciPy). The
  price is explicit modelling assumptions (see [Limitations](#limitations)); where they break, a
  learned segmenter is the natural next step.
- **No assumption about orientation or level ground.** A phone scan has an arbitrary frame. The
  trench axis comes from the principal axis of the depressed region and is refined on the walls,
  the ground is a fitted, possibly tilted plane, and the tests use trenches rotated by arbitrary
  yaw at UTM-sized offsets.
- **Synthetic ground truth first.** The generator produces only what a phone sees from above and
  knows the exact depth, width, volume and pipe geometry, so every measurement is testable and the
  benchmark can report errors. The flip side: the simulator shares the pipeline's assumptions, so
  synthetic results are an upper bound, not a prediction for real scans.
- **A frozen data contract between stages.** `models.py` holds the shared types and
  [`docs/CONTRACT.md`](docs/CONTRACT.md) the public API of each module, so a stage (for example the
  pipe detector) can be replaced without touching the rest.
- **QA is explicit and auditable.** Rules have codes, severities, a measured value and a limit, and
  every export carries the same issues. Thresholds are parameters, not buried constants.
- **Outputs for the tools the audience already uses.** DXF with named layers, GeoJSON, a PDF, and a
  viewer that needs no build step, so a result can be checked visually before it is trusted.

## Accuracy benchmark

<!-- benchmark-summary:start -->
Accuracy against synthetic ground truth (depth, width, volume, pipe diameter and pipe position over
a grid of noise levels, yaw and tilt) is reported in [docs/BENCHMARK.md](docs/BENCHMARK.md). That
file is generated by `make benchmark` (or `trenchtwin benchmark`) and is the only place where
accuracy figures are stated; this README quotes none on purpose. The benchmark runs on synthetic
scenes, so it measures the algorithms under the simulator's assumptions (straight pipes, vertical
walls, Gaussian noise), not accuracy in the field.
<!-- benchmark-summary:end -->

## Limitations

- **Synthetic validation only.** No real scan is part of the repository or the tests.
- **Scene model.** One trench per cloud (the largest depression), a roughly rectangular footprint
  with parallel walls, and straight pipes along the trench axis that span at least a quarter of its
  length. Bends, branches, short stubs, house connections, crossing pipes and L-shaped or branching
  trenches are not modelled.
- **Visibility.** A phone sees pipes from above, so diameter and position come from the visible upper
  arc. Pipes covered by bedding, water, mud or shoring are not handled, and occlusions reduce the
  quality of the circle fit.
- **Width with sloped walls** is measured on wall points between 30 % and 70 % of the local depth, so
  it is a mid-depth width, not the width at the rim.
- **Length** is limited by what the scan covers; a trench that runs out of the scan reports the
  scanned length.
- **Units and scale.** Coordinates are assumed to be metres; there is no unit detection. Metric scale
  is the responsibility of the scanning app.
- **Manual georeferencing only.** The DXF and GeoJSON can be placed on a map with a user-supplied
  rotation and translation, and the CRS is recorded as a label. TrenchTwin does not use GNSS, does not
  estimate the transform from control points and does not reproject; a wrong transform is not
  detected. See [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md).
- <a id="known-failure-modes"></a>**Known failure modes.** The synthetic stress tests in
  [docs/ROBUSTNESS.md](docs/ROBUSTNESS.md) show cases where the pipeline returns without an error and
  the result is wrong: a pipe at an angle of 8 degrees to the trench was not detected, heavy noise with
  clutter led to missed and invented pipes, and a bent trench was measured as a straight, wider one with
  invented pipes. **A QA verdict of `pass` does not certify that every pipe was found**; the QA rules
  only check the pipes that were detected. Treat the pipe count as something to confirm in the viewer.
- **QA thresholds** are placeholders (see [QA rules](#qa-rules)), and only the Python API accepts
  custom rules.
- **No uncertainty estimates.** Measurements are point estimates without confidence intervals.
- **API.** In-memory job store limited to the last 25 jobs, no authentication, and a request
  returns only after the pipeline has finished (no job queue).
- **Viewer** needs internet access for three.js and shows a sub-sample of the cloud.
- This is not a surveying instrument and its output is not a certified as-built record.

## Development

```bash
make install     # .venv + editable install with dev extras
make test        # pytest
make lint        # ruff
make demo        # demo scene to out/demo
make serve       # REST API on http://127.0.0.1:8000
make benchmark   # accuracy benchmark -> docs/BENCHMARK.md
make docker      # build the image
```

Tests live in `tests/`, one file per module, and use synthetic scenes as fixtures. CI
(`.github/workflows/ci.yml`) runs ruff and pytest on Python 3.10, 3.11 and 3.12 and builds the
Docker image with a `/health` smoke test. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Roadmap

Validation on real scans comes first, then georeferencing, more pipe and trench geometries,
configurable QA profiles and a production-grade API. Details and status are in
[docs/ROADMAP.md](docs/ROADMAP.md).

## License

MIT, see [LICENSE](LICENSE).
