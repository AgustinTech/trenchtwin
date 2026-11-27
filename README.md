# TrenchTwin

**From a phone scan of an open utility trench to a measured, QA-checked as-built.**
Trench geometry, buried pipes, QA checks, PDF and DXF drawings, a 3D web viewer, a REST API and a
native iPhone capture app.

[![CI](https://github.com/AgustinTech/trenchtwin/actions/workflows/ci.yml/badge.svg)](https://github.com/AgustinTech/trenchtwin/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cover-dark.png">
  <img alt="TrenchTwin: the synthetic demo trench as a point cloud with its two detected pipes" src="docs/img/cover-light.png">
</picture>

Portfolio project for [sizeless.de](https://sizeless.de), which builds smartphone-LiDAR trench
digital twins. Every figure in the results table is measured and comes from
[docs/BENCHMARK.md](docs/BENCHMARK.md) or [docs/OPENTRENCH3D.md](docs/OPENTRENCH3D.md).

## Results

| Data | Result |
|---|---|
| 10 synthetic scenes with exact ground truth ([BENCHMARK.md](docs/BENCHMARK.md)) | 10 of 10 pass: length, depth and width within 1 mm, volume within 1.6 %, pipe position within 2 mm, diameter within 2.2 mm |
| 113 held-out real trench captures, [OpenTrench3D](docs/OPENTRENCH3D.md) | Pipe search alone: 26.1 % utility IoU at 85.2 % precision |
| same, with the optional learned segmentation (needs RGB), scored once | 85.8 % utility IoU at 95.2 % precision; the reported pipes cover 86.1 % of the annotated utility points at 91.8 % precision, pipes and utility parts 89.3 % at 91.9 % |
| Real phone scans checked against field measurements | Not done yet |

## What it does

- **Geometry** — length, width, depth, volume, floor slope and roughness, wall angles, cross-sections and longitudinal profile.
- **Utilities** — detects buried pipes (cylinder fit) and reports diameter, cover, station and crossing angle.
- **QA** — configurable checks against depth, width, floor slope, pipe cover and shoring requirements; each check produces a PASS / WARN / FAIL result.
- **Phone scans** — designed for 3D Scanner App, Scaniverse and Polycam exports (PLY, OBJ meshes, LAS): detects the up axis (ARKit y-up, z-up, flipped) and the units (m, cm, mm) from the geometry with a confidence score, refuses to guess when the geometry does not decide, or takes `--up-axis` / `--units`; absurd sizes (a 10 km trench) become an error that names the fix. Validated on synthetic scans converted to every orientation, unit and file type, not yet on a corpus of real app exports. How to scan a trench: [docs/CAPTURE_GUIDE.md](docs/CAPTURE_GUIDE.md).
- **Georeferencing** — places a local phone scan in a projected CRS from a few control points (CSV): 2D similarity fit with per-point residuals, leave-one-out check residuals and outlier detection; see [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md).
- **Exports** — print-grade PDF as-built report (A4: plan, cross-section, profile, measurements, utilities, QA, coordinate reference, control-point georeferencing), self-contained HTML report, JSON, GeoJSON (WGS84 via pyproj), drafted DXF R2018 (layers, plan with stations and dimensions, pipe axes and outlines, section A–A block, title block with QA, true 3-D geometry on separate layers), CSV (sections, profile, utilities), classified LAS/LAZ/PLY.
- **REST API** — FastAPI, background analysis, binary point buffer for the viewer, all exports as downloads.
- **3D viewer** — three.js web viewer (offline, phone-width layout, keyboard accessible): trench outline and pipe overlays, snapping two-point measure tool, cross-section at any station, QA panel, drag-and-drop upload with progress, export downloads, and an optional colour surface for RGB scans; see [docs/viewer.md](docs/viewer.md).
- **iPhone app** — native SwiftUI capture app in `ios/` (LiDAR iPhone or iPad, iOS 26): scans the trench with a live point cloud and coverage guidance, sends it to `trenchtwin serve` (default `http://127.0.0.1:8000`) and shows the result: verdict, metrics, 3D trench, sections, pipes, QA and exports; English and Spanish. Open `ios/TrenchTwin.xcodeproj` in Xcode.

## How it works

`analyze(cloud, config) -> Analysis` runs one pipeline: preprocessing, normals, the trench frame
(axis, ground and floor), point segmentation, the pipe search (cylinder fits at any angle), the
trench geometry and the QA checks. Everything downstream (exports, reports, API, viewer and the
iPhone app) reads the same `Analysis`.

| Path | Role |
|---|---|
| `src/trenchtwin/core/` | Analysis pipeline |
| `src/trenchtwin/io/` | Readers and writers: XYZ/TXT/CSV/PTS, PLY, LAS/LAZ, OBJ (phone scans, y-up aware) |
| `src/trenchtwin/export/`, `report/` | JSON, GeoJSON, CSV, DXF R2018, HTML and PDF reports |
| `src/trenchtwin/api/`, `viewer/`, `cli.py` | REST API and scan store, 3D web viewer (three.js, works offline), command line |
| `ios/` | SwiftUI capture app and the `TrenchTwinKit` package |
| `tests/`, `scripts/` | Test suite; demo, OpenTrench3D evaluation, georeferencing and cover-image scripts |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # or: uv pip install -e ".[dev]"

trenchtwin demo --out out/        # synthetic scene → all exports in out/ + measured-vs-truth table
trenchtwin process scan.laz --out out/ --crs EPSG:25830
                                  # an output that fails is reported and skipped; the others are
                                  # still written (data first, then reports and drawing); exit 1
trenchtwin process "Scan 3.obj" --out out/   # phone export: up axis and units detected
trenchtwin process scan.ply --out out/ --crs EPSG:25832 \
    --control-points marks.csv    # georeferenced, see docs/GEOREFERENCING.md
trenchtwin serve                  # http://127.0.0.1:8000 (viewer + API)
trenchtwin serve --segmentation-weights out/seg/model.pt  # optional learned utility labels
```

## API

Interactive docs at `/api/docs` after `trenchtwin serve`.

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/api/health` | `{"status":"ok","version":"..."}` |
| `GET`  | `/api/config/defaults` | Default `AnalysisConfig` |
| `GET`  | `/api/limits` | Accepted upload formats and size cap (the viewer checks a file before sending it) |
| `POST` | `/api/scans` | Upload scan (multipart: `file`, `name`, `up_axis`, `units`, `crs`, `config`, `control_points`, `georef_tolerance`, `georef_vertical_tolerance`) → 202 |
| `POST` | `/api/scans/demo` | Create demo scan → 202 |
| `GET`  | `/api/scans` | All scan summaries |
| `GET`  | `/api/scans/{id}` | Scan detail + analysis when done |
| `GET`  | `/api/scans/{id}/points` | Binary point buffer (TTP1 format) |
| `GET`  | `/api/scans/{id}/section?station=X` | Cross-section at station |
| `GET`  | `/api/scans/{id}/exports/{name}` | Download export |

## Exports

| Name | Format | Content |
|------|--------|---------|
| `report.pdf` | PDF (A4) | As-built report: plan and section at standard scales (a narrow trench's plan is widened across the axis, as noted on the sheet), profile, measurements, utilities, QA, coordinates, control-point fit and residuals when georeferenced |
| `report.html` | HTML | Self-contained printable inspection report |
| `analysis.json` | JSON | Full analysis (world + local coords) |
| `trench.geojson` | GeoJSON | Outline, centerline and utilities (WGS84 when CRS known) |
| `drawing.dxf` | DXF R2018 | Layered as-built drawing: plan (outline, axis, stations, dimensions, pipes), section A–A block, title block, 3-D layers |
| `sections.csv` | CSV | Cross-section geometry per station |
| `profile.csv` | CSV | Longitudinal profile |
| `utilities.csv` | CSV | Per-utility measurements |
| `classified.ply/las/laz` | Binary | Input cloud with per-point semantic labels |

## Accuracy benchmark

```bash
python -m trenchtwin.bench --markdown docs/BENCHMARK.md
```

[docs/BENCHMARK.md](docs/BENCHMARK.md) holds the current numbers on synthetic scenes. The
[OpenTrench3D comparison](docs/OPENTRENCH3D.md) scores utility labels on annotated photogrammetry
scans of real trenches, with a reproducible CPU segmentation baseline and the optional learned
utility segmentation.


## Known limits

- Dimensions are validated on synthetic scenes only; on real scans only the utility point labels
  are scored.
- Every measurement uses one straight axis; a trench that curves in plan is flagged, and its width
  can then be several centimetres off.
- A duct whose radius is under about 2.5 times the scan noise (DN50 at 10 mm noise) is often not
  detected; two small pipes touching at 13–16 mm noise can be taken for one.
- A scan with nothing beyond the far wall can put the ground under that rim and report the trench
  too shallow.
- Without the learned segmentation (which needs RGB), real-scan utility IoU is 26.1 %.

The full list, with the scenes and numbers behind each point, is in
[docs/KNOWN_LIMITS.md](docs/KNOWN_LIMITS.md).


## Documentation

| Document | Content |
|---|---|
| [docs/CAPTURE_GUIDE.md](docs/CAPTURE_GUIDE.md) | How to scan a trench with a phone |
| [docs/api.md](docs/api.md) | HTTP API, export names and the binary point-buffer format |
| [docs/viewer.md](docs/viewer.md) | The 3D web viewer |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | Accuracy on synthetic scenes (generated by `python -m trenchtwin.bench`) |
| [docs/OPENTRENCH3D.md](docs/OPENTRENCH3D.md) | Utility detection on real annotated scans, the baseline and why runs are missed |
| [docs/KNOWN_LIMITS.md](docs/KNOWN_LIMITS.md) | Known limits with the scenes and figures behind them |
| [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md) | Control-point georeferencing and its residual checks |
| [docs/examples/](docs/examples/) | Example input files (control points) |

## Requirements

- Python ≥ 3.11
- `pip install -e .` (core, no LAS or CRS transform)
- `pip install -e ".[las]"` adds LAS/LAZ read/write (`laspy[lazrs]`)
- `pip install -e ".[geo]"` adds WGS84 GeoJSON export (`pyproj`)
- `pip install -e ".[learned]"` adds the optional learned utility segmentation (`torch`)
- `pip install -e ".[dev]"` adds all optional + test/lint tools

## File formats read

`.xyz .txt .csv .pts` (Leica) `.ply` `.las .laz` `.obj` (phone LiDAR meshes; vertices are used).
Up axis and units are detected (`--up-axis auto`, `--units auto`) unless given; files with a CRS
are taken as z-up metres. The CLI prints what it detected and how sure it is, and stops with a
message naming the option to set when the geometry does not decide.

## License

MIT — see [LICENSE](LICENSE).
