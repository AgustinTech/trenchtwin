# TrenchTwin

Point cloud processing for open utility trenches — geometry, buried utilities, QA, exports, 3D viewer and REST API.
Portfolio project for [sizeless.de](https://sizeless.de): smartphone-LiDAR trench digital twins.

## What it does

- **Geometry** — length, width, depth, volume, floor slope and roughness, wall angles, cross-sections and longitudinal profile.
- **Utilities** — detects buried pipes (cylinder fit) and reports diameter, cover, station and crossing angle.
- **QA** — configurable checks against depth, width, floor slope, pipe cover and shoring requirements; each check produces a PASS / WARN / FAIL result.
- **Georeferencing** — places a local phone scan in a projected CRS from a few control points (CSV): 2D similarity fit with per-point residuals, leave-one-out check residuals and outlier detection; see [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md).
- **Exports** — print-grade PDF as-built report (A4: plan, cross-section, profile, measurements, utilities, QA, coordinate reference, control-point georeferencing), self-contained HTML report, JSON, GeoJSON (WGS84 via pyproj), drafted DXF R2018 (layers, plan with stations and dimensions, pipe axes and outlines, section A–A block, title block with QA, true 3-D geometry on separate layers), CSV (sections, profile, utilities), classified LAS/LAZ/PLY.
- **REST API** — FastAPI, background analysis, binary point buffer for the viewer, all exports as downloads.
- **3D viewer** — three.js web viewer, points coloured by semantic label, live scan list, download panel.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # or: uv pip install -e ".[dev]"

trenchtwin demo --out out/        # synthetic scene → all exports in out/ + measured-vs-truth table
trenchtwin process scan.laz --out out/ --crs EPSG:25830
                                  # an output that fails is reported and skipped; the others are
                                  # still written (data first, then reports and drawing); exit 1
trenchtwin process scan.ply --out out/ --crs EPSG:25832 \
    --control-points marks.csv    # georeferenced, see docs/GEOREFERENCING.md
trenchtwin serve                  # http://127.0.0.1:8000 (viewer + API)
```

## API

Interactive docs at `/api/docs` after `trenchtwin serve`.

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/api/health` | `{"status":"ok","version":"..."}` |
| `GET`  | `/api/config/defaults` | Default `AnalysisConfig` |
| `POST` | `/api/scans` | Upload scan (multipart: `file`, `name`, `crs`, `config`, `control_points`, `georef_tolerance`, `georef_vertical_tolerance`) → 202 |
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

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for current numbers on synthetic scenes.

## Requirements

- Python ≥ 3.11
- `pip install -e .` (core, no LAS or CRS transform)
- `pip install -e ".[las]"` adds LAS/LAZ read/write (`laspy[lazrs]`)
- `pip install -e ".[geo]"` adds WGS84 GeoJSON export (`pyproj`)
- `pip install -e ".[dev]"` adds all optional + test/lint tools

## File formats read

`.xyz .txt .csv .pts` (Leica) `.ply` `.las .laz` `.obj` (phone LiDAR meshes, y-up)

## License

MIT — see [LICENSE](LICENSE).
