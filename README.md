# TrenchTwin

Point cloud processing for open utility trenches — geometry, buried utilities, QA, exports, 3D viewer and REST API.
Portfolio project for [sizeless.de](https://sizeless.de): smartphone-LiDAR trench digital twins.

## What it does

- **Geometry** — length, width, depth, volume, floor slope and roughness, wall angles, cross-sections and longitudinal profile.
- **Utilities** — detects buried pipes (cylinder fit) and reports diameter, cover, station and crossing angle.
- **QA** — configurable checks against depth, width, floor slope, pipe cover and shoring requirements; each check produces a PASS / WARN / FAIL result.
- **Georeferencing** — places a local phone scan in a projected CRS from a few control points (CSV): 2D similarity fit with per-point residuals, leave-one-out check residuals and outlier detection; see [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md).
- **Exports** — self-contained HTML report, JSON, GeoJSON (WGS84 via pyproj), DXF R2000, CSV (sections, profile, utilities), classified LAS/LAZ/PLY.
- **REST API** — FastAPI, background analysis, binary point buffer for the viewer, all exports as downloads.
- **3D viewer** — three.js web viewer (offline, phone-width layout, keyboard accessible): trench outline and pipe overlays, snapping two-point measure tool, cross-section at any station, QA panel, drag-and-drop upload with progress, export downloads; see [docs/viewer.md](docs/viewer.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # or: uv pip install -e ".[dev]"

trenchtwin demo --out out/        # synthetic scene → all exports in out/
trenchtwin process scan.laz --out out/ --crs EPSG:25830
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
| `GET`  | `/api/limits` | Accepted upload formats and size cap (the viewer checks a file before sending it) |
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
| `report.html` | HTML | Self-contained printable inspection report |
| `analysis.json` | JSON | Full analysis (world + local coords) |
| `trench.geojson` | GeoJSON | Outline, centerline and utilities (WGS84 when CRS known) |
| `drawing.dxf` | DXF R2000 | Outline, centerline, utility circles |
| `sections.csv` | CSV | Cross-section geometry per station |
| `profile.csv` | CSV | Longitudinal profile |
| `utilities.csv` | CSV | Per-utility measurements |
| `classified.ply/las/laz` | Binary | Input cloud with per-point semantic labels |

## Accuracy benchmark

```bash
python -m trenchtwin.bench --markdown docs/BENCHMARK.md
```

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for current numbers on synthetic scenes.
The [OpenTrench3D comparison](docs/OPENTRENCH3D.md) evaluates utility labels on annotated
photogrammetry scans and includes a reproducible CPU segmentation baseline.

The geometry uses a straight trench axis. A QA warning flags bends when both walls provide enough
evidence. For a supported elbow, the engine can fit visible pipes on individual straight runs and
marks that search as partial. Dimensions for curved trenches are approximate. Accuracy against
independent field measurements has yet to be established.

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
