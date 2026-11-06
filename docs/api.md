# TrenchTwin HTTP API

Base path: `/api`. JSON everywhere unless stated. Interactive docs: `/api/docs` (OpenAPI at
`/api/openapi.json`). The web viewer is served at `/`.

Errors use one shape with a human-readable message that the viewer shows verbatim:

```json
{ "error": { "code": "scan_not_found", "message": "Scan 7f3a… does not exist." } }
```

| HTTP | `code` examples |
| ---- | --------------- |
| 400 | `invalid_config`, `invalid_crs`, `bad_request` |
| 404 | `scan_not_found`, `export_not_found` |
| 409 | `scan_not_ready` (export/points requested before analysis finished) |
| 413 | `upload_too_large`, `invalid_control_points` (control-point file over 64 KB) |
| 415 | `unsupported_format` |
| 422 | `analysis_failed` (from `AnalysisError`), `unreadable_cloud` (from `CloudFormatError`; the message is the reader's, e.g. "The PLY file is truncated: …", never a path), `ambiguous_scan` (the file was read, but its geometry does not show its up axis or its units, or the units given make it a size no trench scan has; `error.field` names the form field to set, `up_axis` or `units`, and nothing is stored), `invalid_control_points` (control points that cannot be parsed or fitted, or a tolerance that is not a positive number or comes without control points; the message names the row and column or the geometric problem) |

## Scan lifecycle

`status` is one of `queued` → `processing` → `done` | `failed`. Uploads return immediately
(`202`) and the analysis runs in a background worker; clients poll `GET /api/scans/{id}` (the
viewer polls every 500 ms) until `done` or `failed` (`error` holds the message).

### Scan summary object

```json
{
  "id": "7f3a2c1b9e",
  "name": "Calle Mayor 12 – trench A",
  "filename": "scan.laz",
  "created_at": "2026-10-28T09:12:44Z",
  "status": "done",
  "error": null,
  "n_points": 1843201,
  "crs": "EPSG:25830",
  "qa_status": "warn",
  "metrics": { "length_m": 20.0, "depth_mean_m": 1.5, "width_bottom_m": 1.2, "volume_m3": 36.0, "utilities": 2 }
}
```

`qa_status` and `metrics` are `null` until `status == "done"`.
Uploaded files also have an `input` member: how the file was read (see
[CAPTURE_GUIDE.md](CAPTURE_GUIDE.md)), e.g.
`{"up_axis": "+y", "up_vector": [0, 1, 0], "up_method": "geometry", "up_confidence": 0.97,
"units": "mm", "units_method": "geometry", "units_confidence": 1.0,
"settled": ["up_axis", "units"], "warnings": []}`. Methods are `explicit` (as given),
`geometry` (detected), `axis` (vertical axis detected, its sign taken as positive) or `crs`
(georeferenced files: z-up metres); when the geometry decides neither the axis nor a unit, the
upload is refused with `ambiguous_scan` instead. `settled` lists the settings not in doubt
(given, georeferenced, or detected with confidence ≥ 0.8). `warnings` name automatic choices
that may be wrong; they are copied into `analysis.warnings`. A scan whose size or result no
trench can have (10 km long, 1 mm deep) ends `failed` with an `error` that names the field to
set, unless that field is settled: a missing depth in a scan whose up axis and units are settled
is reported as a depth that could not be measured.
A scan uploaded with control points also has a `georef` member: the control-point fit, the
same object as `analysis.georef` (see [GEOREFERENCING.md](GEOREFERENCING.md)). Scans without
control points have no `georef` member in the summary and `"georef": null` in the analysis.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| GET | `/api/health` | `{"status": "ok", "version": "0.2.0"}` |
| GET | `/api/config/defaults` | Default `AnalysisConfig` as JSON (nested `qa`). |
| GET | `/api/scenarios` | Synthetic demo scenarios: `[{"id": "basic", "title": "...", "description": "..."}]` |
| POST | `/api/scans` | Multipart upload. Fields: `file` (required; `.xyz .txt .csv .pts .ply .las .laz .obj`), `name` (optional), `up_axis` (optional: `auto` (default, detected from the geometry), `x`, `y`, `z`, `-x`, `-y`, `-z`; `+x`, `+y`, `+z` as reported in `input.up_axis` are accepted, case is ignored), `units` (optional: `auto` (default), `m`, `cm`, `mm`; case is ignored), `crs` (optional, e.g. `EPSG:25830`; a file with a CRS is taken as z-up metres), `config` (optional JSON string, partial `AnalysisConfig`), `control_points` (optional CSV file or text, UTF-8, at most 64 KB: georeferences the cloud on upload, `crs` then labels the map coordinates; format in [GEOREFERENCING.md](GEOREFERENCING.md)), `georef_tolerance` and `georef_vertical_tolerance` (optional, with `control_points` only: residual tolerances in metres, defaults 0.05 and 0.10). → `202` scan summary. |
| POST | `/api/scans/demo` | JSON body `{"scenario": "basic", "name": null}` → `202` scan summary. |
| GET | `/api/scans` | Scan summaries, newest first. |
| GET | `/api/scans/{id}` | Scan summary plus `"analysis"` (output of `analysis_to_dict`, without labels) when done. World coordinates in it are map coordinates when the scan was georeferenced. |
| DELETE | `/api/scans/{id}` | `204`. |
| POST | `/api/scans/{id}/analyze` | Re-run analysis with a new partial config (JSON body, same shape as `config`); a georeference from the upload is kept. → `202` summary. |
| GET | `/api/scans/{id}/points` | Binary point buffer for the viewer (see below). Query: `max_points` (default 1 000 000, max 5 000 000). |
| GET | `/api/scans/{id}/section` | Cross-section at an arbitrary station. Query: `station` (m), `half_width` (m, default 0.05; currently accepted but not used by the handler). Returns the stored cross-section closest to `station` → `{"station", "points": [[offset, z], …], "ground_z", "floor_z", "top_width", "bottom_width", "depth", "utilities": [{"id", "offset", "z", "radius"}]}` in LOCAL coordinates (same as `CrossSection`), utilities with a station within 2 m of the requested one, with their circle centre in section coordinates. |
| GET | `/api/scans/{id}/exports/{name}` | Downloads, `Content-Disposition: attachment` with a filename derived from the scan name. |

### Export names

| `name` | Content-Type | Content |
| ------ | ------------ | ------- |
| `report.html` | `text/html` | Self-contained HTML report (`render_html`). |
| `analysis.json` | `application/json` | `analysis_to_dict(include_labels=False)`. |
| `trench.geojson` | `application/geo+json` | `to_geojson`. |
| `drawing.dxf` | `application/dxf` | `to_dxf`. |
| `sections.csv`, `profile.csv`, `utilities.csv` | `text/csv` | CSV exports. |
| `classified.las`, `classified.laz`, `classified.ply` | `application/octet-stream` | Input cloud (world coordinates) with per-point labels. |

### Point buffer format (`GET /api/scans/{id}/points`)

`application/octet-stream`, little-endian, no padding:

```
offset 0      uint32   magic = 0x54545031 ("TTP1")
offset 4      uint32   N  (points in this buffer)
offset 8      uint32   flags: bit0 = has RGB, bit1 = has intensity
offset 12     uint32   reserved (0)
offset 16     float32  positions[N*3]   LOCAL coordinates (x, y, z), same frame as the analysis JSON
then          uint8    labels[N]        Label enum values
then          uint8    rgb[N*3]         if flags bit0
then          uint8    intensity[N]     if flags bit1 (normalised 0..255)
```

Response headers also carry `X-Point-Count` (N) and `X-Total-Points` (points in the scan).
When decimating, the server picks a deterministic, spatially uniform subset.

## Storage

Scans persist on disk under `TRENCHTWIN_DATA_DIR` (default `./data`):
`scans/<id>/meta.json`, `cloud.npz`, `labels.npy`, `analysis.json`, `source.<ext>`.
Writes are atomic (temp file + rename). `TRENCHTWIN_MAX_UPLOAD_MB` (default 2048) caps uploads.
