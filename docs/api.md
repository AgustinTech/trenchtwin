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
| 409 | `scan_not_ready` (export/points requested before analysis finished), `scan_busy` (analysis already in progress) |
| 413 | `upload_too_large`, `invalid_control_points` (control-point file over 64 KB) |
| 415 | `unsupported_format` |
| 422 | `analysis_failed` (from `AnalysisError`), `unreadable_cloud` (from `CloudFormatError`; the message is the reader's, e.g. "The PLY file is truncated: …", never a path), `ambiguous_scan` (the file was read, but its geometry does not show its up axis or its units, or the units given make it a size no trench scan has; `error.field` names the form field to set, `up_axis` or `units`, and nothing is stored), `invalid_control_points` (control points that cannot be parsed or fitted, or a tolerance that is not a positive number or comes without control points; the message names the row and column or the geometric problem) |
| 429 | `analysis_busy` (job capacity reached), `scan_capacity` (scan store full) |
| 500 | `export_failed` (an export could not be rendered; details go to the server log only) |

## Scan lifecycle

`status` is `processing` → `done` | `failed`. Older metadata can also contain `queued`. Uploads
return `202` after validation and atomic storage of the source and point cache. The analysis runs
in a background worker. Clients poll `GET /api/scans/{id}` (the viewer polls every 500 ms) until
`done` or `failed` (`error` holds the message).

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
  "metrics": {
    "length_m": 20.0, "depth_mean_m": 1.5, "depth_max_m": 1.64, "width_top_m": 1.2,
    "width_bottom_m": 1.2, "volume_m3": 36.0, "utilities": 2, "pipe_fitting_skipped": false,
    "qa_counts": { "pass": 11, "warn": 1, "fail": 0 }
  }
}
```

`qa_status` and `metrics` are `null` until `status == "done"`. `metrics` repeats the headline
figures of the analysis so a scan list can show them without loading every analysis:

| Field | Meaning |
| ----- | ------- |
| `length_m` | Trench length along its axis (`geometry.length`) |
| `depth_mean_m`, `depth_max_m` | Mean and maximum depth, ground to floor (`geometry.depth_mean`, `geometry.depth_max`) |
| `width_top_m`, `width_bottom_m` | Mean width at the top and at the floor (`geometry.width_top`, `geometry.width_bottom`) |
| `volume_m3` | Excavated volume (`geometry.volume`) |
| `utilities` | Number of detected pipes |
| `pipe_fitting_skipped` | Boolean indicating that footprint evidence prevented a pipe search. A zero count in that case means the search was skipped. Optional in previously saved scans. |
| `qa_counts` | Number of QA checks per status (`pass`, `warn`, `fail`); they add up to `len(analysis.qa)` |

Scans analysed by an older version lack `depth_max_m`, `width_top_m` and `qa_counts` until they
are analysed again; clients should treat them as optional.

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
| GET | `/api/limits` | Upload constraints for client-side validation: `{"formats": [".xyz", …, ".obj"], "max_upload_mb": 2048}` (`formats` is `trenchtwin.io.READ_SUFFIXES`). |
| GET | `/api/config/defaults` | Default `AnalysisConfig` as JSON (nested `qa`). |
| GET | `/api/scenarios` | Synthetic demo scenarios: `[{"id": "basic", "title": "...", "description": "..."}]` |
| POST | `/api/scans` | Multipart upload. Fields: `file` (required; `.xyz .txt .csv .pts .ply .las .laz .obj`), `name` (optional), `up_axis` (optional: `auto` (default, detected from the geometry), `x`, `y`, `z`, `-x`, `-y`, `-z`; `+x`, `+y`, `+z` as reported in `input.up_axis` are accepted, case is ignored), `units` (optional: `auto` (default), `m`, `cm`, `mm`; case is ignored), `crs` (optional, e.g. `EPSG:25830`; a file with a CRS is taken as z-up metres), `config` (optional JSON string, partial `AnalysisConfig`), `control_points` (optional CSV file or text, UTF-8, at most 64 KB: georeferences the cloud on upload, `crs` then labels the map coordinates; format in [GEOREFERENCING.md](GEOREFERENCING.md)), `georef_tolerance` and `georef_vertical_tolerance` (optional, with `control_points` only: residual tolerances in metres, defaults 0.05 and 0.10). → `202` scan summary. |
| POST | `/api/scans/demo` | JSON body `{"scenario": "basic", "name": null}` → `202` scan summary. |
| GET | `/api/scans` | Scan summaries, newest first. |
| GET | `/api/scans/{id}` | Scan summary plus `"analysis"` (output of `analysis_to_dict`, without labels) when done. World coordinates in it are map coordinates when the scan was georeferenced. |
| DELETE | `/api/scans/{id}` | `204`. |
| POST | `/api/scans/{id}/analyze` | Re-run analysis with a new partial config (JSON body, same shape as `config`); a georeference from the upload is kept. → `202` summary. |
| GET | `/api/scans/{id}/points` | Binary point buffer for the viewer (see below). Query: `max_points` (default 1 000 000, max 5 000 000). |
| GET | `/api/scans/{id}/surface.ply` | Optional colourised triangular mesh in the same local metres as the point buffer. Completed scan details include `has_surface`. Returns 404 if the mesh is unavailable. |
| GET | `/api/scans/{id}/section` | Cross-section at an arbitrary station. Query: `station` (m), `half_width` (m, default 0.05; currently accepted but not used by the handler). Returns the stored cross-section closest to `station` → `{"station", "points": [[offset, z], …], "ground_z", "floor_z", "top_width", "bottom_width", "depth", "utilities": [{"id", "offset", "z", "radius"}]}` in LOCAL coordinates (same as `CrossSection`), utilities with a station within 2 m of the requested one, with their circle centre in section coordinates. |
| GET | `/api/scans/{id}/exports/{name}` | Downloads, `Content-Disposition: attachment` with a filename derived from the scan name. The reports and the drawing are titled with the scan name without a point-cloud file suffix (`Graben A.ply` → `Graben A`, as `trenchtwin process` names them). Rendered in the server's thread pool, not on the event loop. |

In a completed analysis, `utilities[].cover` is the vertical distance in metres between the pipe
crown and the fitted ground plane at the reported pipe axis point. The cover QA check uses that
same point measurement. Re-run analysis to apply this calculation to an existing scan.

The geometry and pipe fits use a single straight trench axis. The optional `geometry.straight_axis`
QA warning reports shared lateral deviation of both walls from their respective chords. It is
emitted when the deviation exceeds 0.10 m at two or more sampled interior stations with usable
wall evidence. Its absence does not certify straightness, especially if either wall is occluded.
When present, treat the dimensions and fitted utilities as approximate.

Stronger conflicts with the straight footprint produce a `geometry.footprint` failure. Where a
two-run alignment and individual cylinders have sufficient support, the analysis returns those
visible pipe runs and a `utilities.partial` warning. Geometry and station coordinates still use
the approximate global frame. Unreported runs require review. With no supported local fits,
`utilities` is empty, `metrics.pipe_fitting_skipped` is true, and `utilities.detected` has a null
value instead of a measured count. Re-analyse an existing scan to apply this check.

A `geometry.open_top` failure means points cover more than half of the trench opening at ground
level (a ceiling, lid or plate): the scan does not show an open trench, for example a room scanned
indoors. Its value is the covered share of the opening in percent. No pipes are searched then:
`utilities` is empty, `metrics.pipe_fitting_skipped` is true and `utilities.detected` has a null
value.

For sparsely labelled floors, analysis can recover a single step between two stable levels when
both sides of the trench support the observed heights. The recovered points are labelled as floor
and inform the profile and sections. `geometry.floor_coverage` counts observed stations only.
Depth near the transition is approximate at the profile's sampling resolution.

`analysis.geometry.profile.floor_observed` contains one boolean per profile station. A true value
means floor points contributed to the station before interpolation. A false value marks missing
direct floor support even if the profile contains an estimated elevation. The field is omitted for
older stored analyses. When the footprint QA fails, the stations and their locations are approximate.

GeoJSON includes the pipe fitting state and the inlier count and fit residual of each utility.
DXF exports with a failed footprint check open their title block with the review note
"APPROXIMATE FOOTPRINT - REVIEW BEFORE USE".

### Export names

| `name` | Content-Type | Content |
| ------ | ------------ | ------- |
| `report.pdf` | `application/pdf` | A4 as-built report (`render_pdf`), titled with the scan name. |
| `report.html` | `text/html` | Self-contained HTML report (`render_html`). |
| `analysis.json` | `application/json` | `analysis_to_dict(include_labels=False)`. |
| `trench.geojson` | `application/geo+json` | `to_geojson`. |
| `drawing.dxf` | `application/dxf` | `to_dxf`: DXF R2018 as-built drawing (metres, world coordinates), titled with the scan name. |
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

New analyses label points as utilities only near the fitted cylindrical surface and within the
estimated extent of each run. That label can also apply to input points omitted from the fitting
sample. Straight fits with radial RMS error above 20 mm are discarded. This is a fit-quality
threshold. Detection completeness and surveyed accuracy require independent checks. Stored scans
keep their existing labels until reanalysed.

## Storage

Scans persist on disk under `TRENCHTWIN_DATA_DIR` (default `./data`):
`scans/<id>/meta.json`, `cloud.npz`, `labels.npy`, `analysis.json`, `source.<ext>`.
The file limit `TRENCHTWIN_MAX_UPLOAD_MB` (default 2048 MiB) is enforced during multipart
reception. The request also has a bounded allowance for its envelope and metadata. The API closes
upload spools and discards the staging directory when validation fails. The NPZ cache uses
lossless ZIP compression, and existing caches can still be read.

`trenchtwin serve --segmentation-weights MODEL` (or `TRENCHTWIN_SEGMENTATION_WEIGHTS`) runs every
analysis with the optional learned utility segmentation ([OPENTRENCH3D.md](OPENTRENCH3D.md)).
The model is a server setting: a request config that sets `segmentation_weights` is rejected
with `400 invalid_config` (null, as in `/api/config/defaults`, is accepted).

Use one API process per data directory. `TRENCHTWIN_MAX_PENDING_JOBS` (default 4) bounds admitted
uploads and analyses. `TRENCHTWIN_MAX_SCANS` (default 128) bounds stored scans without automatic
eviction. A busy job pool or full store returns `429`. Retry busy jobs later and remove a stored
scan to free capacity. A restart can interrupt an analysis. Re-submit it with `POST /api/scans/{id}/analyze`.
