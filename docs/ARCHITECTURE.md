# Architecture

This document describes how TrenchTwin is put together: the modules and what flows between them, the
coordinate conventions, what the detection and measurement algorithms actually do, and where to
extend the code. The binding public API of every module is in [CONTRACT.md](CONTRACT.md); this
document explains the reasoning and the behaviour behind it. Where a statement describes a constant
or a threshold, the source file is the authority; constants are named at the top of each module.

## 1. Overview

TrenchTwin is a linear pipeline over a point cloud. Each stage is a pure function over the shared
types in `src/trenchtwin/models.py`; there is no global state and no hidden I/O in the library
modules (only `cli.py` prints, only `api.py` holds server state).

```mermaid
flowchart TD
    subgraph sg_in["Input"]
        F["file: .ply .las .laz .xyz .txt .csv .obj"] --> IO["io.load_cloud"]
        SYN["synthetic.generate_trench / default_scene"] --> PC
        IO --> PC["PointCloud"]
    end
    subgraph sg_core["Pipeline (pipeline.process)"]
        PC --> CL["io.clean_cloud"]
        CL --> TR["trench.detect_trench"]
        TR --> PI["pipes.detect_pipes"]
        PI --> ME["measure.compute_measurements"]
        ME --> QA["qa.run_qa"]
        QA --> RES["TwinResult"]
    end
    subgraph sg_out["Outputs"]
        RES --> DXF["export.export_dxf"]
        RES --> GJ["export.export_geojson"]
        RES --> VB["export.export_viewer_bundle"]
        RES --> PDF["report.build_pdf"]
        VB --> VW["viewer/index.html"]
    end
    CLI["cli.py (trenchtwin)"] --> IO
    CLI --> sg_core
    API["api.py (FastAPI)"] --> IO
    API --> sg_core
```

## 2. Modules

| Module | Responsibility | Key public names |
|---|---|---|
| `models.py` | Frozen shared types. `PointCloud`, `Pipe`, `Trench`, `TwinResult` are dataclasses; `Measurements`, `QAIssue`, `QAReport` are pydantic models | |
| `synthetic.py` | Ground-truth scenes as a phone would scan them (ground, walls, floor, upper half of pipes), with noise, outliers, yaw, tilt and a seeded translation | `generate_trench`, `generate_trench_labeled`, `default_scene`, `to_trench_frame` |
| `io.py` | Read and write point clouds, voxel downsampling and statistical outlier removal | `load_cloud`, `save_ply`, `clean_cloud`, `SUPPORTED_EXTENSIONS` |
| `trench.py` | Ground plane, trench footprint, floor, centre line and the interior mask | `detect_trench` |
| `pipes.py` | Pipe cylinders inside the trench | `detect_pipes` |
| `measure.py` | Depth statistics and excavated volume by grid integration | `compute_measurements` |
| `qa.py` | Rule-based checks producing issues with code, severity, value and limit | `QARules`, `run_qa` |
| `export.py` | DXF, GeoJSON and the viewer bundle | `export_dxf`, `export_geojson`, `export_viewer_bundle` |
| `report.py` | PDF report built with reportlab | `build_pdf` |
| `pipeline.py` | Glue: clean, detect, measure, check | `process` |
| `api.py` | FastAPI service around `process` and the exporters | `app` |
| `cli.py` | `trenchtwin demo / process / serve / benchmark` | `app`, `write_outputs` |
| `viewer/index.html` | Single-file three.js viewer for `viewer_data.json` | |
| `benchmarks/run_benchmark.py` | Runs `process` over a grid of synthetic scenes and writes `docs/BENCHMARK.md` | |

Dependencies point one way: `models` is imported by everything, the processing modules (`trench`,
`pipes`, `measure`, `qa`) import only `models`, `pipeline` is the only place that wires stages
together, exporters and the report consume a finished `TwinResult`, and the CLI and API sit on top.
No processing module imports an exporter.

## 3. Data flow

1. **Load.** `load_cloud` returns a `PointCloud`: `points` as `(N, 3)` float64 and optional `colors`
   as `(N, 3)` uint8. Non-finite points are dropped; an empty file raises `ValueError`.
2. **Clean.** `clean_cloud` replaces all points in a 1 cm voxel by their centroid, then removes
   points whose mean distance to their 16 nearest neighbours is more than 2 standard deviations above
   the cloud-wide mean (scipy `cKDTree`). `process(..., clean=False)` skips this. Everything after
   this step works on the **cleaned** cloud, and that cloud is what `TwinResult.cloud` holds, so
   `trench.mask` always has one entry per point of `result.cloud`.
3. **Detect trench.** Returns a `Trench` (section 5).
4. **Detect pipes.** Uses the cloud and the trench mask; returns `list[Pipe]` sorted by lateral
   offset (section 6).
5. **Measure.** `compute_measurements` reads cloud, trench and pipes and returns `Measurements`
   (section 7).
6. **QA.** `run_qa(trench, pipes, rules, cloud=work)` returns a `QAReport` (section 8).
7. **Result.** `TwinResult` bundles all of it. `meta` holds scalar bookkeeping: `n_points_input`,
   `n_points_used`, `cleaned`, `seed`, `elapsed_s`, `trenchtwin_version`.
8. **Export.** Exporters take the `TwinResult` and nothing else. The CLI writes `twin.dxf`,
   `twin.geojson`, `report.pdf`, `viewer_data.json` and `scene.ply`; the API generates the same
   deliverables per job and stores their paths.

`process` raises `ValueError` for an empty or malformed cloud or when no trench is found. The
randomised stages (the RANSAC steps) take the same `seed`, so a given input and seed always produce
the same result.

## 4. Coordinate conventions

- **Units are metres, z is up.** The code assumes the input is already in metres; there is no unit or
  scale detection. Metric scale is the responsibility of the scanning app.
- **The frame is local and arbitrary.** The trench axis can have any yaw in the XY plane, the ground
  can be tilted, and the cloud can sit at large offsets (the synthetic generator applies a seeded
  translation including z, and `trench.py` is tested on UTM-sized offsets). No module may assume the
  trench runs along +x.
- **Trench-aligned frame.** Modules that need one derive it from the trench itself: `u` along the
  axis, `v` lateral with `v` = `u` rotated +90 degrees (counter-clockwise seen from above, "left of
  travel"), z up. `synthetic.to_trench_frame` expresses points in the generator's trench frame, with z
  relative to the ground height at the trench centre. The direction of `u` is arbitrary; the centre
  line returned by `detect_trench` is oriented to have a non-negative x component. `qa.CLEARANCE`
  names "left" and "right" relative to the direction of the centre line (first to last point).
- **Heights.** `ground_z` is the fitted ground height at the trench centre (the ground plane may be
  tilted, so the depth at the rim varies). `floor_z` is the floor height at the trench centre.
  `depth = ground_z - floor_z`.
- **Pipes.** `Pipe.axis_point` is a point on the axis, `direction` a unit vector, `start` and `end`
  the axis end points; all in the cloud's frame. In the GeoJSON and viewer outputs a pipe's *depth* is
  the axis midpoint below ground and its *cover* is the crown below ground (depth minus radius). The
  `MIN_COVER` QA check is slightly more conservative for a sloping pipe: it uses the higher end,
  `cover = ground_z - (max(start.z, end.z) + radius)`.
- **Numerical precision.** `trench.py` subtracts the median of the cloud before any computation and
  shifts the results back at the end, so UTM-like coordinates (for example x = 500000, y = 5400000)
  do not cost float64 precision in the fits.
- **Manual map placement is export-only.** Results stay in the scan's local frame. DXF and GeoJSON
  can apply a caller-supplied XY rotation and translation, using
  `map_xy = origin + R(rotation_deg) @ local_xy`; the angle is counter-clockwise. The CRS label is
  supplied, not inferred or validated against survey control. The exporters do not reproject,
  rescale, or transform heights (see [GEOREFERENCING.md](GEOREFERENCING.md)).

## 5. Trench detection (`trench.py`)

`detect_trench(cloud, ground_percentile=40.0, seed=0)` works in this order. Constants are at the top
of the file.

1. **Ground plane.** Candidates are the points above the `ground_percentile`-th percentile of z. A
   RANSAC (300 hypotheses scored on up to 8000 points, 3 cm inlier threshold) looks for
   near-horizontal planes (normal within 35 degrees of vertical). Among the dominant hypotheses (at
   least half the best inlier count) the **highest** one at the cloud's median position wins, so a
   large trench floor can never be mistaken for the ground. The plane is then refined by iterated
   least squares on the inliers, and the ground noise sigma is estimated from the residual MAD.
2. **Depressed region.** Points deeper than about five sigma below the plane (clipped to 4 to 15 cm)
   are rasterised on a 2-D grid whose cell size is derived from the measured ground point density
   (about 12 ground points per cell, 5 to 50 cm). Cells with at least 3 depressed points are labelled
   by connected components (8-neighbourhood); the **largest** blob with at least 0.25 m2 is the
   trench candidate, holes are filled. The principal axis (PCA) of the blob's cell centres is the
   initial trench axis, for any yaw.
3. **Floor level.** From the z values of the depressed points in the blob: the lowest dense layer of
   the histogram (the first bin from below that reaches 35 percent of the tallest bin, and at least 8
   points), refined by a median mean-shift to its mode. Sparse points below the floor, such as
   outliers, are skipped. A depression shallower than 10 cm is rejected.
4. **Wall-based refinement.** Points at 30 to 70 percent of the local depth are wall points. In four
   passes with shrinking search windows, a robust line (trimmed least squares) is fitted through the
   wall points on each side. The mean of the two slopes corrects the axis angle, their separation (times
   the cosine of the correction) is the **width**, and the median of the points near each end wall
   gives the **length** (if an end wall has too few points, the extent of the blob is kept).
5. **Final ground and floor.** The ground plane is refitted on a ring 0.15 to 4 m outside the
   footprint rim and evaluated at the trench centre (`ground_z`). The floor is estimated in 0.5 m
   slices along the axis (slices with at least 40 points, same histogram method); a robust line
   through the slice levels gives `floor_z` at the centre and the floor slope (accepted when its
   magnitude is below 30 percent and at least three slices span more than half the length; otherwise
   the median level is used with zero slope).
6. **Centre line and mask.** The centre line is sampled about every 0.1 m along the axis at floor
   level, following the fitted floor slope. The mask selects points inside the footprint (inset by
   the wall noise, so the walls are excluded), below the ground and not below the floor: that is the
   floor, the pipes and anything lying between them.

Errors (`ValueError`): fewer than 200 finite points, no ground plane, nothing below the ground, no
sizeable depression, a depression shallower than 10 cm, or a degenerate footprint.

Scope and assumptions: one trench per cloud (the largest depression), a roughly rectangular
footprint with parallel walls, and enough surrounding ground in the scan for the ring fit (if the
ring holds fewer than 200 points the first plane is kept). For a trench with sloped walls the width is
measured on wall points between 30 and 70 percent of the local depth, so it is a mid-depth width.

## 6. Pipe detection (`pipes.py`)

`detect_pipes(cloud, trench, min_inliers=150, radius_range=(0.02, 0.3), max_pipes=6, seed=0)` looks at
the trench *along its axis*: a straight cylinder parallel to the axis then shows up as a circle in the
cross-section.

1. **Frame.** The axis is the 3-D direction of `trench.centre_line` (so a sloping floor and any yaw
   are handled). `u` runs along it, `v` is the horizontal lateral coordinate (left of the axis) and
   `w` is perpendicular to both, i.e. the height above the floor plane `w = 0`. Coordinates are
   recentred on the centre line.
2. **Candidates.** Points of `trench.mask` that stand clearly above the floor: the floor layer is
   re-estimated from the points (its offset and noise sigma, from the points within 3 cm of the
   floor), and the cut lies 3 sigma above it, clipped to 1.2 to 2.5 cm.
3. **Blobs.** The candidate points are binned in the `(v, w)` plane (2 cm cells; a cell needs at
   least 2 points, and a single empty cell between occupied ones is bridged). Separate pipes form
   separate blobs, and each blob is searched on its own, biggest first, so a large circle through the
   tops of several neighbouring pipes cannot outscore the real ones.
4. **One circle at a time, per blob.** RANSAC over 3-point circles in the `(v, w)` plane (2000
   hypotheses scored on up to 4000 points with an MSAC score; the hypothesis radius must lie within
   0.7 to 1.3 times `radius_range`), followed by an iterated, gated geometric least-squares fit
   (Levenberg-Marquardt) with a shrinking inlier gate. The fit also estimates a small drift of the
   pipe relative to the axis (`dv/du`, `dw/du`), limited to 5 degrees, when the inliers span more than
   0.5 m along the axis. After a pipe is accepted, the points close to its circle (a band of a few
   sigma) are removed from the blob and the search repeats.
   **Acceptance:** a circle becomes a pipe only if it has at least `min_inliers` inliers, a radius
   within `radius_range` (plus or minus 10 percent), a centre no further than half the trench
   width (plus 5 cm) from the axis, a lowest point not below the floor (beyond a small slack), enough
   angular coverage (at least 4 of 12 angular bins occupied, so a short arc through floor noise is
   rejected) and enough coverage along the axis (at least a quarter of the trench length, with at
   least 60 percent of 8 axial bins occupied). The first rejected candidate ends the search in its
   blob; the whole search stops at `max_pipes`.
5. **Extent.** `start` and `end` are the 0.1 and 99.9 percentiles of the inlier positions along the
   axis; an end within max(15 cm, 2 percent of the length) of the trench end is snapped to it (the
   mask is inset from the walls, and a pipe cannot be seen through a wall). `axis_point` is the
   midpoint, `n_inliers` and `rms_error` describe the circle fit.
6. **Order.** Pipes are sorted by the lateral offset of the axis midpoint, using the lateral direction
   `cross(z, direction)`. `direction` follows the centre line from start to end, so its sign is a
   convention.

Because a phone only sees the upper side of a pipe, the circle is fitted to an arc. Diameter and
position therefore depend on how much of the arc is visible; a pipe hidden by another pipe or by
bedding is not found or is fitted poorly. Only straight pipes that run (nearly) along the trench
axis and span at least a quarter of its length are found; bends, branches and short stubs are not.

## 7. Measurements (`measure.py`)

`compute_measurements(cloud, trench, pipes)` reports the length and mean width of the `Trench` and
integrates depth and volume from the points in `trench.mask`:

1. The surrounding ground is a plane whose height at the trench centre is `trench.ground_z`; only its
   slope is estimated, from points outside the trench (deterministic RANSAC and least squares).
2. The interior points are rasterised on a grid aligned with the trench axis (cell size chosen for
   about 8 points per cell, 4 to 20 cm). Points on the detected pipes are removed first, then each
   cell holds the **median** of `ground(x, y) - z`. Cells whose depth spread is implausibly large
   (points sampled on a vertical wall) are dropped together with their neighbours, and missing cells
   are filled from the nearest valid cell.
3. `mean_depth_m` is the weighted mean over the footprint (boundary cells count 0.75), `max_depth_m`
   the 99th percentile of the cell depths (robust against single outliers).
4. `volume_m3 = mean depth x footprint area`. The area is `length x width`, unless that disagrees
   strongly with the rasterised footprint (ratio outside 0.7 to 1.4), in which case the raster area
   is used.

The volume is the **gross excavated volume**: pipes lie inside the void and are not subtracted.

## 8. QA (`qa.py`)

`QARules` is a pydantic model (extra fields are forbidden, all lengths in metres):

| Code | Severity | Check | Rule (default) |
|---|---|---|---|
| `MIN_COVER` | error | `ground_z - (max(start.z, end.z) + radius)` per pipe | `min_cover_m` (0.6) |
| `PIPE_SEPARATION` | error | Distance between the axis segments of two pipes minus both radii; pairs whose axial ranges overlap by less than 1 cm are treated as one run and skipped | `min_pipe_separation_m` (0.1) |
| `MIN_DEPTH` | error | `trench.depth` (or `ground_z - floor_z`) | `min_depth_m` (0.3) |
| `FLOOR_SLOPE` | warning | Least-squares slope of the centre line, in percent | `max_floor_slope_pct` (2.0) |
| `LOW_DENSITY` | warning | Points in `trench.mask` divided by `length x width`; skipped without a cloud | `min_point_density_pts_m2` (200) |
| `CLEARANCE` | warning | Clear width between the outermost pipe surface on each side and the trench wall | `min_width_over_pipe_m` (0.1) |
| `NO_PIPES` | warning | No pipe detected; the three pipe checks are skipped | none |

`run_qa` sorts issues errors first, then warnings, then infos, and `QAReport.passed` is true when no
issue has severity `error`. A value exactly at its limit (within 1e-9) is not flagged, and a NaN
value counts as failing. The messages state the measured value and the limit.

## 9. Outputs

- **DXF** (`export_dxf`): ezdxf, R2018, metres. Plan view in the local frame by default with layers
  `TRENCH_OUTLINE`, `PIPE_AXIS`, `PIPE_OUTLINE`, `DIMENSIONS`, `TEXT`; a `CROSS_SECTION` block is
  inserted to the right of the plan view; a measurement and QA summary is written as text below it.
  The trench rectangle is rebuilt from the centre line, length and width, so any yaw is handled.
  When a manual map transform is supplied, all modelspace entities receive the same XY rotation and
  translation; the CRS appears only as a text label, not a machine-readable coordinate system.
- **GeoJSON** (`export_geojson(result, path, origin=(0, 0), crs="EPSG:25832", rotation_deg=0)`):
  a trench polygon (closed, counter-clockwise) and one LineString per pipe. Local x and y are
  rotated and translated to map XY. The caller-supplied CRS is recorded as a legacy named-CRS member
  and in `metadata`, along with the transform; there is no reprojection. Pipe properties are `diameter_mm`,
  `depth_m` (axis midpoint below ground), `cover_m` (crown below ground), `length_m`, `n_inliers`,
  `rms_error_m`.
- **Viewer bundle** (`export_viewer_bundle`): `viewer_data.json`, schema version 1, documented in the
  module docstring: deterministic sub-sample of at most `max_points` (250,000) points rounded to 1
  mm, trench outline and floor outline rings, centre line, pipes, measurements, QA and scalar `meta`.
  Coordinates stay in the local frame; the viewer subtracts the bounds centre before building
  float32 buffers.
- **PDF** (`build_pdf`): reportlab (platypus and `reportlab.graphics`, no matplotlib). Verdict banner,
  measurements, QA table coloured by severity, pipe table, plan view and cross-section drawn in a
  frame derived from the result.
- **Viewer** (`viewer/index.html`): one static file, three.js 0.160.0 loaded from public CDNs via an
  import map. It loads `viewer_data.json` from the same directory, from `?data=URL`, from the
  **Open...** button or by drag and drop. It has orbit controls, layer toggles, a QA panel and a
  two-click distance tool that snaps to the nearest point.

## 10. Extension points

### New input format

1. In `io.py`, add a reader `_read_xxx(path) -> (points, colors | None)` that raises `ValueError` with
   a clear message on corrupt or empty input.
2. Add the extension to `SUPPORTED_EXTENSIONS` and a branch in `load_cloud`.
3. Keep `api.ALLOWED_EXTENSIONS` in sync: it is a separate literal set in `api.py` today, not derived
   from `SUPPORTED_EXTENSIONS`.
4. Add a round-trip test in `tests/test_io.py` that writes a synthetic cloud in the new format.

Heavy or optional parsers (for example E57) should be an optional dependency imported inside the
reader, as `plyfile` and `laspy` are, with an install hint in the error message.

### New QA rule

1. Add a field with a default and a `Field` constraint to `QARules`.
2. Write `_check_xxx(trench, pipes, rules) -> list[QAIssue]` in `qa.py` and call it from `run_qa`.
   Use `_below` / `_above` for comparisons so equality at the limit and NaN behave consistently.
3. Choose a stable upper-case `code`, set `value` and `limit`, and add the code to the table in the
   module docstring and in the README.
4. Add tests to `tests/test_qa.py` for pass, fail, boundary and a rotated trench.

Nothing else needs to change: the PDF, the DXF summary, the GeoJSON `qa_issue_codes` and the viewer's
QA panel consume the generic `QAIssue` list. Rules that need data not yet in `Trench` or `Pipe` need
a change to `models.py`, which is frozen and has to be agreed first (see CONTRIBUTING).

### Georeferencing

Results are in the scan's local frame. DXF and GeoJSON support only a **manual, rigid XY placement**
whose origin, rotation and target CRS label must be derived externally from survey control. This is
documented with a reproducible example in [GEOREFERENCING.md](GEOREFERENCING.md). A complete
georeferencing step still needs to:

1. Estimate and validate the transform from measured control points or a GNSS fix; the current
   export options do not estimate it or check residuals. Handle any source or target CRS and scale.
2. Apply it to everything geometric in the `TwinResult`: `cloud.points`, `trench.centre_line`,
   `trench.ground_z` and `floor_z`, and the pipes' `axis_point`, `direction`, `start` and `end`
   (the trench mask is unaffected).
3. Reproject with a library such as `pyproj` (not a dependency today) when source and target CRS
   differ. For standard RFC 7946 GeoJSON, convert to WGS84 longitude/latitude and omit the legacy
   named-CRS member.

The two-step approach keeps detection in a well-conditioned local frame and makes the transform an
explicit, testable input.

### Other extension points

- **New detector or measurement.** Any stage can be replaced as long as it honours the signatures in
  [CONTRACT.md](CONTRACT.md); `pipeline.process` is the only place that wires stages together.
- **New output.** Write a function `export_xxx(result, path)` in `export.py` that consumes only the
  `TwinResult`, and add it to `cli.write_outputs` and the API's deliverables.
- **Viewer layers.** The bundle is versioned (`"version": 1`); add fields rather than changing
  existing ones and keep the viewer tolerant of missing optional fields.

## 11. Testing and reproducibility

- One test file per module, `tests/test_<module>.py`, each fast and built on synthetic scenes with
  known truth (depth, width, volume, pipe radius and position), at several yaws and tilts.
- Randomness is always seeded through `np.random.default_rng(seed)`.
- CI runs `ruff check` and `pytest` on Python 3.10, 3.11 and 3.12, then builds the Docker image and
  smoke-tests `GET /health`.
- The accuracy benchmark (`benchmarks/run_benchmark.py`) is the regression check for detection and
  measurement quality; re-run it when those modules change. Its results are in `docs/BENCHMARK.md`
  (raw per-scene records in `benchmarks/results.json`).
