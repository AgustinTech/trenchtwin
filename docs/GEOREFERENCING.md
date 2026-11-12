# Georeferencing with control points

A smartphone LiDAR scan lives in a local frame: metric and gravity-aligned (z up), but with an
arbitrary heading and origin. `trenchtwin process --control-points` places it in a projected
coordinate reference system (CRS) from a few marks measured both in the scan and on the ground
(RTK GNSS or a total station). After that, every world-coordinate output is in map coordinates:
`analysis.json`, the DXF drawing, the GeoJSON (in WGS84), the classified clouds and the report.

The local `x, y, z` of the control points are in TrenchTwin's frame: z up and metres, after the
scan's up axis and units were detected or set (`--up-axis`, `--units`). For a y-up ARKit export
that is `(x, -z, y)` of the app's coordinates. With control points, `--crs` names the map
coordinates only, so the scan itself is still read as a local phone scan.

Every number of the worked example below is produced by the code and checked by
`tests/test_georef_integration.py::test_georeferencing_doc_example_is_reproduced_exactly`; the
other figures (precision, residual statistics, invariance, limits) are checked by the tests in
`tests/test_georef.py` and `tests/test_georef_integration.py`.

## The model

For a local point `(x, y, z)` the map position is

```text
E = E0 + s · (cos θ · x − sin θ · y)
N = N0 + s · (sin θ · x + cos θ · y)
H = H0 + s · z
```

- `θ` (rotation) is the angle of the local +x axis, counter-clockwise from grid east.
- `(E0, N0, H0)` is the map position of the local origin `(0, 0, 0)`; it lies wherever the
  scanning app put its origin, often outside the site, so it is not a measure of accuracy.
- `s` (scale) is fixed at 1 by default: phone scans are metric, and with a handful of closely
  spaced points a free scale mostly absorbs noise. `--fit-scale` estimates it (then the analysis
  measures in grid units). The UTM grid scale factor is 0.9996 on the central meridian and grows
  towards the zone edges (about 1.0002 at 49° N, 1.001 at the equator), so on the grid a 10 m
  trench is 4 mm shorter to 10 mm longer than on the ground. It is not applied: with `s = 1` the
  analysis keeps measuring ground lengths, at the price of a placement error that grows with the
  distance from the control points (−0.38 mm per metre at the example site below, well below
  the control-point residuals).
- Only a rotation about z is modelled because phone scans are levelled by the device's IMU.

`θ`, `E0`, `N0` (and `s`) are the least-squares fit of Umeyama (1991) restricted to proper
rotations, so a mirrored data set such as swapped E/N columns shows up as large residuals instead
of a silently flipped model. `H0` is the mean height difference over the points that have a height
in both frames. All sums are formed relative to the first control point, so the seven-digit UTM
coordinates never enter a product: a noise-free transform is recovered to float64 precision
(rotation and scale to 1e-9, translation to two units in the last place of the coordinate).

The cloud is transformed *before* the analysis, so every output is in map coordinates without a
second code path. What that does to the measurements is tested on all benchmark scenes
(`python -m trenchtwin.bench`), each analysed locally and after georeferencing:

- A **translation** to UTM magnitudes changes nothing: the cloud keeps small local coordinates
  relative to a precision offset, so labels and measurements are identical
  (`test_a_translation_to_utm_changes_nothing`, demo scene).
- A **rotation** changes the result as much as scanning with a different phone heading would,
  because the voxel grid of the downsampling is axis-aligned. Rotated by 37° and by 128.3°, no
  scene changes its length, widths, depths or pipe covers by more than 2 mm, its volume by more
  than 0.1 % or a pipe diameter by more than 1 mm, and every scene keeps its pipe count
  (`test_rotation_changes_measurements_no_more_than_a_new_heading`, marked slow).
  Noisy and sparse scans vary more with heading. In an evaluation harness outside this
  repository (35 scenes from an independent generator, each analysed locally and after
  georeferencing with five noisy control points under two random headings) every scene kept its
  pipe count, and the largest changes were 7.8 mm in a pipe diameter (20 mm scan noise), 3.3 mm
  in length (150 points/m²), 3.1 mm in maximum depth (20 mm noise), 2.1 mm in top width and
  1.1 % in volume (a 0.3 m wide trench whose volume the pipeline already misses by 64 %).
- The direction of the trench axis is whatever the analysis finds in the cloud's frame; it is not
  tied to the map. After georeferencing, stations can therefore run from the other end and
  utility ids can swap. Measurements are not affected.

## Control-point file

A CSV file with a header row. Columns, in any order (case-insensitive):

| Column | Alias | Meaning |
|---|---|---|
| `name` | `id`, `point` | Point name (optional; `P1`, `P2`, … otherwise). Must be unique. |
| `x`, `y` | | Local position in the scan, metres. |
| `z` | | Local height (optional). |
| `e`, `n` | `east`/`easting`, `north`/`northing` | Map position in the target CRS, metres. |
| `h` | `height`, `elevation` | Map height (optional, in whatever vertical datum you use). |

Separators `,`, `;` or tab; decimal point `.`; lines starting with `#` are comments. An empty `z`
or `h` cell means "height unknown": that point still fixes the plan position but not `H0`. Without
any height pair, elevations stay in the scan's local frame and the QA check
`georef.residual_vertical` says so. At most 100 points are accepted.

Local coordinates are those of the cloud as TrenchTwin reads it (z up). For z-up files (LAS/LAZ,
XYZ and most PLY) these are the file's own coordinates, so points picked in CloudCompare can be
used as they are. A y-up file (OBJ, PLY from some phone apps) is rotated to z-up on reading, so a
vertex `(x, y, z)` of the file is `(x, −z, y)` in TrenchTwin; pick control points in the
`classified.ply` that `trenchtwin process` writes, which is z-up.

## Worked example: ETRS89 / UTM zone 32N (EPSG:25832)

The demo scene (a 10 m trench with two pipes) is placed near Karlsruhe with the known transform
`θ = 128.30°`, `E0 = 456 912.400`, `N0 = 5 428 377.850`, `H0 = 114.600`. Four ground marks around
the trench were "picked" in the scan (local x, y, z) and their map coordinates simulated from the
true transform with RTK-like noise (8 mm in plan, 12 mm in height) and rounded to millimetres,
as a surveyor's file would be. This is the file `docs/examples/control_points.csv`:

<!-- example:csv -->
```csv
name,x,y,z,e,n,h
CP1,8.903,-22.917,-1.937,456924.874,5428399.046,112.638
CP2,17.826,-20.294,-1.672,456917.278,5428404.422,112.915
CP3,18.416,-23.250,-1.741,456919.227,5428406.698,112.852
CP4,9.589,-25.845,-2.001,456926.753,5428401.397,112.603
```

Run it from the repository root:

```bash
trenchtwin demo --out out/demo
trenchtwin process out/demo/classified.ply --crs EPSG:25832 \
    --control-points docs/examples/control_points.csv --out out/georef
```

`process` prints:

<!-- example:report -->
```text
Coordinate system  EPSG:25832
Method             2D similarity (rotation about z, translation) + height offset
Rotation           128.3715° (local +x from grid east, counter-clockwise)
Scale              1 (fixed)
Local origin       E 456912.435 m, N 5428377.838 m, H 114.590 m
Control points     4 used (redundancy 5 plan, 3 height)
Residual RMS       9.0 mm horizontal, 10.5 mm vertical
Largest residual   11.6 mm horizontal, 14.7 mm vertical
Leave-one-out RMS  15.8 mm horizontal, 14.0 mm vertical
Tolerance          50.0 mm horizontal, 100.0 mm vertical

Point  dE mm  dN mm  dH mm  Horizontal mm  Check mm  Status
CP1     -1.5   +2.2  -14.7            2.6       3.5  ok
CP2     -2.0  +10.8   -2.7           11.0      21.0  ok
CP3     -4.3  -10.7   +3.3           11.6      20.8  ok
CP4     +7.8   -2.2  +14.3            8.1      10.8  ok
```

How to read it:

- **Residual** `dE, dN, dH` = map coordinate minus transformed scan coordinate of each point.
- **Redundancy** = observations minus unknowns (8 − 3 in plan, 4 − 1 in height). With
  redundancy 0 the residuals are zero by construction and prove nothing.
- **Residual RMS** is optimistic: the fit absorbs part of the noise. For `n` points and noise σ
  per coordinate, the expected squared plan RMS is σ² (2n − 3) / n; a test checks this over 300
  noisy fits.
- **Check** is the leave-one-out residual: the point's error when the transform is fitted to the
  other points only. It is what an independent check point would show, so its RMS (15.8 mm) is
  the honest estimate of the placement error.
- Since the example is synthetic, the true error is known. The fitted local origin is further off
  than the scan itself, because it lies outside the control points while the trench lies between
  them; over all 226 000 points:

<!-- example:truth -->
```text
Rotation error 0.0715 deg; local origin off by 37.1 mm, 26.8 m from the control centroid
Placement error over the scan: plan mean 6.4 mm, max 14.3 mm; height -10.2 mm
```

The outputs in `out/georef/` are then:

| File | Coordinates |
|---|---|
| `analysis.json` | World values (`bounds_*`, `centerline`, `outline`, `axis_point`, `frame.origin`) in EPSG:25832; `*_local` values relative to `cloud.offset`. The fit is the `georef` member (below). |
| `trench.geojson` | WGS84 longitude/latitude (RFC 7946), around 8.41° E, 49.007° N, plus one `control_point` feature per mark with its residual. `properties.wgs84` is `true`. Without `--crs` (or without pyproj) the coordinates cannot be converted: the file then holds the map coordinates as they are, which RFC 7946 does not allow, `properties.wgs84` is `false` and the fit warns. |
| `drawing.dxf` | EPSG:25832 easting/northing as drawing X/Y; the title block states the control points used and the residual RMS. |
| `sections.csv`, `profile.csv` | Stations along the trench and map heights (the fitted `H0` applies). |
| `classified.ply`, `.las`, `.laz` | EPSG:25832, CRS stored in the file. |
| `report.html`, `report.pdf` | A *Georeferencing* section with the summary and residual table (points that are not "ok" tinted). |

Three QA checks are added (WARN, never FAIL: a poor georeference does not invalidate the trench
measurements, only their placement): `georef.residual_horizontal` and `georef.residual_vertical`
(largest residual against the tolerance, by default 50 mm in plan and 100 mm in height) and
`georef.control_points` (at least three points and no outlier). A residual check that has no
redundancy is a WARN without a value, because its residuals are zero by construction: a single
control height (the height offset rests on it alone, so a wrong height would shift the whole scan
unnoticed), or two points with `--fit-scale`. No control height at all is a WARN too: elevations
then stay scan-local.

Options of `trenchtwin process` for georeferencing (all but `--crs` need `--control-points`):

| Option | Meaning |
|---|---|
| `--control-points FILE.csv` | Fit the transform to these control points and move the cloud into map coordinates before the analysis. |
| `--crs EPSG:25832` | Label of the map coordinates (any CRS pyproj knows). Without it the outputs carry no CRS, even if the input file had one (that label described the scan, not the map frame), and the GeoJSON cannot be converted to WGS84. |
| `--fit-scale` | Also estimate a scale factor (otherwise fixed at 1). |
| `--exclude-outliers` | Refit without an identified outlier. |
| `--georef-tolerance M`, `--georef-vertical-tolerance M` | Residual tolerances in metres (defaults 0.05 and 0.10), see below. |

## When a control point is wrong

Suppose CP3's easting was typed as `456919.477` instead of `456919.227` (0.25 m off):

<!-- example:blunder -->
```text
Coordinate system  EPSG:25832
Method             2D similarity (rotation about z, translation) + height offset
Rotation           127.7895° (local +x from grid east, counter-clockwise)
Scale              1 (fixed)
Local origin       E 456912.244 m, N 5428377.937 m, H 114.590 m
Control points     4 used (redundancy 5 plan, 3 height)
Residual RMS       94.0 mm horizontal, 10.5 mm vertical
Largest residual   149.5 mm horizontal, 14.7 mm vertical
Leave-one-out RMS  151.9 mm horizontal, 14.0 mm vertical
Tolerance          50.0 mm horizontal, 100.0 mm vertical

Point   dE mm  dN mm  dH mm  Horizontal mm  Check mm  Status
CP1     -24.8  +30.9  -14.7           39.6      52.8  ok
CP2     -80.2  -37.4   -2.7           88.5     152.2  over tolerance
CP3    +144.3  -39.0   +3.3          149.5     240.1  outlier
CP4     -39.3  +45.6  +14.3           60.2      93.4  over tolerance
Warning: Control point CP3 is an outlier (240 mm in plan from where the other points put it): it is still used in the fit; fix it or exclude it.
```

The bad point drags the whole fit, so CP2 and CP4 miss the tolerance too. TrenchTwin leaves each
point out in turn and blames a point only if it is the *single* point that

1. misses a tolerance when the transform is fitted to the other points,
2. leaves all other points within tolerance in that fit,
3. leaves a valid geometry behind (not collinear, at least 1 m across), and
4. misses by more than the scatter of the other points explains: an F-test of its prediction
   error against their residual variance, at 1 % in plan and 5 % in height. The variance comes
   from the residuals themselves, so no survey precision has to be assumed. The height test is
   looser because it has few degrees of freedom (two with four heights); at 1 % it would need a
   blunder of about ten times the height noise.

Here that is CP3 alone. The rules are deliberately conservative:

- An outlier can only be located with at least four points; with three or fewer an inconsistency
  is reported without blaming a point.
- At most one outlier is identified. If no single point explains the disagreement (two bad points,
  a mirrored file, a wrong unit, or a survey noisier than the tolerances allow), the warning says
  so and asks you to check point order, units and the E/N column order.
- The outlier stays in the fit unless you pass `--exclude-outliers`; the report then marks it
  "outlier, excluded" and shows its residual against the fit of the others.

### Tolerances and how reliable the outlier test is

The tolerances say how far a control point may miss the fit: by default 50 mm in plan
(`--georef-tolerance`) and 100 mm in height (`--georef-vertical-tolerance`), in metres on the
command line. Heights get more room because RTK GNSS heights are typically 1.5 to 2 times less
precise than plan positions, and the height of a mark is harder to pick in a scan.

The tables below are the output of `python scripts/georef_outlier_rates.py` (a slow test checks
that this page quotes it exactly): simulated surveys with Gaussian noise of the given standard
deviation per axis on every map coordinate, `n` marks around a 12 m × 7 m site, a random heading
and a UTM-size translation.

Clean point sets, 1000 per cell: named false outlier / any georef QA warning.

| Noise per axis, plan / height | Tolerance, plan / height | n = 4 | n = 5 | n = 6 | n = 8 |
|---|---|---:|---:|---:|---:|
| 7 / 10 mm | 50 / 100 mm | 0.0 % / 0.0 % | 0.0 % / 0.0 % | 0.0 % / 0.0 % | 0.0 % / 0.0 % |
| 10 / 20 mm | 50 / 100 mm | 0.0 % / 0.0 % | 0.0 % / 0.0 % | 0.0 % / 0.0 % | 0.0 % / 0.0 % |
| 14 / 30 mm | 50 / 100 mm | 0.0 % / 0.0 % | 0.1 % / 0.1 % | 0.2 % / 0.5 % | 0.6 % / 0.6 % |
| 20 / 30 mm | 50 / 100 mm | 0.4 % / 3.8 % | 1.1 % / 5.9 % | 1.9 % / 8.9 % | 5.5 % / 18.5 % |
| 25 / 50 mm | 50 / 100 mm | 3.8 % / 19.9 % | 8.8 % / 32.6 % | 9.9 % / 42.1 % | 13.7 % / 62.0 % |
| 20 / 30 mm | 80 / 100 mm | 0.1 % / 0.1 % | 0.1 % / 0.1 % | 0.2 % / 0.2 % | 0.4 % / 0.4 % |
| 25 / 50 mm | 100 / 180 mm | 0.0 % / 0.0 % | 0.1 % / 0.1 % | 0.1 % / 0.1 % | 0.1 % / 0.1 % |

One blunder on a random point, 500 sets per cell: right point named / wrong point named.

| Blunder | Noise per axis, plan / height | Tolerance, plan / height | n = 4 | n = 5 | n = 6 | n = 8 |
|---|---|---|---:|---:|---:|---:|
| 100 mm in plan | 6 / 10 mm | 50 / 100 mm | 87.2 % / 0.0 % | 96.6 % / 0.0 % | 100.0 % / 0.0 % | 100.0 % / 0.0 % |
| 250 mm in plan | 14 / 30 mm | 50 / 100 mm | 96.6 % / 0.0 % | 100.0 % / 0.0 % | 99.4 % / 0.0 % | 99.6 % / 0.0 % |
| 200 mm in height | 10 / 20 mm | 50 / 100 mm | 97.0 % / 0.0 % | 99.8 % / 0.0 % | 100.0 % / 0.0 % | 100.0 % / 0.0 % |
| 300 mm in height | 14 / 30 mm | 50 / 100 mm | 98.2 % / 0.0 % | 100.0 % / 0.0 % | 100.0 % / 0.0 % | 99.4 % / 0.0 % |
| 250 mm in plan | 20 / 30 mm | 80 / 100 mm | 79.8 % / 0.2 % | 100.0 % / 0.0 % | 99.8 % / 0.0 % | 99.4 % / 0.0 % |
| 300 mm in height | 20 / 30 mm | 80 / 100 mm | 97.8 % / 0.0 % | 100.0 % / 0.0 % | 99.4 % / 0.0 % | 99.8 % / 0.0 % |

Reading them:

- With noise up to about 14 mm per plan axis and 30 mm in height, the defaults name a clean point
  as an outlier in at most 0.6 % of sets (under 1 % in a re-run with other seeds).
- With noisier surveys the defaults are too tight: at 20 mm / 30 mm, 3.8 to 18.5 % of clean sets get
  a QA warning, and up to 5.5 % name a good point. Set the tolerances to about 4 times the expected
  per-axis noise in plan and 3.5 times in height (the raised rows), which brings false alarms
  below 1 %.
- A blunder can only be found when it makes its point miss the tolerance, so raising the
  tolerances costs detection of small blunders.
- With four points and 6 mm of plan noise, a 100 mm plan blunder is found in 87 % of sets, with
  six or more points in all of them. No cell names the wrong point in more than 0.2 % of sets.

## Rejected point sets

`process` stops with an error (exit code 1) for:

- fewer than two points, or more than 100;
- points that coincide, or span less than 1 m in either frame (the heading would be too weak);
- three or more points that all lie in a band less than 0.2 m wide around one line, in either
  frame (the width is measured across the points' main direction, between the two parallel lines
  that enclose them all). Near a line, a mirrored set fits as well as the right one, so the
  residuals could not reveal swapped E/N columns. Add a point off the line. (Two points are
  accepted, with a QA warning that a blunder cannot be located.)
- an unreadable file: the message names the row and column, e.g.
  `cp.csv, data row 2, column n: '8.5.1' is not a number (use '.' as the decimal separator)`;
  a file larger than 64 KB or not UTF-8 text is rejected as such.

## HTTP API

`POST /api/scans` accepts an optional `control_points` form field, either a CSV file or its text
(UTF-8, at most 64 KB), together with `crs` for the map coordinates:

```bash
curl -F file=@scan.ply -F crs=EPSG:25832 \
     -F control_points=@docs/examples/control_points.csv http://127.0.0.1:8000/api/scans
```

The point cloud is georeferenced on upload; the scan's `meta.georef` and `analysis.georef` hold the
fit, and re-analysis keeps it. The optional fields `georef_tolerance` and
`georef_vertical_tolerance` set the tolerances in metres, as on the command line. A file that
cannot be parsed or fitted, or a tolerance that is not a positive number, is rejected with
`422 invalid_control_points` (`413` when the file is too large) and nothing is stored. Without
`crs` the upload is accepted with a warning in `georef.warnings`, and `trench.geojson` holds map
coordinates with `properties.wgs84` set to `false`.

## Python API

```python
from trenchtwin.core import analyze
from trenchtwin.georef import (
    attach_georef,
    fit_control_points,
    georeference_cloud,
    load_control_points,
)
from trenchtwin.io import read_cloud

fit = fit_control_points(load_control_points("control_points.csv"), crs="EPSG:25832")
cloud = georeference_cloud(read_cloud("scan.ply"), fit)
analysis = attach_georef(analyze(cloud), fit)
print(fit.format_text())
```

`analysis.georef` is a `GeorefFit` (or `None`). Report writers, such as a PDF renderer, can use
`fit.summary_rows()` (label/value pairs), `fit.residual_rows()` with the headings
`GeorefFit.RESIDUAL_COLUMNS`, `fit.describe()` (one line, e.g. for a drawing note) and
`fit.qa_checks()`, so every format shows the same text. `fit.to_dict()` is the `georef` member of
`analysis.json`:

| Key | Meaning |
|---|---|
| `crs`, `method`, `rotation_deg`, `scale`, `estimate_scale`, `translation` | The transform: `translation` is `[E0, N0, H0]`. |
| `heights_fitted` | Whether `H0` was fitted (otherwise `H0 = 0`, heights local). |
| `rms_horizontal_m`, `rms_vertical_m`, `rms_3d_m`, `max_horizontal_m`, `max_vertical_m` | Residual statistics of the used points. |
| `loo_rms_horizontal_m`, `loo_rms_vertical_m` | Leave-one-out RMS (`null` when unavailable). |
| `redundancy_horizontal`, `redundancy_vertical`, `n_used`, `tolerance_m`, `vertical_tolerance_m` | Fit strength and tolerances (fits stored before `vertical_tolerance_m` existed read it as `tolerance_m`). |
| `outliers`, `warnings` | Names of flagged points; human-readable notes. |
| `control_points[]` | `name`, `local`, `world`, `residual` (`[dE, dN, dH]`), `horizontal_m`, `loo_horizontal_m`, `loo_vertical_m`, `used`, `outlier`. Unknown heights are `null`. |

Whether a scan was georeferenced is `analysis.georef is not None` (`"georef"` in `analysis.json`);
whether a GeoJSON file holds WGS84 longitude/latitude is its `properties.wgs84`.

`estimate_georeference(local, world)`, the array interface that predates the control-point
workflow, keeps its original behaviour: it fits any set whose points do not coincide in plan,
however closely spaced or collinear. Pass `min_baseline_m`, `min_offset_m` and
`allow_collinear=False` to apply the checks of `fit_control_points`.

## Limits

- No datum transformation or map projection: control points must already be in the target CRS.
  `--crs` only labels them (and enables the WGS84 GeoJSON through pyproj).
- No geoid model: heights are in whatever vertical datum the control heights use.
- One rigid (or similarity) transform for the whole scan. Drift inside a long phone scan cannot be
  modelled; it shows up as residuals that grow with distance.
- Validated on synthetic data only. The accuracy of a real georeference depends on the survey and
  on how precisely the marks can be picked in the scan; the leave-one-out RMS is the number to
  quote.
