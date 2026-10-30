# Georeferencing with control points

A smartphone LiDAR scan lives in a local frame: metric and gravity-aligned (z up), but with an
arbitrary heading and origin. `trenchtwin process --control-points` places it in a projected
coordinate reference system (CRS) from a few marks measured both in the scan and on the ground
(RTK GNSS or a total station). After that, every world-coordinate output is in map coordinates:
`analysis.json`, the DXF drawing, the GeoJSON (in WGS84), the classified clouds and the report.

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
second code path. What that does to the measurements is tested on the nine benchmark scenes
(`python -m trenchtwin.bench`), each analysed locally and after georeferencing:

- A **translation** to UTM magnitudes changes nothing: the cloud keeps small local coordinates
  relative to a precision offset, so labels and measurements are identical
  (`test_a_translation_to_utm_changes_nothing`, demo scene).
- A **rotation** changes the result as much as scanning with a different phone heading would,
  because the voxel grid of the downsampling is axis-aligned. Rotated by 37° and by 128.3°, no
  scene changes its length, widths, depths or pipe covers by more than 2 mm, its volume by more
  than 0.1 % or a pipe diameter by more than 1 mm, and every scene keeps its pipe count
  (`test_rotation_changes_measurements_no_more_than_a_new_heading`, marked slow).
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
Tolerance          50.0 mm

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
| `trench.geojson` | WGS84 longitude/latitude (RFC 7946), around 8.41° E, 49.007° N, plus one `control_point` feature per mark with its residual. |
| `drawing.dxf` | EPSG:25832 easting/northing as drawing X/Y. |
| `sections.csv`, `profile.csv` | Stations along the trench and map heights (the fitted `H0` applies). |
| `classified.ply`, `.las`, `.laz` | EPSG:25832, CRS stored in the file. |
| `report.html` | A *Georeferencing* section with the summary and residual table. |

Three QA checks are added (WARN, never FAIL: a poor georeference does not invalidate the trench
measurements, only their placement): `georef.residual_horizontal` and `georef.residual_vertical`
(largest residual against the 50 mm tolerance) and `georef.control_points` (at least three points
and no outlier).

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
Tolerance          50.0 mm

Point   dE mm  dN mm  dH mm  Horizontal mm  Check mm  Status
CP1     -24.8  +30.9  -14.7           39.6      52.8  ok
CP2     -80.2  -37.4   -2.7           88.5     152.2  over tolerance
CP3    +144.3  -39.0   +3.3          149.5     240.1  outlier
CP4     -39.3  +45.6  +14.3           60.2      93.4  over tolerance
Warning: Control point CP3 is an outlier (240 mm from where the other points put it): it is still used in the fit; fix it or exclude it.
```

The bad point drags the whole fit, so CP2 and CP4 miss the tolerance too. TrenchTwin leaves each
point out in turn and blames a point only if it is the *single* point whose removal leaves all
others within tolerance while it misses the tolerance itself. Here that is CP3 alone. The rules
are deliberately conservative:

- An outlier can only be located with at least four points; with three or fewer an inconsistency
  is reported without blaming a point.
- At most one outlier is identified. If no single point explains the disagreement (two bad points,
  a mirrored file, a wrong unit), the warning says so and asks you to check point order, units and
  the E/N column order.
- The outlier stays in the fit unless you pass `--exclude-outliers`; the report then marks it
  "outlier, excluded" and shows its residual against the fit of the others.

## Rejected point sets

`process` stops with an error (exit code 1) for:

- fewer than two points, or more than 100;
- points that coincide, or span less than 1 m in either frame (the heading would be too weak);
- three or more points within 0.2 m of one line in either frame. On a line, a mirrored set fits as
  well as the right one, so the residuals could not reveal swapped E/N columns. Add a point off
  the line. (Two points are accepted, with a QA warning that a blunder cannot be located.)
- an unreadable file: the message names the row and column, e.g.
  `cp.csv, data row 2, column n: '8.5.1' is not a number (use '.' as the decimal separator)`.

## HTTP API

`POST /api/scans` accepts an optional `control_points` form field, either a CSV file or its text
(UTF-8, at most 64 KB), together with `crs` for the map coordinates:

```bash
curl -F file=@scan.ply -F crs=EPSG:25832 \
     -F control_points=@docs/examples/control_points.csv http://127.0.0.1:8000/api/scans
```

The point cloud is georeferenced on upload; the scan's `meta.georef` and `analysis.georef` hold the
fit, and re-analysis keeps it. A file that cannot be parsed or fitted is rejected with
`422 invalid_control_points` (`413` when too large) and nothing is stored.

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
| `redundancy_horizontal`, `redundancy_vertical`, `n_used`, `tolerance_m` | Fit strength and tolerance. |
| `outliers`, `warnings` | Names of flagged points; human-readable notes. |
| `control_points[]` | `name`, `local`, `world`, `residual` (`[dE, dN, dH]`), `horizontal_m`, `loo_horizontal_m`, `loo_vertical_m`, `used`, `outlier`. Unknown heights are `null`. |

## Limits

- No datum transformation or map projection: control points must already be in the target CRS.
  `--crs` only labels them (and enables the WGS84 GeoJSON through pyproj).
- No geoid model: heights are in whatever vertical datum the control heights use.
- One rigid (or similarity) transform for the whole scan. Drift inside a long phone scan cannot be
  modelled; it shows up as residuals that grow with distance.
- Validated on synthetic data only. The accuracy of a real georeference depends on the survey and
  on how precisely the marks can be picked in the scan; the leave-one-out RMS is the number to
  quote.
