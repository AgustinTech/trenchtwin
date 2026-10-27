# Manual placement of an export on a map

TrenchTwin detects and measures in the scan's local frame (metres, z up). The `process` command can
place **DXF plan geometry and GeoJSON geometry** into a projected map XY frame when the caller already
knows the local-to-map transform. It does not determine that transform from GNSS or control points.

For a local point `(x, y)`, the export uses:

```text
X = origin_x + cos(theta) * x - sin(theta) * y
Y = origin_y + sin(theta) * x + cos(theta) * y
```

`theta = --rotation-deg` is positive counter-clockwise, measured from the local +x direction to
the target map +X direction. `origin_x` and `origin_y` are the map coordinates of local `(0, 0)`;
they are **not** the map coordinates of the trench centre. The transform preserves distances. It
does not change z, scale, or the measurements. Use a projected metric CRS and coordinates derived
from measured control points; the default `EPSG:25832` is only a label and is not proof of where a
scan was taken.

## Reproducible synthetic example

The following example deliberately uses illustrative map coordinates, not a surveyed location. If
local `(0, 0)` were known to be at `(500000, 5400000)` in `EPSG:25832`, and local +x pointed toward
map +Y, the rotation would be `90` degrees. Therefore local `(2, 0)` would map to
`(500000, 5400002)` and local `(0, 3)` to `(499997, 5400000)`.

From the repository root:

```bash
.venv/bin/trenchtwin demo --out /tmp/tt-georef-scene
.venv/bin/trenchtwin process /tmp/tt-georef-scene/scene.ply --no-clean --out /tmp/tt-georef-local
.venv/bin/trenchtwin process /tmp/tt-georef-scene/scene.ply --no-clean --out /tmp/tt-georef-map \
  --origin-x 500000 --origin-y 5400000 --rotation-deg 90 --crs EPSG:25832
```

Check the first trench corner in the local and mapped GeoJSON files, and confirm that the mapped
DXF outline has the same coordinates:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import ezdxf

def first_corner(path):
    data = json.loads(Path(path).read_text())
    return data["features"][0]["geometry"]["coordinates"][0][0]

x, y = first_corner("/tmp/tt-georef-local/twin.geojson")
X, Y = first_corner("/tmp/tt-georef-map/twin.geojson")
assert abs(X - (500000 - y)) < 0.0002
assert abs(Y - (5400000 + x)) < 0.0002
doc = ezdxf.readfile("/tmp/tt-georef-map/twin.dxf")
assert not doc.audit().has_errors
outline = doc.modelspace().query('LWPOLYLINE[layer=="TRENCH_OUTLINE"]').first
dx, dy = next(iter(outline.get_points("xy")))
assert abs(dx - X) < 0.0002 and abs(dy - Y) < 0.0002
print("DXF and GeoJSON map coordinates agree within 0.2 mm")
PY
```

The `PIPE_AXIS` and `PIPE_OUTLINE` plan entities receive the same transform. The DXF also has
dimensions, text and a cross-section beside the plan for human inspection; those entities are
layout aids, not surveyed map features. The PDF, PLY and 3D viewer bundle remain in local coordinates.

## What the CRS label means

- The GeoJSON `crs` member is a legacy named-CRS extension supported by some GIS software. It is
  outside standard RFC 7946 GeoJSON, which requires WGS84 longitude/latitude. TrenchTwin does not
  reproject to WGS84. Set the coordinate system explicitly in GIS when importing if needed.
- The DXF summary text states the caller-supplied CRS label. DXF does not contain a machine-readable
  CRS definition here; set the coordinate system explicitly in CAD/GIS.
- A label and a rotation/translation do not establish survey accuracy. Use independent control
  points to check residuals and scale before interpreting the output as georeferenced. No real scan
  or survey control has been validated by this example.
