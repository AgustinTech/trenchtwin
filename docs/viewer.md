# 3D viewer

`trenchtwin serve` serves the viewer at `/` next to the API (default
<http://127.0.0.1:8000>). It is static HTML, CSS and ES modules in
`src/trenchtwin/viewer/`, with three.js vendored under `viewer/vendor/`: no CDN, no build
step, and it works offline. Everything it shows comes from the API described in
[api.md](api.md).

## What it does

| Feature | How |
|---|---|
| Scan list | Every scan on the server with length, pipe count and QA status; `#<scan id>` in the URL opens a scan (shareable link). |
| Upload | **Upload** button, `U`, or drop a PLY / LAS / LAZ / OBJ / XYZ / TXT / CSV / PTS file anywhere. The file type and size are checked against `GET /api/limits` before sending; the progress card shows upload, read and analysis stages and can cancel; server errors are shown verbatim. |
| Point cloud | Coloured by class, by height (ramp over the 1st–99th percentile) or by the scan's own RGB; each class can be hidden (`1`–`6`). Clouds above 1 000 000 points are thinned evenly for display only. |
| Overlays | Trench outline (top edge as exported to DXF/GeoJSON, floor edges and end walls), pipe cylinders with `U1 · DN 110` tags, metric grid; toggled with `O`, `P`, `G`. Pipe colours are checked to stay distinct from every point class (unit test). |
| Measure | `M`, then two picks; each pick snaps to a scan point: of the points within 10 px of the click ray (25 px if there are none), the one nearest the ray among those at the front. Shows distance, horizontal and vertical components; several measurements can be kept. Keyboard: `Enter` picks the point under the centre crosshair, which is shown only after keyboard input. |
| Cross-section | `S` opens a section at any station: the scan slice (±2.5 cm or wider for sparse scans), the fitted profile, top/bottom width and depth dimensions, pipe cuts as true ellipses; `[` `]` step 25 cm (`⇧` 1 m). The section plane is drawn in the 3D view. |
| Analysis and QA | Length, depth (range), width, volume, slope, wall angles, coverage, density, CRS; every QA check with its limit and value; analysis warnings. |
| Exports | One download button per export in [api.md](api.md#export-names) (HTML report, DXF, GeoJSON, JSON, CSV, classified PLY). A test fails when a documented export has no button. |

Layout: a side panel on desktop; on a phone (≤ 760 px) a bottom sheet with collapsed,
peek and full states. Dark and light appearance follow the system until chosen
manually (remembered in the browser). `?` lists all keyboard shortcuts; every control
is reachable with Tab and has a visible focus ring; the 3D view has a text description for screen readers and
announces loaded scans and measurements.

## Tests

- `tests/viewer/core.test.mjs`: the DOM-free logic in `viewer/js/core.js` (point buffer
  parsing, trench model and station mapping, profile interpolation, section slicing,
  pipe ellipses, QA summary, formatting, upload validation and error messages) under
  `node --test`. `tests/test_viewer.py` runs it when Node is installed and feeds it
  analysis JSON from a real pipeline run as a contract test.
- `tests/test_viewer.py`: every asset the viewer loads is served from the package (no
  remote URLs), the import map resolves, every download button downloads, upload limits
  match what the server accepts.

## Measured

Headless Brave (Chromium, ANGLE/Metal) on an Apple M5 Pro, three runs, served by `trenchtwin serve` on the same
machine, 250 711-point synthetic scan (12 m trench, two pipes), 1440 × 900 px:

| | Value |
|---|---|
| Point buffer download and GPU upload | 52–62 ms (2.8 MB, localhost) |
| Render, one frame (60-frame average, GPU-synchronised) | 1.1–1.2 ms |
| Snap pick (ray against all visible points) | 5.6–6.8 ms |
| Frame interval while orbiting with the mouse (median / p95) | 16.7 / 16.7–16.8 ms (display-limited, 60 Hz) |
| Console errors or warnings across all scenarios | 0 |
| Horizontal overflow at 390 px | none (`scrollWidth` = 390) |

These are one machine's numbers on synthetic data; a phone GPU will be slower.
