# 3D viewer

`trenchtwin serve` serves the viewer at `/` next to the API (default
<http://127.0.0.1:8000>). It is static HTML, CSS and ES modules in
`src/trenchtwin/viewer/`, with three.js vendored under `viewer/vendor/`: no CDN, no build
step, and it works offline. Everything it shows comes from the API described in
[api.md](api.md).

## What it does

| Feature | How |
|---|---|
| Scan list | Open a scan card to enter its 3D view. The URL fragment `#<scan id>` opens the same scan on the same server. |
| Import | Choose **Import** from the scan list, use the file picker or drop a supported point cloud. The viewer checks the server's upload limits and shows progress. **Try the demo trench** creates a synthetic scan. |
| Point cloud | **View options** controls colour by class, height or scan RGB when available. Toggle point classes, fitted pipes, the trench outline and the grid independently. |
| Measure | Choose **Measure** or press `M`, then pick two points on the cloud. |
| Cross-section | The section panel includes a mini plan, station controls, top and bottom width, depth and pipe cuts. The section plane is shown in 3D. |
| Analysis and QA | The inspector shows geometry, pipe cover, scan coverage and individual checks. Provisional `±` values are estimates based on the scan and fit, not field-verified accuracy. |
| Exports | **Export** opens the downloads for the selected scan. See [api.md](api.md#export-names) for the formats. |

The viewer uses a side inspector at 900 px and wider and a bottom sheet at narrower widths.
Appearance follows the system until you choose a theme. Open **View options** for keyboard shortcuts.

## Tests

- `tests/test_viewer.py` covers served assets, API contracts, exports and upload limits.
- Run `node --test tests/viewer/*.test.mjs` for point-buffer parsing, section geometry,
  formatting, camera maths, picking and the viewer's other pure JavaScript logic.
