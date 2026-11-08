# 3D viewer

`trenchtwin serve` serves the viewer at `/` next to the API (default
<http://127.0.0.1:8000>). It is static HTML, CSS and ES modules in
`src/trenchtwin/viewer/`, with three.js vendored under `viewer/vendor/`: no CDN, no build
step, and it works offline. Scan data comes from the API described in
[api.md](api.md). The home page previews the latest completed scan with a thumbnail
rendered from that scan's point cloud.
The server asks browsers to revalidate viewer assets on reload and supports
conditional responses with ETags.

## What it does

| Feature | How |
|---|---|
| Scan list | Open a scan card to enter its 3D view. The URL fragment `#<scan id>` opens the same scan on the same server. |
| Import | Choose **Import scan**, use the file picker or drop a supported point cloud. The viewer checks the server's upload limits and shows progress. **Explore demo** opens the synthetic sample or creates it if needed. |
| Point cloud | Scans with RGB open in **Capture** with the original point colours and a camera fitted to the cloud. **Analysis** shows the engineering overlays and enables independent controls for colour, point classes, fitted pipes, the outline and the grid. |
| Measure | Choose **Measure** or press `M`, then pick two points on the cloud. |
| Cross-section | The section panel includes a mini plan, station controls, top and bottom width, depth and pipe cuts. The section plane is shown in 3D. |
| Analysis and QA | Choose **Section** for the station slider or select the quality badge to jump to the checks. The inspector shows geometry, pipe cover, scan coverage and individual checks. Provisional `±` values are estimates based on the scan and fit. |
| Exports | **Export** opens the downloads for the selected scan. See [api.md](api.md#export-names) for the formats. |

The viewer uses a side inspector at 900 px and wider and a bottom sheet at narrower widths.
Appearance follows the system until you choose a theme. Open **View options** for keyboard shortcuts.

## Real-scan smoke test

Import `Area_1_Site_2_part_3.ply` or `Area_3_Site_02.ply` from
[OpenTrench3D](https://github.com/SimonBuusJensen/OpenTrench3D) to reproduce the visual
check. Both are smartphone photogrammetry samples under CC BY-NC 4.0.

| Scan | Points read | Points displayed | Automated analysis |
|---|---:|---:|---|
| `Area_1_Site_2_part_3.ply` | 4,364,985 | 1,000,000 | Six checks failed on a trench with bends. |
| `Area_3_Site_02.ply` | 1,207,592 | 1,000,000 | Two cover checks failed. One fitted cylinder had a 1.426 m diameter. |

These checks exercise ingestion and rendering. Metric accuracy still requires independent
reference measurements. The scans are stored locally for this check.

## Tests

- `tests/test_viewer.py` covers served assets, API contracts, exports and upload limits.
- Run `node --test tests/viewer/*.test.mjs` for point-buffer parsing, section geometry,
  formatting, camera maths, picking and the viewer's other pure JavaScript logic.
