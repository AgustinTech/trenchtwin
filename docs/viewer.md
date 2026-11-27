# 3D viewer

![The 3D viewer on the synthetic demo trench: point cloud, detected DN110 and DN160 pipes, the cross-section at station 5 m and the measurements panel](img/viewer.jpg)

`trenchtwin serve` serves the viewer at `/` next to the API (default
<http://127.0.0.1:8000>). It is static HTML, CSS and ES modules in
`src/trenchtwin/viewer/`, with three.js vendored under `viewer/vendor/`: no CDN, no build
step, and it works offline. Scan data comes from the API described in
[api.md](api.md). The home page features the latest completed imported scan, with a
completed synthetic demo as the fallback. It shows a point-cloud preview and an
**Open in 3D** link. The scan library lists the remaining captures.
The server asks browsers to revalidate viewer assets on reload and supports
conditional responses with ETags.

## What it does

| Feature | How |
|---|---|
| Scan list | Open a scan card to enter its 3D view. The URL fragment `#<scan id>` opens the same scan on the same server. |
| Site video | Choose **Capture** to record up to one minute with live framing guides, then review and save the video on your device. Live camera access requires HTTPS or loopback. On the HTTP Wi‑Fi preview you can open the device picker or choose **Preview 3D scan lines** to see the animated example. |
| Import | Choose **Import scan**, use the file picker or drop a supported point cloud. The viewer checks the server's upload limits and shows progress. The empty home page and the import dialog offer the synthetic demo. |
| Surface | If a reconstructed mesh is available, **Surface** opens by default. The first opening in a session plays a brief scan preview with lines on the mesh and a progress line under **Skip scan**. **Replay scan** restarts it. Dragging, zooming or choosing **Skip scan** fades out the lines while the camera remains responsive. The preview is skipped with reduced motion. **Measure** temporarily switches to the sampled source points. |
| Point cloud | **Points** shows the original colours. For a subsampled capture, **Full detail** loads up to five million points for inspection with the camera at rest. Orbiting and point picking use the quick preview. **Analysis** shows the engineering overlays and enables independent controls for colour, point classes, fitted pipes, the outline and the grid. |
| Measure | Choose **Measure** or press `M`, then pick two points on the cloud. |
| Cross-section | The section panel includes a mini plan, station controls, top and bottom width, depth and pipe cuts. The section plane is shown in 3D. |
| Analysis and QA | Choose **Section** for the station slider or select the quality badge to jump to the checks. The inspector shows geometry, pipe cover, scan coverage and individual checks. Provisional `±` values are estimates based on the scan and fit. |
| Floor evidence | The section panel distinguishes observed floor from stations that need review or recapture. **Next gap** opens the next section with missing floor support. Re-analyse older scans to obtain the evidence map. |
| Exports | **Export** opens the downloads for the selected scan. See [api.md](api.md#export-names) for the formats. |

The viewer uses a side inspector at 900 px and wider and a bottom sheet at narrower widths.
The home page, scan loading, and RGB presentation share a light palette across the viewer
and dialogs. Blue marks interface actions, while point classes and QA keep their own colours.
On phones the inspection tools share a toolbar above the 3D view. The analysis inspector follows
the system until you choose a theme. Open **View options** for keyboard shortcuts.

Site videos stay in the browser and have a 64 MiB limit. Capture releases the camera on
stop or close. The framing guides are visual aids. To run 3D analysis, import a point-cloud
file using the separate **Import scan** action.

## Build a surface

With the server's data directory and a completed RGB scan ID:

```sh
pip install -e '.[surface]'
python -m trenchtwin.surface SCAN_ID --data-dir data
```

The optional Open3D command downsamples the points, estimates surface normals and
triangulates nearby samples with short ball-pivoting radii. It saves `surface.ply`
next to the scan in the same local coordinate frame. On macOS the Open3D wheel
also needs libusb. The mesh interpolates vertex RGB, can leave holes in sparsely
sampled areas, and is for visual inspection. The engineering analysis and measurements
use the point cloud.

## Real-scan smoke test

Import `Area_1_Site_2_part_3.ply` or `Area_3_Site_02.ply` from
[OpenTrench3D](https://github.com/SimonBuusJensen/OpenTrench3D) to reproduce the visual
check. Both are smartphone photogrammetry samples under CC BY-NC 4.0.

| Scan | Points read | Quick preview | Automated analysis |
|---|---:|---:|---|
| `Area_1_Site_2_part_3.ply` | 4,364,985 | 1,000,000 | Two locally supported pipe runs. The global straight footprint still fails QA. |
| `Area_3_Site_02.ply` | 1,207,592 | 1,000,000 | One fitted straight run. The analysis still fails QA. |

On `Area_1_Site_2_part_3.ply`, the previous straight fit (`5e31fdf`) labelled 58,053
points as utilities. Comparing the output labels in input order to the PLY `class` field
shows that 35,748 of those points are annotated as excavation (class 2).

Run the point-class evaluation on the original labelled PLY files:

```bash
python -m trenchtwin.bench --opentrench Area_1_Site_2_part_3.ply \
  --opentrench Area_3_Site_02.ply --repeats 7 --json out/opentrench.json
```

| Scan and method (default seed) | True positives | False positives | Point precision | Point recall |
|---|---:|---:|---:|---:|
| `Area_1_Site_2_part_3.ply`, local elbow fit | 260,011 | 680 | 99.74% | 23.51% |
| `Area_3_Site_02.ply`, previous straight fit (`3ac2c2b`) | 5,144 | 35,161 | 12.76% | 4.25% |
| `Area_3_Site_02.ply`, bounded straight fit | 14,550 | 2 | 99.99% | 12.03% |

The first scan informed the elbow fit and the second informed the straight-fit revision. A new
site is needed for an independent evaluation. These scores compare point classes. Surveyed diameter,
cover and position still require independent reference measurements. The local presentation keeps
`Area_1_Site_2_part_3.ply`
as **Utility trench**. Its **Full detail** view uses all 4,364,985 points. The
reconstructed demonstration surface has 269,829 vertices and 524,256 triangles.

## Tests

- `tests/test_viewer.py` covers served assets, API contracts, exports and upload limits.
- Run `node --test tests/viewer/*.test.mjs` for point-buffer parsing, section geometry,
  formatting, camera maths, picking and the viewer's other pure JavaScript logic.
