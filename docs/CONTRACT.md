# TrenchTwin module contract

Python >= 3.10, package `trenchtwin` in `src/trenchtwin/`. Use the venv: `.venv/bin/python`, `.venv/bin/pytest`.
Units: metres. Local frame, z up. The trench axis can have ANY yaw in the XY plane (a real phone scan is
arbitrarily oriented), so algorithms must not assume the trench runs along +x.
`models.py` is FROZEN. Never edit it. If you need a change, say so in your final report.
Every module has type hints, docstrings on public functions, and no print() in library code.
Deterministic: pass `seed` where randomness is used (np.random.default_rng(seed)).

## Ground-truth scene (synthetic.py)
Ground plane z = g0 + tilt (optional small tilt), trench with vertical walls (optional wall slope), floor at
z = -depth, pipes parallel to the trench axis lying at (lateral offset, centre height z), each a straight
cylinder. A phone scan only sees surfaces from above: ground, walls, floor, upper half of pipes.

## Public API per module (exact names and signatures)

synthetic.py
  def generate_trench(length=12.0, width=1.0, depth=1.6, pipes=None, ground_extent=3.0, density=1500.0,
                      noise_std=0.003, outlier_fraction=0.002, tilt_deg=0.0, yaw_deg=0.0, seed=0
                      ) -> tuple[PointCloud, dict]
    pipes: list of dicts {"radius": float, "offset": float (lateral from centre), "z": float (axis height)}.
    default pipes=None -> one pipe {"radius":0.055,"offset":0.0,"z":-depth+0.055+0.0}? choose sensible:
    DN110 pipe lying on the floor.  density = points per m^2 of visible surface.
    Returns (cloud, truth). truth keys: ground_z, floor_z, depth, width, length, volume_m3,
    pipes: list of {"radius","axis_point"(3,),"direction"(3,),"start"(3,),"end"(3,)} (already rotated by yaw).
    Cloud is centred anywhere (apply yaw rotation and a random-but-seeded translation).
  def default_scene(seed=0) -> tuple[PointCloud, dict]   # two pipes, small yaw, tilt: the demo scene

io.py
  def load_cloud(path) -> PointCloud        # .ply (plyfile), .las/.laz (laspy), .xyz/.txt/.csv (whitespace/comma),
                                            #  .obj (vertex lines only); raise ValueError on unsupported/empty
  def save_ply(cloud, path) -> None
  def clean_cloud(cloud, voxel=0.01, nb_neighbors=16, std_ratio=2.0) -> PointCloud
                                            # voxel downsample then statistical outlier removal (scipy cKDTree)

trench.py
  def detect_trench(cloud, ground_percentile=..., ) -> Trench
    Robustly: fit ground plane (RANSAC / robust LSQ on upper points), find the depressed region, orient with PCA
    in the ground plane, get length, mean width, floor_z (robust: low percentile of floor points), ground_z at centre,
    centre_line (M,3) at floor level, mask (N,) of points inside the trench. Raise ValueError if no trench found.

pipes.py
  def detect_pipes(cloud, trench, min_inliers=150, radius_range=(0.02, 0.3), max_pipes=6, seed=0) -> list[Pipe]
    Points inside trench above the floor plane. Pipes run roughly along the trench axis: project to the plane
    perpendicular to the axis, fit circles (RANSAC + least squares refinement) sequentially, remove inliers,
    then recover start/end along the axis. Return sorted by lateral offset.

measure.py
  def compute_measurements(cloud, trench, pipes) -> Measurements   # volume by grid integration of (ground - surface)

qa.py
  class QARules(BaseModel): min_cover_m=0.6 (top of pipe to ground), min_pipe_separation_m=0.1 (gap between
        pipe surfaces), min_depth_m=0.3, max_floor_slope_pct=2.0, min_point_density_pts_m2=200.0,
        min_width_over_pipe_m=0.1 (clear width beyond outermost pipe on each side, per side)
  def run_qa(trench, pipes, rules=None, cloud=None) -> QAReport      # codes: MIN_COVER, PIPE_SEPARATION, MIN_DEPTH,
        FLOOR_SLOPE, LOW_DENSITY, NO_PIPES, CLEARANCE. severity error|warning|info. passed = no "error" issues.

export.py
  def export_dxf(result, path, origin=(0.0,0.0), rotation_deg=0.0, crs="EPSG:25832") -> None
                                            # ezdxf R2018, layers TRENCH_OUTLINE, PIPE_AXIS, PIPE_OUTLINE,
                                            # DIMENSIONS, TEXT; plan view plus a cross-section block placed to the side.
                                            # Map XY = origin + R(rotation_deg) @ local XY for all modelspace entities;
                                            # CRS is a caller-supplied summary label, not a DXF CRS definition.
  def export_geojson(result, path, origin=(0.0,0.0), crs="EPSG:25832", rotation_deg=0.0) -> None
                                            # FeatureCollection: trench polygon and pipe LineStrings with diameter_mm,
                                            # depth_m; same manual rigid local-to-map XY transform as DXF. CRS is a
                                            # caller-supplied legacy named-CRS label; no reprojection.
  def export_viewer_bundle(result, out_dir, max_points=250000) -> None  # writes viewer_data.json for viewer/

report.py
  def build_pdf(result, path) -> None       # reportlab; title, measurements table, QA table (pass/fail colour),
                                            # top-view and cross-section drawings (reportlab graphics, no matplotlib)

pipeline.py
  def process(cloud, qa_rules=None, clean=True, seed=0) -> TwinResult   # clean -> detect_trench -> detect_pipes -> measure -> qa

api.py   (FastAPI, `app` object)
  GET /health; POST /v1/process (multipart file, size limit 200 MB, extension allow-list) -> {"job_id", measurements, qa};
  GET /v1/jobs/{id}; GET /v1/jobs/{id}/dxf | geojson | report.pdf | viewer (viewer_data.json). In-memory job store.
  Validate job ids (uuid), never trust filenames, write uploads to a temp dir.

cli.py   (typer `app`): commands `demo [--out DIR]`, `process FILE [--out DIR]`, `serve [--host --port]`, `benchmark`.
  `process` accepts `--origin-x`, `--origin-y`, `--rotation-deg`, `--crs` for the manual DXF/GeoJSON
  transform. These do not georeference the viewer bundle, PLY or PDF.

Benchmark: benchmarks/run_benchmark.py generates N scenes over a grid of noise levels / yaw / tilt, runs process(),
and writes docs/BENCHMARK.md with error tables (depth, width, volume, pipe diameter, pipe position) vs ground truth.

Viewer: viewer/index.html, single file, three.js pinned from cdnjs, loads `viewer_data.json` (same dir or ?data=URL),
orbit controls, point cloud, pipes, trench outline, two-click distance measurement tool, QA panel.

Tests: one file per module `tests/test_<module>.py`, fast (< 20 s each), use synthetic scenes as fixtures.
