# Capturing a trench with an iPhone Pro

How to scan an open trench or a house-connection pit with the LiDAR sensor of an iPhone Pro or
iPad Pro so that `trenchtwin process` can measure it. A short Spanish version is at the end.

> **Safety first.** Never enter an unsecured trench to scan it, and never lean over an undercut or
> crumbling edge. Everything below is done from outside the trench, from ground that is safe to
> stand on. Follow the site's safety rules and the site supervisor (in Germany for example
> DIN 4124 and the DGUV rules for excavations), wear the required PPE (high-visibility vest, safety
> boots, helmet where required), mind traffic and machinery, and use a wrist strap: a phone that
> falls into a trench stays there until the trench is safe to enter.

## 1. Before you scan

- **Device.** Any iPhone/iPad with LiDAR (iPhone 12 Pro or later Pro models, iPad Pro 2020 or
  later). The LiDAR sensor reaches about 5 m; most of the scan should be taken from 0.5–2 m.
- **App.** Any app that exports the LiDAR geometry as a point cloud or mesh: 3D Scanner App,
  Scaniverse and Polycam all work in principle. Menus and plan restrictions (some exports need a
  paid tier) change between versions; the settings below are what matters, not the menu names.
- **Settings.** LiDAR mode (not photo mode / photogrammetry). The finest resolution the app
  offers that still keeps up while you walk (5–10 mm in apps that let you choose). A range limit,
  if the app has one, of at least 3 m, so that the floor of a 1.5–2 m deep trench is reached from
  the edge. Leave smoothing and mesh simplification off or low: they round the edges that the
  analysis measures.
- **Scale and check object.** Lay a 1 m folding rule (Zollstock) flat on the ground next to the
  trench, fully open, where the scan will see it. After processing, measure it in the scanning
  app or in a point-cloud viewer such as CloudCompare (open `classified.ply` from the output
  folder): if it is not 1.00 m (±1–2 cm), the units or the scan are wrong. Pipes of known size (DN110,
  DN160 …) are a second check.
- **Control points (optional).** For a georeferenced result, mark 4–6 points around the trench
  (spray paint, nails) and measure them with GNSS/RTK or a total station. See
  [GEOREFERENCING.md](GEOREFERENCING.md).
- **Light and surface.** Overcast daylight is ideal. Bright direct sunlight shortens the LiDAR
  range and the camera tracking needs some light and texture, so dusk is worse than noon shade.
  Standing water, black or wet surfaces return few points: pump water out if the site allows it,
  otherwise expect the floor under water to be missing.

## 2. Walking pattern

1. **Start on the ground**, 1–2 m from the trench, phone pointing at the ground, so that the app
   locks onto the ground first. Keep at least 1 m of ground on both sides of the trench in the
   scan: the depth is measured from it.
2. **First pass along one side**, slowly (about one step per second), phone tilted about 45° down
   towards the far wall and the floor. Sweep gently across the trench so that both wall feet and
   the floor are seen; the near wall is mostly hidden from this side.
3. **Round the end** of the trench (or the pit), capturing the end wall.
4. **Second pass back along the other side**, now aiming at the wall you could not see before.
5. **Fill the holes**: hold the phone over the trench (from a safe position, at arm's length, with
   the strap on) for pipes, the space under them and the corners, and capture the folding rule.

Keep moving smoothly, avoid fast turns (they cause tracking drift), and keep the trench and some
ground in view at all times. Scan long trenches in sections of 20–30 m, overlapping by a few
metres: drift grows with length and is not corrected by TrenchTwin.

## 3. Which export to choose

| Export | Use it? | Notes |
| --- | --- | --- |
| **PLY point cloud** | best | metres, keeps colours; binary or ASCII |
| **LAS / LAZ** | yes | needs `pip install "trenchtwin[las]"` |
| **OBJ mesh** | yes | vertices are used; textures and faces are ignored |
| **PLY mesh** | yes | vertices are used |
| XYZ / TXT / CSV / PTS | yes | text point clouds |
| USDZ, GLB/GLTF, FBX, STL | no | convert to PLY or OBJ first |

Prefer the densest export the app offers (no decimation). Coordinates may be y-up (ARKit, the
default of phone apps) or z-up, in metres, centimetres or millimetres, around any origin:
TrenchTwin detects the up axis and the units from the geometry. Files that carry a CRS (for
example a LAS from a survey workflow) are taken as z-up metres as they are.

## 4. Process the scan

```bash
trenchtwin process "Scan 3.ply" --out out/scan3
```

The first lines say how the file was read; for the demo scene written as a y-up ARKit PLY:

```text
Reading Scan 3.ply…
  225,994 points; up +y (detected, confidence 0.98); units m (detected, confidence 1.00)
```

If a line starting with `Warning:` follows, or the result looks wrong (a depth near zero, the
trench lying on its side, the folding rule 1000 m long), set what the file holds explicitly:

```bash
trenchtwin process "Scan 3.ply" --out out/scan3 --up-axis y --units m
trenchtwin process scan.xyz --out out/scan --up-axis -z
```

`--up-axis` takes `auto x y z -x -y -z` (and `+x +y +z`, as the detection line prints them),
`--units` takes `auto m cm mm`. When the geometry does not show the up axis or the units, the
run stops before any analysis with a message naming the option to set; it never guesses. A
scan whose size no trench can have (10 km long, 1 mm deep) is rejected the same way instead of
producing numbers.

With control points (local `x, y, z` in TrenchTwin's z-up metre frame, as in the `classified.ply` of a run
without control points):

```bash
trenchtwin process scan.ply --out out/scan --crs EPSG:25832 --control-points marks.csv
```

Through the API (`trenchtwin serve`), the same options are form fields:

```bash
curl -F file=@"Scan 3.obj" -F up_axis=auto -F units=auto http://127.0.0.1:8000/api/scans
```

The scan summary's `input` member reports what was detected (see [api.md](api.md)).

## 5. After processing

- Check the detection line and any warnings, then the length of the folding rule.
- Open `report.html`: depth, width, volume, pipes and the QA checks.
- If the analysis reports that the depth could not be measured, check that the scan shows the
  floor along the whole trench and at least 1 m of ground on both sides.

## How reliable is the detection?

- **Up axis.** The trench floor decides: it is the only flat surface with walls rising on two
  opposite sides, and only the vertical axis shows it. Among the directions that show the floor,
  the one along which the scan is a single-layer height field wins, snapped to a coordinate
  axis within 12° (phone apps align their frame with gravity, so a sloping street does not tilt
  the result). The floor also says which way is up; apps write a positive up axis, so that is
  assumed unless the geometry clearly says otherwise.
- **Façades and walls.** A house façade or a garden wall seen face-on is as large and flat as
  the ground of a house-connection scan, so flatness alone cannot tell it from the ground; the
  trench floor can. With the floor in the scan, façades across the end of the trench or beside
  it (1–5 m high, with or without ground behind them) are handled; without a visible floor
  (a corner of two walls, a scan of the street only) the run stops and asks for `--up-axis`.
- **Units.** Point spacing, size and relief (the depth with the ground beside it) are compared
  with what a phone trench scan looks like in m, cm and mm; metres win whenever plausible. When
  two units fit almost equally well (a dense, shallow scan reads like a sparse, deep one ten
  times larger) the run stops and asks for `--units`.
- **What was tested.** Synthetic trenches written in every orientation, unit, origin and file
  type, as meshes, and with façades, spoil heaps and a parked van
  (`tests/io/test_io_phone_exports.py`, `tests/io/test_io_orient.py`: identical measurements),
  not a corpus of real app exports. A large flat-topped object beside the trench (a parked van)
  makes up and down ambiguous: the positive axis is kept and a warning asks for `--up-axis`.

---

## Resumen en español

**Seguridad:** nunca entre en una zanja sin entibar ni se asome a un borde socavado; escanee
siempre desde fuera, con chaleco, casco si se exige y correa en el móvil. Siga las normas de la
obra y del responsable de seguridad.

1. **Preparación:** iPhone/iPad Pro con LiDAR; app de escaneo LiDAR (3D Scanner App, Scaniverse,
   Polycam) en modo LiDAR, resolución fina (5–10 mm), alcance ≥ 3 m, sin suavizado. Coloque un
   metro plegable de 1 m abierto en el suelo como objeto de control.
2. **Recorrido:** empiece sobre el terreno, a 1–2 m de la zanja; recorra un lado despacio con el
   móvil inclinado unos 45° hacia la pared opuesta y el fondo, rodee el extremo y vuelva por el
   otro lado. Incluya al menos 1 m de terreno a ambos lados. Tramos de 20–30 m como máximo.
3. **Exportación:** nube de puntos PLY (preferida), LAS/LAZ u OBJ. No USDZ/GLB/FBX/STL.
4. **Procesado:** `trenchtwin process "Scan 3.ply" --out out/scan3`. El programa detecta el eje
   vertical (y-up de ARKit, z-up, invertido) y las unidades (m, cm, mm) y dice con qué confianza.
   Si aparece un `Warning:` o el resultado no es plausible, indíquelos con `--up-axis y` y
   `--units m`. Si la geometría no decide (p. ej. sin fondo de zanja visible, solo fachadas), el
   programa se detiene y pide `--up-axis` o `--units` en lugar de adivinar. Una fachada junto a
   la zanja no es problema mientras el fondo de la zanja esté en el escaneo.
5. **Comprobación:** mida el metro plegable en `classified.ply` (p. ej. con CloudCompare; debe
   dar 1,00 m) y revise `report.html`.
