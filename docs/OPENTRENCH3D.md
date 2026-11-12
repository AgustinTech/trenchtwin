# OpenTrench3D comparison

We use the public [OpenTrench3D v8 dataset](https://www.kaggle.com/datasets/hestogpony/opentrench3d)
under CC BY-NC 4.0. These are smartphone photogrammetry captures. The evaluation measures utility
point segmentation. Pipe diameters, cover and positions need independent survey measurements.

The [authors' paper](https://openaccess.thecvf.com/content/CVPR2024W/USM/papers/Hansen_OpenTrench3D_A_Photogrammetric_3D_Point_Cloud_Dataset_for_Semantic_Segmentation_CVPRW_2024_paper.pdf)
reports 76.5% four-class mIoU for PointVector across the five water-area folds. TrenchTwin outputs a
single utility class, so this comparison combines reference classes 0, 1 and 3 as utility, uses
class 2 as excavation, and excludes reference class 4. It reports utility IoU (intersection divided
by union) rather than averaging per-class IoUs. A direct head-to-head with PointVector requires its
predictions on the same vertices. The [official repository](https://github.com/SimonBuusJensen/OpenTrench3D)
provides the dataset and published results. No trench-trained weights were found there.

## Split

Only `Heating_Area_1/Area_1_Site_2_part_3.ply` and `Water_Area_3/Area_3_Site_02.ply` were used to
train the CPU baseline. Both had already informed the TrenchTwin detector. The three test scans
were selected before scoring, taking the first site and part by numeric filename order from each
area below with a 75 MB limit per file. These are three sites, sampled one capture per site.

The entries below are relative to `OpenTrench3D/OpenTrench3D/` in the Kaggle archive.

| Test PLY | SHA-256 |
|---|---|
| `Heating_Area_2/Area_2_Site_1_part_1.ply` | `cd8c3ae0348b4e52e81818e0ac842bc3c40722c1232c6442c21e81baf180ddb5` |
| `Water_Area_4/Area_4_Site_01.ply` | `8480db5f74dee5e5cb7f8e9a18edf050d3cbd20b09cf2b7fbf1f75416f426903` |
| `Water_Area_5/Area_5_Site_01.ply` | `bc22c90c11c7c22d99143c91504b47c7a80df92db9ad05d44687f613825fdb18` |

## Results

| Test capture | Utility points | TrenchTwin precision / recall / IoU | CPU baseline precision / recall / IoU |
|---|---:|---|---|
| Heating Area 2 | 223,885 | — / 0.00% / 0.00% | 27.86% / 67.96% / 24.63% |
| Water Area 4 | 125,683 | 98.44% / 44.91% / 44.60% | 25.53% / 50.30% / 20.39% |
| Water Area 5 | 128,943 | — / 0.00% / 0.00% | 29.48% / 69.67% / 26.13% |
| Pooled counts | 478,511 | 98.44% / 11.80% / 11.77% | 27.78% / 63.78% / 24.00% |

TrenchTwin recovered three runs in Water Area 4 and found no supported run in Water Area 5. In
Heating Area 2 the analysis stops with "no trench found: degenerate footprint" (before the ground
surface below it skipped fitting there). Dashes denote undefined precision with zero positive
predictions. TrenchTwin matched 56,449 utility points with 893 false positives. Before the per-wall geometry
engine was merged it recovered one of those runs (14,717 points, 14 false positives). The merged
straight-pipe search rejects a cylinder with a 10 cm or wider core that encloses observed points
(over 2% of its surface count) and labels only the pipe's surface layer. Both rules were set after
inspecting Water Areas 1 and 4, so neither capture is held out for them. The CPU baseline matched 305,206
utility points with 793,308 false positives. The CPU baseline stays in the research script. It
produces candidate points and has no cylinder fitting or geometry export.

The ground around the opening is one surface: a plane plus a smooth height field on cells of
0.2 m or more, started from the upper envelope of the scan without random sampling, and kept as a
plane unless the ground spreads over 1.25 times as much about the plane as about the surface. The
trench frame therefore
no longer depends on the seed; the pipe search still samples circles at random. Over seeds 0–7,
Water Area 4 matched 56,449 utility points at every seed, and Water Area 5 and Heating Area 2 none.

### Plane and surface ground

Until this surface, the ground was one plane fitted by random sampling. In these captures, which
frame the trench closely, the ground around the opening is small and uneven (one side of Water Area 1
lies 0.6 m higher, and Heating Area 1 is a bent, V-shaped trench), and the plane, the frame and the
pipes found changed with the seed. The surface was designed and tuned on the development captures
(Heating Area 1, Water Areas 1–3); the test captures were then scored once with the code fixed. That
scoring was run twice, because the evaluation script stopped at the Heating Area 2 error; the code
was not changed between the runs.

Precision / recall at the default seed, and over seeds 0–7 with the counts summed over the eight
runs (in brackets: seeds at which anything was found):

| Capture | Plane, seed 0 | Surface, seed 0 | Plane, seeds 0–7 | Surface, seeds 0–7 |
|---|---|---|---|---|
| Heating Area 1 (dev) | — / 0.00% | 88.05% / 33.43% | 99.44% / 12.10% (4) | 92.86% / 32.68% (8) |
| Water Area 1 (dev) | — / 0.00% | — / 0.00% | 88.05% / 29.01% (6) | — / 0.00% (0) |
| Water Area 2 (dev) | 98.69% / 11.77% | 98.68% / 11.83% | 98.69% / 11.77% (8) | 98.68% / 11.83% (8) |
| Water Area 3 (dev) | 94.56% / 31.22% | 94.59% / 31.32% | 94.51% / 23.41% (6) | 94.45% / 23.56% (6) |
| Development pooled | 95.40% / 3.32% | 88.84% / 29.06% | 96.54% / 14.51% | 93.11% / 27.83% |
| Heating Area 2 (test) | — / 0.00% | stops: no trench | — / 0.00% (0) | stops: no trench (0) |
| Water Area 4 (test) | 98.62% / 44.17% | 98.44% / 44.91% | 98.63% / 42.67% (8) | 98.44% / 44.91% (8) |
| Water Area 5 (test) | — / 0.00% | — / 0.00% | 92.36% / 2.13% (4) | — / 0.00% (0) |
| Test pooled | 98.62% / 11.60% | 98.44% / 11.80% | 98.30% / 11.78% | 98.44% / 11.80% |

On the development captures recall over the eight seeds roughly doubled, all of it in Heating Area 1,
which now finds pipes at every seed. Its false positives vary from 453 to 94,553 points with the
seed of the pipe search, most of them from a run fitted over the 966,000-point mass described below.
Water Area 1 lost every run it found at six seeds: it is a pit about as wide as it is long, its axis
now lies at 174°, and no run is found along it (turned by 90°, the search finds three runs with
41,362 utility points and 29,404 false positives). Water Area 3 still finds nothing at two seeds. On
the test captures recall did not rise: Water Area 4 gained 0.7 points of recall at the default seed (2.2 over the eight seeds) and
no longer depends on the seed,
Water Area 5 lost the run (5,475–5,503 points) it found at four seeds, and Heating Area 2 now stops
with an error instead of returning an analysis without pipes. The test captures were not inspected
to find out why.

### Why annotated runs are missed

Each annotated utility run of the four development captures (Heating Area 1, Water Areas 1–3) was
traced through the pipe search at the default seed, with the plane ground. The test captures were
not inspected.

| Capture | Found | Missed run | Where it is lost |
|---|---|---|---|
| Water Area 1 | nothing | small pipe on the floor (21,600 points) | no sampled circle lands on it |
| Water Area 1 | | two flat or inclined masses | rejected: not cylinders |
| Heating Area 1 | nothing | three runs crossing at 74–88°, 0.26–0.42 m below ground | no sampled circle lands on them |
| Heating Area 1 | | a 966,000-point mass | 26% of it lies inside the trench |
| Water Area 2 | 61 mm pipe | a flat object 30 cm wide | fits a 1.1 m circle, then fails the support test |
| Water Area 2 | | a run on the floor by the wall, half outside the trench | fails the support test |
| Water Area 3 | 172 mm pipe | a pipe in the wall face at mid-height | the refined radius runs away |
| Water Area 3 | | a flat object | fails the coverage and support tests |

With the plane ground, over seeds 0–7, most of the variation in Heating Area 1 and Water Area 1
came before the pipe search. The tilt of the ground plane varied from
0.9° to 9.9° in Heating Area 1 and from 6° to 31° in Water Area 1, and the trench heading with it
(43–79° and 85–101°). The ground scatters 48–92 mm about that plane, against 9–22 mm of scan noise.
Water Areas 2 and 3 kept one frame at every seed. Where the frame is right, false fits on the banks
set the limit. Their rms error (15.2–19.5 mm, one at 9.9 mm) overlaps that of the true pipes
(5.2–15.3 mm), so the fit residual cannot tell them apart, nor can its ratio to the scan noise.

These changes were measured on the four development captures over seeds 0–7, and none was adopted:

- **Searching the 3D-connected parts of a blob after its last failed extraction**, on a random
  stream of its own:
  - At 8 cm cells it added 101,651 utility points without false positives in Heating Area 1 at one
    seed, and the Water Area 3 pipe at another. Nothing changed elsewhere.
  - At 5 cm cells it also added 78,668 points in Heating Area 1 at two more seeds. It added 25,546
    false positives there at a third seed, and 11,257 in Water Area 1.
  - At 10 cm cells it added nothing.

  A gain that only one cell size gives does not fix a cause. Sharing the search's random stream
  instead moved later draws, and that alone added 13,436 false positives in Water Area 1.
- **More circle hypotheses** brought Heating Area 1 nothing at seeds 1, 2 and 5. Water Area 1 gained
  about 13,000 false positives at seed 6. This held for 2,000 extra circles drawn near a first point
  and for 6,000 circles instead of 2,000 drawn anywhere.
- **3,000 ground planes instead of 300**, with the current rule for choosing among them:
  - The plane steadied: Water Area 1 tilted 6.4–9.4°.
  - Heating Area 1 found pipes at seven seeds instead of four (266,007–483,637 points), but with up
    to 60,933 false positives.
  - Water Area 1 then had 25,142–61,716 false positives at every seed (0–331 before, except 15,964
    and 22,752 at two seeds).

On the ARM64 Mac, TrenchTwin's median analysis times were 204, 414 and 239 ms over nine runs
per scan. The searches for pipes crossing the trench (across it and at 45° either side) found
nothing new on these scans; before the first of them was added the times were 220, 290 and 136 ms,
and before the per-wall geometry merge 161, 120 and 90 ms. The CPU baseline took 0.43–0.64 s per
scan for one run of feature extraction and inference.
With the ground surface the medians over seeds 0–7 were 71 ms in Heating Area 2 (the analysis stops
early), 428 and 304 ms, against 220, 418 and 270 ms with the plane measured the same way; on the
development captures 857, 423, 281 and 306 ms against 523, 387, 214 and 333 ms (Heating Area 1,
Water Areas 1–3).
The timings exclude reading and writing PLY files.

## Reproduce

Place the five PLYs in a local `out/opentrench/` directory with the filenames used below. Preserve
separation by area for future experiments. The CPU baseline uses RGB, two neighbourhood sizes and
ExtraTrees on 2 cm voxels. It uses labels only during training and scoring, and maps the predictions
back onto the original vertices before writing a separate PLY. Its only extra dependencies are for
this script.

```bash
data=out/opentrench
deps=out/opentrench-deps
uv pip install --python .venv/bin/python --target "$deps" 'scikit-learn==1.7.2'
PYTHONPATH="$PWD/$deps:$PWD/src" .venv/bin/python scripts/opentrench_baseline.py \
  --train "$data/Area_1_Site_2_part_3.ply" "$data/Area_3_Site_02.ply" \
  --test "$data/Area_2_Site_1_part_1.ply" "$data/Area_4_Site_01.ply" "$data/Area_5_Site_01.ply" \
  --out "$data/predictions"

.venv/bin/python -m trenchtwin.bench --repeats 9 --json "$data/comparison.json" \
  --opentrench "$data/Area_2_Site_1_part_1.ply" \
  --opentrench-predictions "$data/predictions/pred_Area_2_Site_1_part_1.ply" \
  --opentrench "$data/Area_4_Site_01.ply" \
  --opentrench-predictions "$data/predictions/pred_Area_4_Site_01.ply" \
  --opentrench "$data/Area_5_Site_01.ply" \
  --opentrench-predictions "$data/predictions/pred_Area_5_Site_01.ply"
```

Omit `--opentrench-predictions` to score only TrenchTwin. To score another model, pass one
prediction PLY per reference in the same argument order. The PLY must contain the reference's
exact vertex coordinates in their original order and the model's predictions encoded with the
OpenTrench3D class IDs. TrenchTwin export labels use a different set of IDs.

## First guided experiment

At commit `234baa1`, `--opentrench-guided` tested 18 horizontal directions on predicted points
below the rim when standard analysis reported zero pipes. On an unmasked 2 cm sample, a fitted
cylinder needed few interior points, radial normals, and a crown and both flanks supported
together in at least five of eight longitudinal intervals. The benchmark kept at most one candidate.

| Capture | Outcome | Added true / false positive points | Guided search |
|---|---|---:|---:|
| Heating Area 2 (development) | No proposed cylinder | 0 / 0 | 0.68 s |
| Water Area 4 (development) | Existing fit retained | 0 / 0 | — |
| Water Area 5 (development) | One candidate accepted | 17,313 / 615 | 0.50 s |
| Water Area 2 (held out) | No proposed cylinder | 0 / 0 | 0.44 s |

The added points in Water Area 5 have 96.57% precision and recover 13.43% of the annotated utility
points in that scan. Timings are single searches on an ARM64 Mac and exclude the model's feature
extraction, inference and PLY I/O. Rotating that same cloud and keeping the hints aligned gave a
candidate at 0°, 43° and 91° and abstention at 17°. Recovery depends on scan orientation.

Water Area 2 was selected before scoring as the first numbered file below 75 MB in that area.
Its archive entry is `Water_Area_2/Area_2_Site_01.ply` under the same prefix as above. Its SHA-256
is `3fb03dcbcb18ae14a50a426824d6e268c7808b13117f64ac687a53a1aba3a9ed`. Use the same two training PLYs
with this scan as `--test`, then pass its reference and prediction PLYs to the benchmark with
`--opentrench-guided`. The classifier correctly proposed 61,402 of its 84,432 utility points.
All of those passed the rim cut, but the cylinder search supplied no candidate for verification.
The rules were frozen before this evaluation. A post-test PCA on the annotated main-utility
points found that their dominant spatial direction is 71° above horizontal. This describes the
distribution of that class across the scan and motivates testing local axes in 3D on an
additional untouched site.

## Local 3D axes

The current `--opentrench-guided` option estimates a cylinder axis from the surface normals in
each local neighbourhood of predicted utility points. The normal directions also give an initial
cross-section centre. The search refines each hypothesis on nearby original points and extends
it across contiguous surface support. The final check uses an unmasked sample, requires three
parts of the same arc in at least five of eight intervals, and compares the cylindrical fit with
two planes on the same points. Two planes with less than half the cylinder's squared residual
reject the candidate. This rule addresses the floor-wall and wall-wall corners observed in
synthetic empty trenches. The benchmark keeps at most one candidate and reports `guided_fallback`.
The REST API and engineering exports use the standard analysis.

| Capture | Previous guided true / false positive points | Local 3D true / false positive points |
|---|---:|---:|
| Heating Area 2 | 0 / 0 | 39,097 / 112 |
| Water Area 4 | 14,717 / 14 | 14,717 / 14 |
| Water Area 5 | 17,313 / 615 | 17,871 / 305 |
| Water Area 2 (previous holdout, now development) | 0 / 0 | 3,852 / 0 |
| Water Area 1 (new holdout) | 0 / 0 | 17,153 / 23 |

After the per-wall geometry engine was merged, the standard analysis fits one run in Water Area 2
(9,939 / 132 points), so the guided search is no longer attempted there. The other guided results
stay within 0.3% of the table: 39,118 / 112 in Heating Area 2, 17,871 / 305 in Water Area 5 and
17,432 / 23 in Water Area 1.

Water Area 1 was selected before scoring as the first numbered file below 75 MB in that area.
Its archive entry is `Water_Area_1/Area_1_Site_01.ply` under the same prefix as above. SHA-256
`e3efef2e8850c46f2e2f82e8e83b465d9fec9982ea9c873061e1907b14591988`. The rules were frozen before
evaluating the held-out scan. Both variants used the same prediction PLY from the same CPU model.
The local search recovered one run with 99.87% point precision and 13.65% point recall. The external
classifier alone recovered 60.10% of the annotated utility points with 36.75% point precision.
On the Mac, the respective guided searches took 0.68 s and 0.89 s in single runs, excluding model
inference and file I/O. Water Area 4 had an existing standard fit, so both variants kept it.

The local search recovered a candidate in Water Area 5 at 0°, 17°, 43° and 91° of yaw. Point
precision ranged from 96.82% to 98.62% across those four rotations. The 62° and 90° elevation
regressions use synthetic pipes with known axes. The real-scan scores are segmentation metrics.

To reproduce the holdout, run the same training command above with `Area_1_Site_01.ply` as `--test`,
then score the aligned PLY pair with the current CLI:

```bash
python -m trenchtwin.bench --opentrench-guided --repeats 7 \
  --opentrench out/opentrench/Area_1_Site_01.ply \
  --opentrench-predictions out/opentrench/predictions/pred_Area_1_Site_01.ply \
  --json out/opentrench/axis3d-holdout.json
```
