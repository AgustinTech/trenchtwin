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

| Test capture | Utility points | TrenchTwin precision / recall / IoU | CPU baseline precision / recall / IoU | Combined (research) precision / recall / IoU |
|---|---:|---|---|---|
| Heating Area 2 | 223,885 | — / 0.00% / 0.00% | 27.86% / 67.96% / 24.63% | 51.40% / 76.77% / 44.48% |
| Water Area 4 | 125,683 | 97.46% / 43.78% / 43.29% | 25.53% / 50.30% / 20.39% | 94.65% / 78.76% / 75.40% |
| Water Area 5 | 128,943 | 66.24% / 61.08% / 46.58% | 29.48% / 69.67% / 26.13% | 84.36% / 71.88% / 63.43% |
| Pooled counts | 478,511 | 76.29% / 27.96% / 25.72% | 27.78% / 63.78% / 24.00% | 66.24% / 75.98% / 54.77% |

TrenchTwin recovers three runs in Water Area 4, four in Water Area 5 (one of them, 73 mm, on
excavation: 19,205 false positives) and none in Heating Area 2. The dash denotes undefined precision
with zero positive predictions. TrenchTwin matches 133,781 utility points with 41,570 false
positives. The combined column was not rerun since the pipe search sized its bands from the scan
noise (see Inlier bands from the scan noise). Before that, TrenchTwin recovered nothing in Water
Area 5 and matched 57,150 utility points with 1,725 false positives, the same at seeds 0–7 (Water
Area 4 97.07% / 45.47% / 44.86%; pooled 97.07% / 11.94% / 11.90%). Before the stretch search and the
end-wall rule (see Missed utility points on the 197 development-area captures) it also recovered
two runs in Heating Area 2 (66,937 points, 100.00% / 29.90% / 29.90%; pooled 98.63% / 25.93% /
25.84%), and the combined column then read 84.76% / 30.43% / 28.85% there (pooled 88.12% / 54.29% /
50.59%). Rerun with the current labels, it is unchanged in Water Areas 4 and 5; in Heating Area 2
it now matches 171,882 utility points with 162,511 false positives, all from the classifier. Before the per-wall geometry engine was merged it recovered one run in Water Area 4 (14,717
points, 14 false positives). The merged straight-pipe search rejects a cylinder with a 10 cm or
wider core that encloses observed points (over 2% of its surface count) and labels only the pipe's
surface layer. Both rules were set after inspecting Water Areas 1 and 4, so neither capture is held
out for them. Since the enclosure test was scored on every development-area capture (below), it
counts only the inner half of the radius, unless the cylinder is seen by its crown alone. The CPU
baseline matched 305,206 utility points with 793,308 false positives. The CPU baseline stays in
the research script. It produces candidate points and has no cylinder fitting or
geometry export.

### Learned utility segmentation (optional)

TrenchTwin's pipe search finds about a quarter of the annotated utility points (the sections
below). The dataset paper's point networks label most of them, so the analysis can take its
utility labels from a point network instead: `trenchtwin.core._segnet`, a PointMetaBase-style
encoder-decoder in plain PyTorch (2 cm voxels, then grids of 4, 8, 16 and 32 cm, 16 neighbours,
widths 32 to 512). Neighbourhoods are computed on the CPU, so it needs no compiled operators.
`scripts/opentrench_segment.py` trains it: 3,000 steps of four 40,000-voxel tiles (half of them
centred on a utility voxel; rotated, scaled and colour-jittered), five classes, AdamW with a
one-cycle schedule, about 15 minutes on the GPU of an Apple M5 Pro (MPS). It is enabled by
`AnalysisConfig.segmentation_weights` (`pip install -e ".[learned]"`) and needs RGB. The points
the network marks are labelled utility; points of a fitted pipe that it does not mark take the
label they would have without that pipe. Pipe geometry still comes from the fitted cylinders.
The HTTP API does not let a client choose the weights file.

Development: trained on 157 of the 197 development-area captures, with every fifth capture of
each area held out (40 captures: other sites of the same areas, so not independent of them).
Pooled over the 40:

| Utility labels | IoU | Precision | Recall |
|---|---:|---:|---:|
| TrenchTwin pipe search | 23.50% | 86.90% | 24.36% |
| Network, probability ≥ 0.5 | 83.68% | 89.61% | 92.67% |
| Network or a fitted pipe, ≥ 0.5 | 81.86% | 86.96% | 93.30% |
| Network, ≥ 0.6, through the analysis | 84.37% | 92.71% | 90.36% |

The fitted pipes added more false utility points than they recovered, hence the network alone.
The threshold was chosen on these captures: 0.55 to 0.65 give 84.1–84.5% (0.6: 84.48% for the
network alone).

Test: a model trained the same way on all 197 development-area captures, scored once through
the analysis on the 113 test-area captures:

| Analysis | IoU | Precision | Recall | Mean over areas | Heating Area 2 | Water Area 4 | Water Area 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TrenchTwin pipe search | 26.11% | 85.23% | 27.35% | 26.35% | 28.70% | 17.81% | 32.53% |
| With the learned segmentation | 81.76% | 92.66% | 87.42% | 81.82% | 81.04% | 80.99% | 83.43% |
| With the 9,000-step `--lidar` model (below) | 83.47% | 94.47% | 87.76% | 83.49% | 78.87% | 84.73% | 86.88% |
| With the 18,000-step `--lidar` model (below) | 85.22% | 94.35% | 89.80% | 85.21% | 80.51% | 86.99% | 88.13% |
| With the 36,000-step `--lidar` model (below) | 85.84% | 95.23% | 89.69% | 85.82% | 81.40% | 87.48% | 88.59% |

The analysis then took 646 s of CPU time over the 113 captures instead of 243 s (inference on the
CPU, one thread per capture), 690 s with the 9,000-step model and the pipes fitted to its
points (below), 703 s with the 18,000-step model and the pipes fitted then, 854 s with the
36,000-step model and the utility parts, 1,039 s with the pipes following bends and cut where
the network does not back them, and 1,108 s with the pipes as they are fitted now.
The paper's figures are per class on another split (fine-tuned on
Heating Area 1, tested on Heating Area 2: PointVector 86.7% Main Utility IoU), so they are not
directly comparable. One training seed was measured. The training data is CC BY-NC 4.0, so are
the weights; they are not in the repository (28 MB) and are reproduced with the script. The
network was trained on photogrammetry with colour; phone LiDAR scans are not validated.

#### Phone-LiDAR-like captures (simulated)

The TrenchTwin app captures ARKit LiDAR depth (every second pixel of the depth map, 0.3–3.5 m,
high confidence only, 10 Hz), colours each point from the camera image and merges them into
1 cm voxels (`ios/Packages/TrenchTwinKit`). No annotated phone-LiDAR trench captures were
available, so held-out captures were degraded towards such scans on their 2 cm voxels and
voxelised again: depth noise, smoothing (the low-resolution depth sensor's maps are
interpolated), holes, a layer repeated off by tracking drift, colour from a misregistered pixel
and another exposure. "Moderate" combines 10 mm noise, 3 cm smoothing, 20 % holes, a 1 cm
layer, colour 2 cm off and ±20 % exposure; "severe" 15 mm, 4 cm, 30 %, 2 cm, 3 cm and ±30 %. The
model above lost most under noise and colour, so a second one was trained with such
degradations (`train --lidar`: each tile degraded with probability 0.7; holes, smoothing,
misregistered colour, exposure and depth noise each with its own probability and a random
strength up to about the severe level, the repeated layer not; the threshold stayed 0.6,
its best within 0.1 points on the held-out captures).

| Captures, utility IoU | Model above | Trained with `--lidar` | `--lidar`, 9,000 steps | `--lidar`, 18,000 steps | `--lidar`, 36,000 steps |
|---|---:|---:|---:|---:|---:|
| 40 held-out development captures, full resolution | 84.48% | 81.79% | 87.29% | 89.27% | 92.01% |
| same, degraded: none (voxelised again) | 79.95% | 82.09% | 87.40% | 89.64% | 91.43% |
| same, 10 mm depth noise | 62.90% | 80.84% | 85.90% | 88.15% | 90.30% |
| same, colour 2 cm off and ±20 % exposure | 65.61% | 81.39% | 86.10% | 89.19% | 91.10% |
| same, moderate | 52.87% | 78.25% | 80.37% | 85.37% | 88.60% |
| same, severe | 44.83% | 73.65% | 79.19% | 80.89% | 84.58% |
| 113 test captures, through the analysis | 81.76% | 79.76% | 83.47% | 85.22% | 85.84% |
| same, degraded: none (voxelised again) | 74.82% | 80.06% | 83.10% | 84.08% | 85.57% |
| same, 10 mm depth noise | 46.43% | 77.75% | 81.28% | 83.00% | 84.41% |
| same, colour 2 cm off and ±20 % exposure | 63.39% | 79.57% | 79.56% | 82.96% | 85.23% |
| same, moderate | 42.01% | 75.02% | 76.07% | 79.54% | 81.88% |
| same, severe | 23.00% | 67.50% | 52.04% | 63.55% | 73.72% |

Training three times as long (9,000 steps, about an hour; third column) raised the held-out
captures' utility IoU by 5.5 points and the test captures' by 3.7, and kept most of it under the
simulated degradations, except on the severe level of the test captures: 52.04% (61.95%
precision) against 67.50%, while the held-out captures gave 79.19% there. One run of each model
was trained, so whether the longer training or that run loses there is not known. Twice as long
again (18,000 steps, fifth column) added 2.0 points on the held-out captures and 1.8 on the test
captures, and 63.55% (80.03% precision) on their severe level, still under the 3,000-step
model's 67.50%. Twice as long again (36,000 steps, the production model, last column) added
2.7 points on the held-out captures (all four areas up, but 11 of the 40 captures lower, Water
Area 1 Site 66 by 8.3 points: 85.15% to 76.83%; averaging it with the 18,000-step network did
not undo that) and 0.6 on the test captures (but 37 of the 113 captures lower, Heating Area 2
Site 11 by 13.0 points), and 73.72% (89.38% precision) on their severe level, above the
3,000-step model's 67.50%. That recipe was chosen on the held-out captures before the test
captures were scored. The pipe-surface figures below name the model they use.

Each test row was scored once, with every model trained on all 197 development captures; the
`--lidar` model reaches 93.1% precision and 84.8% recall through the analysis. Smoothing, holes
and the repeated layer changed the first model's held-out score by under 2.1 points each. The
degradations are a simulation written for this comparison, not measured phone scans: real
captures may differ in ways it does not model (occlusion by the operator, reflective or wet
pipes, ARKit's own depth filtering).

#### Pipes fitted to the segmented points

The network labels points, but the reported pipes (diameter, cover and run in the PDF and DXF)
came from the pipe search alone, whose cylinders lay within 3 cm of 27% of the annotated
utility points of the held-out captures. With the segmentation on, the analysis also fits
cylinders to the network's utility points (2 cm voxels) that no found pipe explains
(`core/_segpipes.py`). Each connected group (4.5 cm links) gets up to 16 cylinders, one after the
other, each the better of two fits: one from the principal axis of the voxels left (starting
from the circle of all of them and of each half across it), and one from 300 two-point
hypotheses with their surface normals (RANSAC, as in Schnabel et al. 2007), which separates pipes
lying side by side. A fit is kept with at least 60 voxels within 1 cm of its surface (in their
largest run, gaps under 0.3 m) that cover a quarter of the surface over their arc and run, a run
longer than its diameter and 0.25 m, voxels on at least three 30° sectors and, for a run under
0.4 m, at least 150 voxels; a group is left after three fits in a row that are no pipe. A
cylinder whose axis passes inside another pipe within that pipe's run (closer than 0.8 of the two
radii) replaces it, a pipe of the search included, when 1.5 times as many marked voxels lie
within 1 cm of its surface, and is dropped otherwise; then only the voxels within 3 cm of the
pipes that beat it leave the group, and the rest (a pipe that runs on past them) are fitted
again. Then each pipe is fitted again to the marked voxels within 10 cm of its surface along its
run, and replaced by that fit when it overlaps the pipe and 1.1 times as many marked voxels lie
on its surface. The marked voxels no pipe explains yet (within 3 cm of its surface) are then
grouped and fitted the same way, up to three times. Each pipe is then cut into pieces of at
most 0.5 m and replaced by them when a
piece fitted again to the marked voxels near it has 1.15 times as many on its surface (a
sagging or bending pipe or cable is no straight cylinder over its run); it is followed past
each end, 0.5 m at a time, while the marked voxels there form a pipe that passes inside that
carried-on piece and overlaps no other pipe; and its run is carried on in 0.1 m steps, at most
0.5 m past each end and not into another pipe, while the marked voxels within 1 cm of its
surface fill 4 of 12 sectors of 30° with 2 voxels each. Before it is carried on, its axis follows
the marked voxels: in 15 cm windows along its run the circle of its radius moves onto the voxels
within 8 cm of its surface, twice over, and the pipe becomes the polyline through those centres
(straight within 2 cm) when 1.02 times as many marked voxels lie on it. After that it is carried on
in 0.2 m steps, up to 15 per end and up to the next pipe, while the circle moved onto the voxels
ahead shifts under 4 cm, they span 4 sectors of 30° and half the voxels within 10 cm outside the
circle are on it. Marked voxels still unexplained are split along their principal axis into tubes
(85% within 2 cm of a circle over 4 sectors, at least 12 cm and 1.5 radii long); only tubes off
every pipe are kept, in chains of at least 0.3 m whose farthest ends are at least half the chain's
length apart (tubes zigzagging over a flat object are no cable). Last, the pieces that were not fitted
again and still continue one another on the same cylinder are reported as one pipe: they cover
the same surface. Fits at the trench rim (as for the
search) are dropped only on fewer than 500 voxels, judged before they are cut into pieces. A pipe
of the search is kept only where the network marks at least half of the points within 3 cm of
its surface along its run. Each reported pipe then loses its 5 cm pieces where under 53% of the
surface points only that piece explains (at least 4) reach a network probability of 0.5, the
weakest 15% of them at a time; one dropped piece does not split a pipe, a longer stretch does. The rule that a crossing fit needs 1.5 times the marked voxels also
drops real branches: in Water Area 3 Site 51 the fit finds a riser first (26 mm radius, 1.5 m),
and the pipe it meets (85 mm, 1.1 m) crosses it with fewer marked voxels, so that pipe is
reported only at analysis seeds where the search finds it. Letting pipes that cross at more than 45° both stay raised the held-out pipe-surface
recall to 87.97% at 89.27% precision, but the points it added were 30.4% utility (wide cylinders
across several pipes); more than 70° gave 29.3%, and only where one pipe ends at the other (a
branch or a bend, not an X) 34.5%; they were rejected. The pipe-surface figures count
annotated points within 3 cm of a reported pipe's surface, along its run:

| Captures | Pipe-surface recall | Pipe-surface precision | Pipes | Captures without a pipe |
|---|---:|---:|---:|---:|
| 40 held-out development captures, pipe search | 27.10% | 84.79% | 81 | 5 |
| same, plus pipes fitted to the 9,000-step `--lidar` network's points | 73.81% | 87.08% | 266 | 0 |
| same, fitted in pieces, followed and carried on past their ends | 80.70% | 86.70% | 708 | 0 |
| same, with the 18,000-step network, the voxels no pipe explains fitted again and the search's pipes the network does not mark dropped | 84.67% | 88.63% | 778 | 0 |
| same, with the 36,000-step network | 85.25% | 89.98% | 766 | 0 |
| same, with the pieces left on one cylinder reported as one pipe | 85.25% | 89.98% | 606 | 0 |
| same, with the ground started from the scan's closed upper surface | 85.10% | 89.51% | 598 | 0 |
| same, with a ring on one side of the trench moving only the ground's height | 84.71% | 89.20% | 594 | 0 |
| same, following bends, tracing thin tubes and cutting off the stretches the network does not back | 89.52% | 92.43% | 946 | 0 |
| same, then carrying each pipe past its ends while the network backs the surface ahead | 91.29% | 92.46% | 946 | 0 |
| 113 test captures, pipe search | 28.67% | 80.86% | 204 | 27 |
| same, plus pipes fitted to the 9,000-step network's points (scored once) | 71.91% | 83.89% | 660 | 0 |
| same, with the 18,000-step network and the rule as it stands (scored once) | 82.66% | 87.61% | 1,613 | 0 |
| same, with the 36,000-step network (scored once) | 81.65% | 88.11% | 1,582 | 0 |
| same, with the pieces left on one cylinder reported as one pipe (scored once) | 81.65% | 88.11% | 1,359 | 0 |
| same, with the ground started from the scan's closed upper surface (scored once) | 81.79% | 88.26% | 1,359 | 0 |
| same, with a ring on one side of the trench moving only the ground's height (scored once) | 81.67% | 88.25% | 1,360 | 0 |
| same, following bends, tracing thin tubes and cutting off the stretches the network does not back (scored once) | 84.44% | 91.75% | 2,164 | 0 |
| same, then carrying each pipe past its ends while the network backs the surface ahead (scored once) | 86.08% | 91.78% | 2,164 | 0 |

Following bends, tracing tubes and cutting off unbacked stretches gave 89.52–89.88% recall at
92.34–92.66% precision over analysis seeds 0 to 3 on the held-out captures; the cut's threshold is
the best F1 of 0.53, 0.65 and 0.8 there. It reports more, shorter pipes. Carrying each pipe on past
its ends, 5 cm at a time and up to 0.3 m while 80% of the surface points ahead that no other pipe
explains reach probability 0.5 (the best F1 of 0.53, 0.65 and 0.8 at seed 0), raised the pipes'
recall to 91.29–91.76% over the same seeds, and the recall of pipes and parts by 0.22–0.27 points
for 0.08–0.10 points of its precision. Of the annotated trench points the pipes and parts then
cover on the held-out captures (92.68% precision at 95.68% recall), 53.6% lie within 3 cm of an
annotated utility point and 18.1% only on the hidden lower half of a pipe; without the 27.3%
farther away on upper halves precision would be 94.57%, and without the lower halves too 95.94%.
On 16 empty synthetic trenches marked as utility throughout it fits no pipe; on three phone scans
of rooms it reports 2 false pipes, as before these steps.

The held-out rows use the models trained without those captures, the test rows those trained on
all 197. Utility labels are unchanged by these pipes. The 36,000-step network raised both figures
on the held-out captures but lowered the test captures' pipe-surface recall by 1.0 point (precision
+0.5); with the utility parts both figures rose there too (below). More pipes are reported per
capture: a pipe the network marks in pieces becomes several runs. Reporting the pieces left on
one cylinder as one pipe took the held-out captures from 766 pipes to 606 (Heating Area 1 Site 5
part 4, two pipes side by side along the trench: 37 to 17) and the test captures from 1,582 to
1,359, and left every capture's labels, pipe-surface and utility-part figures unchanged. Starting
the ground from the scan's closed upper surface ([below](#ground-of-closely-framed-scans)), and then
moving only the ground's height where the ring around the trench saw one bank, left the labels
unchanged and moved the pipe-surface figures by under half a point each. Earlier rules, each scored once on the
test captures with the 3,000-step `--lidar` model: 49.70% at 78.56% precision (principal-axis fits
only, 4 captures without a pipe) and 68.70% at 81.32% (the RANSAC fits, the first block of the
table below). The rule was chosen on the held-out captures (pipe-surface recall / precision),
first with the 3,000-step `--lidar` network:

| Variant | Recall | Precision |
|---|---:|---:|
| principal-axis fits only, a group left when its first cylinder explains under 40% of it | 47.63% | 80.71% |
| plus the RANSAC fits, without that share | 59.76% | 81.59% |
| plus replacing the less supported of two overlapping pipes (they were dropped before) | 61.53% | 81.62% |
| plus the 100-voxel minimum (on a synthetic trench marked as utility throughout, every fit with fewer lay on the rough walls) | 61.39% | 81.72% |
| inlier tolerance 2 cm instead of 2.5 noise sigmas (3.4 cm on average here) | 63.86% | 81.16% |
| 1.5 cm | 65.72% | 81.53% |
| **1 cm** (kept) | **67.06%** | **84.40%** |
| 0.75 cm | 66.20% | 84.05% |
| 1 cm, and normals facing the axis on half the inliers | 58.71% | 82.68% |
| 1 cm, and a 2 cm band around the found pipes instead of 3 noise sigmas | 65.79% | 84.93% |
| 1 cm, and replacing at 1.2 times the support | 67.00% | 84.44% |
| 1 cm, and six fits in a row that are no pipe | 66.95% | 84.38% |
| 1 cm, and the segmented fits alone (the pipe search's pipes dropped) | 64.86% | 86.33% |

then with the 9,000-step one:

| Variant | Recall | Precision |
|---|---:|---:|
| the rule above | 66.19% | 85.11% |
| plus overlaps counted only within the other pipe's run (a pipe that continued where another ended was dropped) | 67.86% | 85.17% |
| plus no rim check | 72.60% | 84.36% |
| the rim check on fewer than 500 voxels instead (kept: in the captures where the rim check dropped fits on more, 70-93% of the points it took off their surfaces were utility, on fewer 0-30%) | 72.34% | 85.54% |
| plus fitting each pipe again | 72.66% | 86.12% |
| **plus the quarter of the surface covered** (kept) | **73.81%** | **87.08%** |
| 15% covered | 74.12% | 86.81% |
| 40% covered | 71.42% | 87.35% |
| 25%, and 32 fits per group | 73.70% | 87.07% |
| 25%, and at most 10% of the inliers' count further than 3 cm inside the surface | 67.35% | 87.59% |

With the annotated utility points in place of the network's, the 73.81% rule covered 73.68% of
them (87.75% precision): the fitting, not the network, lost most of the rest. On the held-out
captures it then became (network points unless marked "annotated"):

| Variant | Recall | Precision |
|---|---:|---:|
| annotated: ten fits in a row that are no pipe, 64 per group | 74.68% | 87.63% |
| annotated: plus a dropped fit's inliers away from the pipes that beat it fitted again | 76.80% | 87.50% |
| annotated: plus pieces of 1 m fitted again (any gain) | 78.75% | 86.76% |
| annotated: pieces of 0.5 m / 2 m | 78.66% / 77.32% | 87.32% / 86.51% |
| all three, pieces of 0.5 m | 77.49% | 86.26% |
| pieces of 1 m | 76.67% | 86.49% |
| pieces of 0.5 m replacing at 1.05 / 1.15 times the support | 77.59% / 77.60% | 86.51% / 86.52% |
| plus every voxel near those pipes leaving the group, and the pipes followed past their ends | 79.72% | 86.67% |
| plus the run carried on over every continuing surface voxel (gaps under 0.3 m) | 87.26% | 81.55% |
| gaps under 0.1 m / at most 0.5 m | 86.71% / 84.59% | 82.62% / 85.14% |
| in steps that see 90° of the surface / and at most 0.5 m | 85.45% / 83.74% | 85.53% / 85.95% |
| steps that see 120°, at most 0.5 m (precision within 0.5 points: kept) | 83.08% | 86.44% |
| **and not into another pipe** (kept; through them pipes were reported twice) | **80.70%** | **86.70%** |
| annotated: the kept rule | 83.43% | 87.80% |
| the kept rule with the 18,000-step `--lidar` network (labels: 89.21% IoU instead of 87.24%) | 80.44% | 86.27% |
| same, with the rim check on each fit before it is cut into pieces | 80.98% | 86.46% |
| each step left out of that rule: three misses and 16 fits instead of ten and 64 (**kept**) | **81.12%** | **86.46%** |
| every inlier of a dropped fit leaving the group | 80.53% | 86.30% |
| no pieces | 77.04% | 85.75% |
| not followed past the ends | 79.15% | 86.30% |
| plus the voxels no pipe explains (within 3 cm of its surface) grouped and fitted again once | 84.04% | 86.37% |
| up to three times (kept) | 84.68% | 86.26% |
| **and the search's pipes dropped where the network marks fewer than half of the points within 3 cm of their surface** (kept) | **84.67%** | **88.63%** |

With the rule of the 80.70% row, of the annotated utility points of the 40 held-out captures,
80.7% lie on a reported pipe's surface, 5.2% are marked by the network
but far from every pipe, 6.3% lie 3–10 cm off a pipe's surface along its run (4.7% outside, 1.6%
inside), 4.5% lie up to 0.5 m beyond a pipe's end and 3.2% are neither marked nor near a pipe.
Before, these were 73.8%, 8.8%, 10.8%, 3.2% and 3.4%. A known failure: six synthetic pipes of 4 cm radius 10 cm apart
were reported as fat cylinders through their tops (radii 0.13-0.23 m); the inside-point check
(last row above) rejected them but lost real pipes on the held-out captures.

#### Utility parts: what no cylinder fits

With the annotated labels in place of the network's (same rule as the last row above), reported
pipe surfaces reach 87.46% recall at 89.75% precision on the 40 held-out captures: that is as far
as cylinders go here, with perfect labels. Precision stays under 90% even then because the 3 cm
shell around a pipe also holds the bedding, the trench floor and the walls it lies against. The
rest of the annotated utility points are fittings, valve bodies, covers and other structures,
and pipe stretches no straight cylinder fits.

The analysis therefore also reports utility parts (`core/_parts.py`, `Analysis.utility_parts`):
the points the network gives at least 0.9 utility probability and that lie farther than 3 cm from
every reported pipe's surface (or beyond its run) are grouped (2 cm voxels, 4.5 cm links); a group
of at least ten voxels gets a box with a vertical axis, yawed along the group's principal direction
in plan. A box is halved across its longest side while less than 30% of its 2 cm cells hold a
voxel or less than 95% of the scan points within 3 cm of it are that sure; a box still under 95%,
or whose points there have a median probability under 0.95, is dropped. A second round does the
same with 0.7 in place of 0.9 for the points neither a pipe nor a first-round box explains (the
share then counts points of at least 0.7; the median rule stays 0.95), so it only adds boxes. The
parts are listed in
the JSON, GeoJSON (footprint polygons), DXF (`TT_PARTS`, and `TT_3D_PARTS` boxes), the PDF and
HTML reports and the viewer. Scored as annotated utility points within 3 cm of a reported pipe's
surface or of a box (with the 36,000-step network and both rounds 1,821 boxes over the 40
held-out captures, a median of 25.5 per capture; with the 18,000-step network and the first round
1,430, a median of 16.5):

| Captures | Recall | Precision | Captures worse |
|---|---:|---:|---:|
| **40 held-out development captures**, reported pipes (18,000-step network, rule above) | 84.67% | 88.63% | |
| pipes and utility parts, first round | 93.56% | 89.48% | 0 |
| the points the parts add, alone | 8.89% | 98.47% | |
| reported pipes, 36,000-step network | 85.25% | 89.98% | |
| pipes and utility parts, first round | 95.29% | 90.63% | 2 (precision) |
| **pipes and utility parts, both rounds** (kept) | **95.62%** | **90.63%** | **2 (precision)** |
| the points the parts add, alone | 10.37% | 96.29% | |
| pipes and utility parts, both rounds, with the ground started from the closed upper surface | 95.50% | 90.38% | 1 (precision) |
| pipes and utility parts, both rounds, with a ring on one side of the trench moving only the ground's height | 95.52% | 90.14% | 1 (precision) |
| pipes and utility parts, both rounds, following bends, tracing tubes and cutting off unbacked stretches | 95.46% | 92.76% | 3 (precision) |
| pipes and utility parts, both rounds, with the pipes carried on past their ends | 95.68% | 92.68% | 6 (precision) |
| **113 test captures**, reported pipes, 18,000-step network (scored once before) | 82.66% | 87.61% | |
| pipes and utility parts, first round (scored once) | 88.56% | 88.23% | 7 (precision) |
| the points the parts add, alone | 5.90% | 97.90% | |
| reported pipes, 36,000-step network (scored once) | 81.65% | 88.11% | |
| **pipes and utility parts, both rounds** (scored once) | **88.93%** | **88.85%** | 5 (precision) |
| the points the parts add, alone | 7.29% | 98.00% | |
| pipes and utility parts, both rounds, with the ground started from the closed upper surface (scored once) | 88.88% | 88.96% | 5 (precision) |
| pipes and utility parts, both rounds, with a ring on one side of the trench moving only the ground's height (scored once) | 88.88% | 88.97% | 5 (precision) |
| pipes and utility parts, both rounds, following bends, tracing tubes and cutting off unbacked stretches (scored once) | 88.88% | 92.01% | 13 (precision) |
| pipes and utility parts, both rounds, with the pipes carried on past their ends (scored once) | 89.28% | 91.94% | 13 (precision) |

With the 18,000-step network no held-out capture's recall or precision got worse. Without the
median-probability rule one box in Water Area 3 Site 11 (median 0.937) lowered that capture's
precision; the rule removed it. With the 36,000-step network the first round already lowered the
precision of two held-out captures, Heating Area 1 Site 2 part 4 and Water Area 1 Site 21, by 1.3
points each. The second round added 104 boxes and 0.33 points of recall: the points it added are
90.0% utility, the pooled precision stayed 90.63%, it lowered no capture's recall and 7 captures'
precision by at most 0.3 points. Rejected on the held-out captures: a minimum-area rectangle in
plan instead of the principal direction (recall +0.03 points, 22 captures worse); a single round
from 0.8 instead of 0.9 (95.68% at 90.67%, but 2 captures with lower recall and 9 with lower
precision, Water Area 3 Site 51 by 1.1 points) or from 0.7 (95.77% at 90.61%); in the second
round a median rule of 0.85 (96.61%, but the points it adds are 69.8% utility: 90.35%, 13
captures with lower precision) or a share of 0.9 (95.70% at 90.61%, the points it adds 73.8%
utility). Recall left over: if every held-out capture's pipes and parts covered as many annotated
utility points as the network labels, the pooled recall would be 96.75%. The analysis seed
reaches only the pipe search, and a capture's pipes can change a lot with it (Water Area 3 Site 51:
59.1% to 87.0% pipe-surface recall over seeds 0 to 3), but pipes and parts are steadier: over
seeds 0 to 2 they gave 95.60–95.69% recall at 90.11–90.63% precision (the rules were chosen at
seed 0), and picking each capture's best seed with the annotation would reach only 95.79% at
90.82%. On the test captures with the 18,000-step network and the first round (1,610 boxes, a
median of 12 per capture, rule and model fixed before scoring) the parts lowered the precision of
7 of the 113 captures, by 0.09 to 0.70 points (Water Area 4 Site 33 the most); with the
36,000-step network and both rounds (1,940 boxes, a median of 13) they lowered the precision of 5,
by 0.08 to 1.53 points (Water Area 4 Site 12 the most). Recall cannot drop.

#### Ground of closely framed scans

The ground is found before the trench, on the upper surface of the scan (`core/_ground.py`). Many
of these captures frame the trench closely: a few decimetres of ground around a wide opening, or
a bench seen to the edge of the scan. The cells of the floor or the bench then outnumbered those
of the rims, the first plane through the upper surface tilted into the trench, the refit on the
ring around it followed, and cover and depth came out too small (the detector measured Heating
Area 1 Site 2 part 4 0.18 m deep). That plane is now fitted only to the cells within 0.3 m of the upper
surface closed (dilated, then eroded) over a 2 m disk, which spans a depression narrower than
about 4 m at the height of its rims and keeps planes, steps and rises. Once the ground stopped
tilting, Heating Area 1 Site 6 part 5 showed a second fault: its walls are battered, the band
where the side walls are sought held only a ladder 0.24 m long, and its line turned the trench
by 12.7°. A wall line is now used only when the wall's points run along at least a tenth of the
walls' length. Three synthetic scenes that failed before (a 3 m wide trench seen almost whole, a
0.9 m pit with a bench seen to the edge of the scan, and a trench with one wall showing only a
ladder) now keep the ground within 5 cm of the rims and the axis within 1°, and the synthetic
benchmark scenes measure the same as before.

OpenTrench3D has no cover truth, so the rule was chosen on two measures over the 197 development
captures: the share of annotated utility points more than 10 cm above the detected ground (pipes
lie below the ground of an open trench), and the share of the points 0.15–1.0 m outside the
footprint more than 0.2 m above it (a ground under the rim). Radii of 1.5, 2.0 and 2.5 m and wall
shares of 0.1, 0.2 and 0.5 were compared; 2.0 m and 2.5 m measured within 0.1 points of each
other in every area and better than 1.5 m in Heating Area 1 (the smaller was kept), and the larger
shares stopped the walls from refining many footprints (Water Area 2 Site 27 went from
1.58 m to 0.82 m deep at 0.5). Keeping only the points near the closed surface for the ring refit
was rejected: it left out the rough ground of one bank and set the ground too low in three
Water Area captures (16–19 cm).

| Area (captures) | Utility > 10 cm above the ground | Rim > 20 cm above the ground | Captures over 5% / 10% |
|---|---:|---:|---:|
| Heating Area 1 (29) | 4.21% → 1.10% | 10.78% → 0.76% | 11 → 1 |
| Water Area 1 (68) | 2.11% → 0.04% | 3.62% → 1.84% | 12 → 6 |
| Water Area 2 (35) | 0.27% → 0.27% | 1.02% → 1.03% | 2 → 2 |
| Water Area 3 (65) | 0.02% → 0.02% | 2.35% → 2.02% | 5 → 4 |

On the raw scans the detector's depth changed by more than 3 cm in 37 captures: 31 deeper (Heating
Area 1 Site 2 part 4 0.18 m to 0.98 m, Site 5 part 4 0.25 m to 0.79 m) and 6 shallower; in Heating
Area 1 Site 1 the ground no longer bends through the trench (0.67 m to 0.48 m deep, the rim measure
11.1% to 2.7%). In two of the six the ground stayed and the detector's own floor level moved (Water
Area 1 Site 62, Water Area 3 Site 30): that level is the first dense layer from below and lands on
the pipes where little floor shows between them. The reported depth does not use it: the analysis
measures the floor between the walls and refits the floor line through it, and Water Area 1 Site 62
is reported 1.41 m deep before and after. The reported depth, computed by the analysis on its 2 cm
voxels, moved by more than 3 cm in 33 of the 197 development captures: 29 deeper and 4 shallower,
by 15.3 cm on average over Heating Area 1 and 0.4–3.5 cm over the Water Areas. On the held-out captures the cover check fails 289 pipes instead of 319;
over analysis seeds 0–2 the pipe-surface recall moved by −0.34 points and the precision by +0.05
(with the parts −0.09 and +0.14). Most of that is the fitting's sensitivity to small changes, not
the ground: in Water Area 3 Site 31 the detected ground moved 0.4 mm and the fit found 22 pipes
instead of 30, with 10.8% fewer annotated points on their surfaces.

The shallowest of those four, Heating Area 1 Site 6 part 6 (0.58 m to 0.32 m, against about 1.1 m in
its sections), showed a fault the closing does not reach. The scan holds the trench, 0.4 m of one
bank and nothing beyond the other wall; the ground refit on the ring around the trench saw that bank
only (205,468 of its points against 67), took the slope of its rounded edge and carried it over the
opening. Such a ring cannot tell how the ground runs across the trench, so where its smaller side
holds under 1% of its points the refit now moves the ground's height only and keeps the slopes of
the ground that found the trench, which saw both rims. The shares have a gap there: 0–0.38% in 10
development captures, at least 1.8% in every other. Refitting the slope along the trench as well was
rejected (in Heating Area 1 Site 7 part 2 the ring held stray points and the ground rose 1 m along
it), and so was a 5% share (it took in Water Area 1 Site 45, whose 1.8% side the full refit follows
better). A synthetic trench with 0.45 m of ground beyond one wall, its edge rounding off 0.2 m, and
0.1 m beyond the other had its ground 0.42 m under the far rim and now within 2 cm. The reported depth
moved by more than 3 cm in 9 development captures, 8 deeper (Water Area 1 Site 05 1.56 m to 1.85 m,
Heating Area 1 Site 3 part 1 0.22 m to 0.51 m) and Heating Area 1 Site 7 part 2 shallower (1.40 m to
1.20 m); the 7 whose sections were plotted moved towards them. On the held-out captures the pipe-surface
figures moved within the spread of the analysis seed (over seeds 0–2, −0.03 points of recall and
−0.08 of precision; with the parts −0.05 and −0.08) and the cover check fails 280 pipes instead of
289. Heating Area 1 Site 6 part 6 itself is not fixed: on the 2 cm voxels the analysis uses, the top
of its far wall no longer counts as ground, so no part of the ground model sees that rim, and it is
still reported 0.32 m deep.

### Classifier inside the pipe search (research)

Most annotated utility points in Water Areas 1–3 lie where TrenchTwin searches for pipes (77–91%),
but only 13–34% of those are found: many annotated objects are flat or massive, not cylinders.
Restricting the pipe search to the points the CPU baseline predicts as utility changed nothing
(the same runs, within 0.8% of the matched points). What worked was the other way round: the baseline's
predicted utility points count as utility where TrenchTwin's pipe search along the trench covers
them, more than 3 cm above its floor line, added to TrenchTwin's pipes. The walls, the floor, the
ground and everything beyond the trench stay as TrenchTwin labels them. `--combine` in
`scripts/opentrench_baseline.py` writes these labels; the analysis itself does not use them.

On the development captures, each one scored by a baseline trained on the other three
(leave-one-capture-out):

| Development capture | TrenchTwin precision / recall / IoU | Combined precision / recall / IoU |
|---|---|---|
| Heating Area 1 | 99.79% / 37.50% / 37.47% | unchanged (a bent trench: no search along it) |
| Water Area 1 | 98.44% / 32.97% / 32.80% | 89.09% / 72.32% / 66.44% |
| Water Area 2 | 98.85% / 11.75% / 11.73% | 63.70% / 68.29% / 49.16% |
| Water Area 3 | 95.20% / 31.12% / 30.64% | 80.62% / 83.75% / 69.71% |
| Pooled | 99.30% / 35.05% / 34.97% | 90.57% / 46.25% / 44.12% |

Trained with seeds 42, 7 and 1, the baseline gave a pooled development IoU of 43.94–44.12%, and
each capture stayed within 1 point. Three variants were measured the same way and dropped:

| Variant | Pooled development IoU | Why dropped |
|---|---|---|
| 100,000 training samples per class and capture instead of 25,000 | 43.29–43.44% (2 seeds) | lower in Water Areas 1 and 3 |
| Height above TrenchTwin's floor line as an extra feature | 42.07–42.42% (3 seeds) | precision 95.6–95.8%, but Water Area 1 lost 14 points: its utility lies 1.2 m above the floor |
| Added clusters (5 cm links) spanning under 0.5 m left out | 44.00% | mostly false in all three water captures, but they also held true points: IoU unchanged |

The rule (probability 0.5, 3 cm, the search along the trench) was fixed before the test captures
were scored with it, once, by a baseline trained on all four development captures (the script then
reproduced the same counts): the right-hand column of the results table. It doubles the pooled IoU and finds the utility of Water Area 5, at
10 points of precision. In Heating Area 2 it adds 1,194 utility points and 12,254 false positives,
a lower IoU than TrenchTwin alone. These points carry no pipe geometry (no diameter, cover or
position). The baseline needs RGB and was trained only on these photogrammetry captures (CC BY-NC
4.0), so nothing is claimed for other scans. The three test captures had already been
development captures of the guided experiment below, and Water Area 4 informed the enclosure rule.

### More training captures and every capture of each area (research)

The Kaggle archive holds 197 captures of the development areas (Water Areas 1–3 and the
`Heating_Area_1_Finetuning_All` folder) and 113 of the test areas (21 in Heating Area 2, 42 in
Water Area 4, 50 in Water Area 5). The baseline was retrained on the 197 development-area captures:
4,000 voxels per class and capture, trees without a depth limit, at least 2 samples per leaf
(`--samples-per-class 4000 --max-depth 0 --min-samples-leaf 2`). Scoring a single capture per area
proved too noisy to choose by, so both configurations were also scored on every capture: leave
one development area out (train on the other three, score all its captures), then the test areas
once, by a model trained on all 197 (`scripts/opentrench_areas.py`, which reuses the baseline's
features and TrenchTwin's pipe-search region). The table gives the mean over areas of each area's
utility IoU, pooled over its captures:

| Evaluation | TrenchTwin | Combined, trained on 4 captures | Combined, trained on 197 captures |
|---|---:|---:|---:|
| Development areas, 197 captures (one area left out) | 23.72% | 46.03% | 51.59% |
| Test areas, 113 captures | 16.46% | 44.34% | 51.08% |
| The three test captures above | 11.90% | 54.77% | 61.19% |

These figures were measured with the current analysis, the combined labels over the current
pipe-search region. The configuration was chosen with the pipe search before the changes under
Missed utility points on the 197 development-area captures, when
the three rows read 18.56% / 41.90% / 47.29%, 14.70% / 42.14% / 48.62% and 25.84% / 50.59% /
47.61%. The classifier alone does not depend on the analysis: trained on the 197 captures it
gives 29.82% on the test areas (mean over areas), as in the earlier run.

On the 113 test-area captures, the combined labels from the larger training set now reach 50.6%
pooled IoU at 74.0% precision and 61.5% recall (Heating Area 2 42.2%, Water Area 4 47.3%, Water
Area 5 63.8%); with the earlier pipe search 48.3% at 75.7% precision and 57.2% recall (Heating Area
2 36.5%, Water Area 4 45.9%, Water Area 5 63.5%). The three test captures were then the exception:
there the larger training set scored lower, and that result was obtained first. The configuration was chosen on the development areas before
the 113 captures were scored, once. Before the ground fix and the enclosure change below, when one
Heating Area 1 capture still had no TrenchTwin labels, that choice was made at 46.41%: seed 7 gave
46.38%, and 8,000 samples per class (45.97%), 1 or 4 samples per leaf (46.26%, 46.41%) and
thresholds 0.4 or 0.6 (45.99%, 44.68%) did not score higher. Run as written in Reproduce, the
larger training set then gave 47.71% pooled IoU on the three test captures (its file order samples
other voxels); the 61.19% of the table was run that way.

Scored over all captures, TrenchTwin alone then found much less than on the seven used so far: 14.6% pooled IoU
over the 113 test-area captures, against 25.8% on the three test captures (now 16.3% and 11.9%).

`Heating_Area_1_Finetuning_All/Area_1_Site_2_part_1.ply` stopped the analysis ("no trench found:
the depression is too shallow"). The scan ends beside one wall, so the ground points on the ring
around the trench lay on that side only, and the plane refitted to them came out tilted 48
degrees, under the floor at the trench centre: against the surface and against the plane alone.
In the plane pass, the last attempt, a refit that would leave the ground less than 10 cm above
the depression's floor is no longer taken; the plane that found the depression is kept. Rejecting
every ring that lies beside one wall was tried first and dropped: it changed 14 of the 197
captures and lowered their pooled TrenchTwin IoU from 17.60% to 16.53%. The kept rule changes only
that capture (17.81%; 89,304 utility points found, 1,496 false positives) and none of the 113
test-area captures.

On the 197 development-area captures the enclosure test applied to 41 fits in 24 captures and
dropped 23: 18 on annotated utilities (83,649 utility points on their surfaces) and 5 on other
surfaces (9,041 points), four of which hold 4–33% of their surface count in the inner half of the
radius. One of the 18 is a district-heating pipe whose surface lies about 6 cm inside its straight
fit along half the run. Pooled over the 24 captures:

| Points counted inside the core | TrenchTwin IoU | Precision |
|---|---:|---:|
| The whole core, over 2% (before) | 21.04% | 93.8% |
| The inner half of the radius, over 2% | 38.13% | 94.1% |
| The inner half of the radius, over 5% | 39.22% | 92.5% |
| No enclosure test | 39.00% | 89.7% |

The inner half at 2% was kept. It also kept the 0.17 m cylinder on the crown of the Water Area 1
utility described under Ground and pipe search, whose diameter is wrong: 89% of its surface points
lie within 30° of its top, against 25–51% on the 18 other fits tested in the eight captures it
changed and three others. A cylinder seen by its crown alone (over 70% of its surface points
there) is therefore tested over its whole core. The rule changes 7 of the 197 captures, six of
them in Heating Area 1, and raises the pooled TrenchTwin IoU of the 197 from 17.81% to 22.16%
(precision 90.21% to 91.05%; Heating Area 1 from 20.50% to 28.57%). The 70% limit rests on that
one cylinder. None of the 113 test-area captures changed.

### Missed utility points on the 197 development-area captures

The 197 captures hold 42.16 million annotated utility points, of which TrenchTwin found 22.65% at
91.05% precision. Each missed point was traced through the analysis: is it in the pipe-search
region, and if so, which check rejected the hypotheses it lay on. Shares of all annotated points:

| Where a missed point is lost | Share |
|---|---:|
| Outside the search region: beyond the end walls | 15.1% |
| Outside it, within the trench's box (not beyond walls or ends, not above ground) | 11.8% |
| Outside it: beyond the side walls | 5.2% |
| Outside it: above the ground | 3.4% |
| On hypotheses whose fit leaves over 20 mm of residuals | 21.7% |
| In captures where the search along the trench did not run | 3.8% |
| On hypotheses that fail the support test | 2.8% |
| On candidate points no hypothesis lay on | 2.7% |
| On fits the underside test drops | 2.0% |
| On hypotheses that fail the coverage test | 1.9% |
| Below the floor cut | 1.8% |
| On kept fits, but left unlabelled | 1.7% |
| Each other cause | 1.0% or less |

Two causes were fixed, both in Heating Area 1 first.

**End walls inside the trench.** Long trenches the scan cuts off at both ends came out short,
between two end walls inside them: `Area_1_Site_2_part_2` (7.03 m) as 2.45 m,
`Area_1_Site_8_part_2` (5.13 m) as 1.79 m, `Area_1_Site_6_part_5` (7.61 m) as 2.01 m, their pipes
cut off with them. An end wall is the densest bin of mid-height points between the side walls;
large pipes fill that band all along the trench, and the densest stretch of their surface was
taken for a wall. Nothing is seen behind an end wall, so a face past which the band holds more
than half the points it holds as far inside the trench (0.1–0.5 m either side), and the floor
below the band does too (now counted 0.3–0.5 m either side, see End walls whose foot lies behind
the face), is no end wall, and the trench keeps the length of its depression. The
band alone does not tell: in `Water_Area_3/Area_3_Site_16` the end wall was dug back around the
pipe entering it, from low on the wall up (2,176 band points behind its face, 417 in front, and no
floor behind it), and the pipe was lost with the end walls. Of the 463 end-wall fits on the 197
captures, the band went on past 123: 24 faces of mostly pipe surface and 99 of mostly soil. The
floor went on past 21 of the 24 and 19 of the 99; the band-only rule had dropped all 123. The
threshold of one half was set before the first census and kept for the floor. The rule alone
lowers the pooled IoU: over the whole length, the district-heating pipes of these trenches bend,
and a straight cylinder through one leaves 23–35 mm of residuals.

**Pipes that bend.** A pipe bent to a 10 m radius strays 5 cm from a straight line over 2 m, so a
trench longer than 2 m is also searched in equal stretches of at most 2 m. A piece must cover
half its stretch (a quarter let 0.5 m fragments through as pipes in two synthetic tests) and show
its crown and flanks at several stations, as a short run crossing the trench must; it keeps the
20 mm residual limit of a run along the trench, since the bend is what it must absorb. Pieces that
clash with a cylinder fitted over the whole trench replace it when they put 10% more points within
the inlier band; the others are kept beside it. The searches for pipes crossing the trench stay
whole: a crossing run must be seen over 80% of the wall-to-wall width, which no piece is. A pipe
that bends is reported as straight runs end to end, one utility each, and the clearance check
skips runs of one pipe (where they meet, their axes lie within the smaller radius of each other,
and their radii agree within 25%). In a synthetic 10 m trench curving to a 30 m radius, a DN200
came out as six runs totalling 9.1 m, where one straight cylinder had taken 7.2 m of it.

| 197 development-area captures | Pooled IoU | Precision | Recall | Mean over areas |
|---|---:|---:|---:|---:|
| Before | 22.16% | 91.05% | 22.65% | 18.56% |
| Stretch search alone | 25.18% | 90.35% | 25.88% | 21.01% |
| End-wall rule alone | 21.60% | 91.99% | 22.01% | 18.11% |
| Both | 29.44% | 91.67% | 30.25% | 23.06% |

By area, utility IoU went from 28.57% to 39.51% in Heating Area 1, 18.93% to 19.87% in Water Area
1, 14.76% to 15.53% in Water Area 2 and 11.98% to 17.35% in Water Area 3 (precision 95.1% to 94.0%,
81.0% to 84.9%, 83.0% to 81.1%, 86.5% to 89.5%). 44 captures changed: 40 gained 3.32 million
utility points, 3 lost 116,440 (`Heating_Area_1/Area_1_Site_3_part_2`,
`Water_Area_1/Area_1_Site_11` and `Water_Area_1/Area_1_Site_65`: their end walls were dropped and
the search over the longer trench finds less; in the third the floor behind the face was its own
foot, see End walls whose foot lies behind the face), and false positives rose by 219,717. These were chosen on the 197, the first four with the band-only
end-wall rule:

- The band-only end-wall rule: 29.32% at 91.60% precision, 73 captures changed.
- Requiring a piece to be continued by one in a neighbouring stretch: 26.16% at 92.47% precision.
  It dropped real pipes seen in one stretch only, such as the one credible piece of four in
  `Area_1_Site_6_part_5` (a 0.38 m pipe over 1.9 m).
- Without the half-stretch span: 29.32% at 91.28% precision.
- In a first version, which searched the stretches only among the points the whole-trench fits
  left: 29.47% at 91.19% precision; without the station support 29.13% at 90.09%, and with the
  stricter 17 mm residual limit of a crossing run 26.68% at 91.55%.

The 113 test-area captures were scored once with the band-only end-wall rule: pooled IoU 14.61% to
15.48%, precision 87.71% to 82.62%, 33 captures changed. The development-area losses were traced
after that (above), the floor condition was added on their evidence, and the test areas were
scored once more, with the rule as it stands:

| 113 test-area captures | Pooled IoU | Precision | Recall | Mean over areas |
|---|---:|---:|---:|---:|
| Before | 14.61% | 87.71% | 14.91% | 14.70% |
| End-wall rule and stretch search | 16.13% | 83.02% | 16.68% | 16.24% |

By area, utility IoU went from 13.87% to 17.13% in Heating Area 2, 12.03% to 12.76% in Water Area
4 and 18.21% to 18.82% in Water Area 5. 18 captures changed: 12 gained 450,894 utility points, 3
lost 146,438, and false positives rose by 227,893, so precision fell by 4.7 points where it rose
on the development areas. One of the three, `Area_2_Site_1_part_1`, the Heating Area 2 test
capture of the results table, lost all its 66,937 points. The test captures were not inspected.
The combined columns of the tables above have since been rerun with the current analysis. On the ARM64 Mac the median analysis time over nine runs is now 840,
2,591 and 792 ms on the three test captures and 1,553, 2,623, 807 and 1,135 ms on the four
development captures (Heating Area 1, Water Areas 1–3). On the synthetic benchmark scenes with
pipes the stretch search adds 29–57% to the analysis time (one run each, before and after on the
same machine: 316 to 457 ms for the basic scene, 443 to 696 ms for two pipes); the measured
accuracy is unchanged.

### False utility points on the 197 development-area captures

With the changes above, TrenchTwin labels 12,754,315 reference utility points and 1,158,626
excavation points as utility on the 197 captures (91.67% precision). Each utility point was
assigned to the run whose surface it lies nearest:

| Where the false utility points lie | Points | Share |
|---|---:|---:|
| Runs mostly on excavation (24 runs, under half their points reference utility) | 485,650 | 41.9% |
| The floor layer beside or under a run that is a pipe | 282,618 | 24.4% |
| The wall layer beside such a run | 258,164 | 22.3% |
| Elsewhere around such a run | 132,194 | 11.4% |

20 of the 24 runs mostly on excavation were found before the stretch search too. 13 of them run
along the trench more than three radii above the floor with their surface within 6 cm of a side
wall; so do 3 runs that are pipes, so that shape alone would drop real pipes.

**The floor layer stays floor.** A photogrammetric scan sees the floor right up to a pipe lying on
it from oblique views, and where a pipe sinks into its bedding the soil meets it at its flanks;
both lie in the pipe's surface layer. (The synthetic generator hides everything below a pipe's
outline, so its scenes never hold that floor.) The floor layer, the fitted floor within its noise
band of at least 3 cm, now stays floor beside a pipe. On the 197 captures it held 27.5% of the
false utility points and 0.5% of the true ones, the pipes' own surface that close to the floor.

**Runs along the rim.** 8 of the 24 runs mostly on excavation lay along the trench with their
crown 0.05–0.19 m below the ground (one above it) and their surface within 5 cm of a side wall:
in cross-sections, bulges of the wall just below the rim. No pipe of the 197 captures lies there:
the shallowest within 8 cm of a wall has its crown 0.32 m down, while two pipes 0.14–0.16 m down
lie mid-trench in `Heating_Area_1/Area_1_Site_3_part_3`. A cylinder whose crown lies less than
0.25 m below the ground and whose surface lies less than 8 cm from a side wall, or behind it, is
now dropped as the rim; on the runs found before, crown limits from 0.20 to 0.30 m and wall
distances from 6 to 10 cm select the same 8 runs. A pipe that shallow against a wall would be
dropped too. The rule also dropped five rim runs during the search in `Area_1_Site_3_part_3`,
whose two pipes then gained 68,363 matched points.

| Captures and rules | Pooled IoU | Precision | Recall | Mean over areas |
|---|---:|---:|---:|---:|
| 197 development-area captures, before both rules | 29.44% | 91.67% | 30.25% | 23.06% |
| … with the floor layer kept as floor | 29.51% | 93.80% | 30.10% | 23.09% |
| … and the rim rule | 29.77% | 94.81% | 30.26% | 23.27% |
| 113 test-area captures, before both rules | 16.13% | 83.02% | 16.68% | 16.24% |
| … with the floor layer kept as floor (scored once) | 16.19% | 84.83% | 16.67% | 16.30% |
| … and the rim rule (scored once) | 16.20% | 85.11% | 16.67% | 16.31% |

With the floor layer kept as floor, on the development areas precision rose from 93.97% to 96.43% in Heating Area 1, 84.89% to 86.87%
in Water Area 1, 81.11% to 83.57% in Water Area 2 and 89.50% to 89.94% in Water Area 3. 27
captures changed and 6 lost IoU, most `Water_Area_2/Area_2_Site_21` (15.09% to 9.33%): the axis of
its 12 cm pipe lies 3 cm above the fitted floor, so its flanks lie in the floor layer. On the test
areas 15 captures changed (74,012 fewer false positives, 469 fewer matched points), none lost
IoU, and the three captures of the results table are unchanged. The rim rule changed 10
development captures (140,685 fewer false positives, 68,919 more matched points) and 2 test
captures (11,028 fewer false positives); none lost IoU.

### End walls whose foot lies behind the face

In `Water_Area_1/Area_1_Site_65` and `Water_Area_1/Area_1_Site_29` the end-wall rule above dropped
soil end walls: 0.1–0.5 m behind one face of each, the band and the floor held more than half as
many points as in front (floor 935 against 1,380 and 1,171 against 1,065). None of those floor
points lay more than 0.3 m behind: they were the face's own foot, behind the face fitted to the
band. In `Area_1_Site_65` an upright stands in front of an end wall that slopes back to the
ground; with the end walls dropped, the trench took the length of its depression, the pipe search
ran over the slope, and the capture's one run (18,886 matched points) was lost. The floor is now
counted 0.3–0.5 m either side of the face; the band keeps 0.1–0.5 m. The faces of the other two
captures that lost points above still go on, 431 floor points 0.3–0.5 m behind against 418 in
front in `Area_1_Site_11` and 109 against none in `Area_1_Site_3_part_2`: there the trench does go
on, and the loss is the search over the longer trench, not the end walls. `Area_1_Site_11` holds
upright objects along its whole 2.74 m, and the district-heating pipes of `Area_1_Site_3_part_2`
come out as stretch pieces 0.15–0.18 m in radius where the shorter search had fitted them whole at
0.20–0.21 m.

| Captures and rule | Pooled IoU | Precision | Recall | Mean over areas |
|---|---:|---:|---:|---:|
| 197 development-area captures, before | 29.77% | 94.81% | 30.26% | 23.27% |
| … with the floor counted 0.3–0.5 m from an end wall's face | 29.80% | 94.80% | 30.30% | 23.32% |
| 113 test-area captures, before | 16.20% | 85.11% | 16.67% | 16.31% |
| … with the floor counted 0.3–0.5 m from the face (scored once) | 16.34% | 85.46% | 16.80% | 16.46% |

Two development captures changed: `Area_1_Site_65` (0% to 17.04%) and `Area_1_Site_29` (58.19% to
57.30%), whose end walls, now kept, make its trench 6 cm shorter than its depression (2,704 fewer
matched points, 3,238 fewer false positives). By area only Water Area 1 changed (20.06% to
20.28%). 5 test-area captures changed (not inspected): two gained 70,779 matched points, two lost
48,243 (`Water_Area_4/Area_4_Site_24` 62.20% to 30.14%, `Water_Area_4/Area_4_Site_18` 7.65% to
0%), one only lost false positives, and false positives fell by 10,036 in all. The counts in front
of a face change with the window too, so the rule can also drop an end wall the wider window kept,
as in `Heating_Area_2/Area_2_Site_8_part_3` (21.99% to 25.54%). The three captures of the results
table are unchanged.

### Refits held to the search's limits

The search keeps a cylinder only within the trench's width, with its bottom no more than 5 cm (4
noise sigmas if that is more) below the floor and its inliers within 20 mm rms (17 mm for a
crossing run). Two
refits follow it: each kept cylinder is refitted on all candidate points near it, and cylinders
whose surface layers share points are refitted on their own points. Both checked only the radius
range and the axis drift. In `Heating_Area_1/Area_1_Site_6_part_2` the second turned a 40 mm fit
3 cm above the floor into a 216 mm cylinder with its bottom 27 cm below it, and it was kept: a
false run of 45,022 points. Counting every random stream of the search, refits on the 197
development captures broke the floor limit 34 times (17 captures), the width 8 times (3) and the
residual limit 14 times (4). A refit that breaks one of these three limits is no longer taken:
the fit stays as it was.

Checking the floor alone scored lower (29.57%): the first refit then stopped at a 131 mm refit
of a 50 mm fit, at 21 mm rms, one step before the 0.65 m cylinder that the search did not keep,
and `Area_1_Site_2_part_4` lost 110,218 matched points. Checking all of the search's tests, also
coverage, support and arc, added 22,642 false positives in `Water_Area_2/Area_2_Site_04` (29.83%,
94.78% precision). Dropping a fit whose refit breaks them, instead of keeping it as it was, lost
pipes (29.06% for both refits, 29.28% and 29.61% for each alone; `Heating_Area_1/Area_1_Site_6_part_5`
lost all its 195,008 matched points). The two false runs above stay, smaller: the 40 mm fit
(23,614 false positives) and, in `Area_1_Site_2_part_4`, a 147 mm fit whose bottom lies 0.19 m
below the fitted floor (23,746): where the floor undulates along the trench, the search gates
the circles against the floor's median level, and the floor there lies higher.

| Captures and rule | Pooled IoU | Precision | Recall | Mean over areas |
|---|---:|---:|---:|---:|
| 197 development-area captures, before | 29.80% | 94.80% | 30.30% | 23.32% |
| … with the refits held to the search's limits | 29.85% | 94.94% | 30.33% | 23.41% |
| 113 test-area captures, before | 16.34% | 85.46% | 16.80% | 16.46% |
| … with the refits held to the search's limits (scored once) | 16.34% | 85.46% | 16.80% | 16.46% |

Seven development captures changed (14,565 more matched points, 18,481 fewer false positives),
and two lost IoU: `Water_Area_1/Area_1_Site_37` (24.09% to 23.57%: a false run of 4,010 points,
which its refit used to carry off, is kept) and `Water_Area_3/Area_3_Site_53` (8.41% to 8.32%).
`Water_Area_2/Area_2_Site_30` gained a run (0% to 8.96%). By area Heating Area 1 rose from 40.01%
to 40.07% and Water Area 2 from 15.54% to 15.86%; Water Area 1 fell from 20.28% to 20.27%. No
test-area capture changed.

### Searches on a relief that lose pipes

Where the floor measured beside the pipes departs from the floor line, the pipe search runs again
on that relief (twice at most); it does so in 32 of the 197 development captures. In
`Heating_Area_1/Area_1_Site_3_part_2` the floor departed at three stations only (-37, -29 and
+76 mm, at 3.3 mm scan noise). The search on that relief measured the floor layer with 27 mm of
noise instead of 9.9 mm, its tolerances widened with it (an inlier band of 68 mm instead of
25 mm), every fit of the two DN400 then left 21-26 mm of residuals, over the 20 mm limit, and
pieces of them were found over 5.7 of their 11.5 m. The pipes found on a relief now replace those
of the first search only when the first ones do not run over 1.1 times as far. Length, not points:
a pipe fitted down to the mean level of a wavy floor is too large and explains more points than the
right one (comparing points failed the regression test of a DN90 on the crests of such a floor).

Three development captures changed, and none lost IoU: `Area_1_Site_3_part_2` rose from 40.78% to
72.51% (201,921 more matched points, 19,189 more false positives), `Water_Area_3/Area_3_Site_43`
from 0% to 33.99% and `Water_Area_3/Area_3_Site_01` from 42.01% to 47.85%. Precision fell by 0.07
points: 16,672 of the new false positives come from a 115 mm piece that the first search found
beside one of the DN400, sunk 4 cm into the floor, and that the search on the relief lost along with
half of the pipes. Never searching again on the relief scored 28.77%: where the floor does undulate
it finds the pipes (`Area_1_Site_2_part_4` fell from 45.78% to 10.34% without it).

| Captures and rule | Pooled IoU | Precision | Recall | Mean over areas |
|---|---:|---:|---:|---:|
| 197 development-area captures, before | 29.85% | 94.94% | 30.33% | 23.41% |
| … with searches on a relief held to the first one's length | 30.39% | 94.87% | 30.90% | 23.72% |
| 113 test-area captures, before | 16.34% | 85.46% | 16.80% | 16.46% |
| … with searches on a relief held to the first one's length (scored once) | 16.34% | 85.46% | 16.80% | 16.46% |

By area Heating Area 1 rose from 40.07% to 40.91% and Water Area 3 from 17.46% to 17.83%. No
test-area capture changed.

### Inlier bands from the scan noise

The pipe search sized its inlier band (2.5 sigmas), its scoring band (1.5) and the band of points
it removes after each pipe (3.5) from the spread of the floor layer. On a rough floor that spread is
mostly the floor's own roughness: on the 197 development captures it was 1.72 times the scan noise
measured about local planes of the ground (median), and 20 mm or more on 81 of the 193 that
reach the pipe search. A pipe's
inliers in such a band leave more than the 20 mm rms a fit may have: in
`Heating_Area_1/Area_1_Site_1` the best fit left 25.5 mm in a 73 mm band (29 mm of floor spread,
19.5 mm of scan noise), and the capture had no run, like 59 of the 197. On synthetic floors
scattered by 3-4 cm (4-8 mm scan noise) the band took the floor beside a pipe into its surface: a
DN200 came out 254-262 mm on 4 cm, a DN110 115-148 mm, or as four pieces of 88-100 mm. The three bands now
come from the scan noise where it is below the floor's spread. The floor cut keeps the floor's
spread, and so does the choice between a whole run and its pieces in 2 m stretches: a scan that
warps smoothly (8 mm over 0.3 m in the regression test of a phone scan) moves a straight pipe's
surface along the trench by more than its scan noise, and counting within that noise's band alone
split the test's DN110 into four pieces.

| Captures and rule | Pooled IoU | Precision | Recall | Mean over areas |
|---|---:|---:|---:|---:|
| 197 development-area captures, before | 30.39% | 94.87% | 30.90% | 23.72% |
| … with the bands from the scan noise | 34.61% | 91.21% | 35.80% | 29.30% |
| 113 test-area captures, before | 16.34% | 85.46% | 16.80% | 16.46% |
| … with the bands from the scan noise (scored once) | 26.01% | 85.19% | 27.24% | 26.24% |

By area utility IoU went from 40.91% to 43.23% in Heating Area 1, 20.27% to 24.57% in Water Area 1,
15.86% to 23.32% in Water Area 2 and 17.83% to 26.10% in Water Area 3; on the test areas from
18.41% to 28.47% in Heating Area 2, 12.06% to 17.81% in Water Area 4 and 18.91% to 32.45% in Water
Area 5. 129 development captures changed and 50 lost IoU; 77 test captures changed and 22 lost IoU
(not inspected). Of the three test captures of the results table, Water Area 5 rose from 0% to
46.58% (four runs crossing the trench, one of them false) and Water Area 4 fell from 44.86% to
43.29% (2,127 fewer matched points, 292 fewer false positives); pooled over the three, from 11.90%
to 25.72%.

On the development areas false positives rose from 704,199 to 1,455,429. 54 runs hold more false
than true points (964,660 false positives); 26 of them lie along the floor, their bottom within
0.1 m of it (21 in Water Areas 1-3): fits to what lies on a rough floor, which the wider band left
over the rms limit. The largest losses: `Water_Area_3/Area_3_Site_05` (70.16% to 45.49%),
`Water_Area_1/Area_1_Site_47` (54.16% to 30.21%, a false run), `Water_Area_3/Area_3_Site_01`
(47.85% to 29.79%, one of three runs lost) and `Heating_Area_1/Area_1_Site_7_part_2` (93.52% to
78.92%): its two runs are found as before, at 7.3-7.5 mm rms instead of 12.2-15.6 mm, and a run's
utility layer is 2.5 times its fit's rms thick. Tried on the development captures and dropped:

- One band from the scan noise, the others from the floor: 32.56% (92.87% precision) for the
  inlier band, 29.67% for the scoring band, 29.37% for the removal band.
- An rms limit relative to the band, 0.44-0.52 of it (a surface with noise leaves 0.38, a uniform
  fill 0.58): 29.25-33.83% at 93.05-96.06% precision. Over the scan noise, the rms of the true
  runs (median 0.87) overlaps that of the false ones (1.24).
- Counting points just beside the upper half of a run: it sets the false runs on the floor apart
  only when walls and neighbouring runs count; counted as the rule for crossing runs counts them,
  district-heating pipes in their sand bed reach 1.02 times their surface count.
- The ground's spread about its fitted surface, which holds a scan's warp, as the band: around
  these trenches the ground is rougher than the floor (2.0 times in the median; less on 8
  captures), so nothing would change.
- The stretches' choice counted within the scan noise's band too: 34.72% at 91.32% precision, but
  the regression test of a warped phone scan split its DN110 into four pieces.

On the held-out synthetic sweeps the floor-step, step-crossing and wall scenes found and missed
the same pipes as before, with diameters within 1-3 mm of before. Of 86 pipes in 80 mixed scenes
(any angle, steps, waves, battered walls) 79 were found against 81, with 1 wrong pipe against 11: a
DN110 at 35 deg and one at 45 deg were lost, the second with the five wrong pipes of its scene. Of
the 288 pipes of the 144 close-pair scenes 286 were found against 283, and a DN240 duct bending
with a 5 cm wave in a 0.4 m trench came out as one 236 mm pipe at 8 and 12 mm noise instead of
two or three pieces.

Over seeds 0-7, on the seven captures of the first comparison, two development captures no longer
find the same runs at every seed: `Water_Area_1/Area_1_Site_01` finds 2-3 runs (41,400-62,872
matched points, against 41,400-41,444 before) and `Water_Area_3/Area_3_Site_02` 2-5 (false
positives 240-19,103, against 1,899-2,228). The other five find the same runs at every seed, as
before.

The development captures took 550 s of CPU against 584 s; the 108 test captures analysed again
269 s against 239 s.

### Pieces grown into the next stretch

Each 2 m stretch of a long trench is searched with its own random hypotheses, and in Heating Area
1 a pipe that one stretch found was often missed by the next: in `Area_1_Site_2_part_2` two
heating pipes over the 7.03 m trench came out as four 1.8 m pieces of the two middle stretches,
and the refits in the end stretches left 20-26 mm of residuals. A piece that no cylinder of the
whole-trench search explains is now refitted on the neighbouring stretch from its own cylinder
(the tight gate of a refit), and kept when it passes the tests of a piece with up to 26 mm of
residuals and continues the piece at their common edge (radii within 30 %, axes within the
larger radius); this repeats outwards. A limit of 30 mm gave the same results. Growing the pieces
of pipes the whole-trench search had found too added wrong pieces in the close-pair scenes (15
pipes reported more than 15 mm off, against 11).

| Captures and rule | Pooled IoU | Precision | Recall | Mean over areas |
|---|---:|---:|---:|---:|
| 197 development-area captures, before | 34.61% | 91.21% | 35.80% | 29.30% |
| … with the pieces grown | 35.32% | 91.09% | 36.58% | 29.75% |
| 113 test-area captures, before | 26.01% | 85.19% | 27.24% | 26.24% |
| … with the pieces grown (scored once) | 26.11% | 85.23% | 27.35% | 26.35% |

Six development captures changed and none lost IoU (`Area_1_Site_2_part_2` 36.37% to 56.30%).
Over seeds 0-3 the development IoU is 35.08-35.46%, against 34.43-34.76%. The seven captures of
the first comparison find the same runs at seeds 0-7 as before, and the floor-step, step-crossing,
wall, wavy and mixed sweeps are unchanged; of the 288 pipes of the close-pair scenes 287 are sized
within 10 % against 286 (one more DN110 of a pair 2 cm apart at 16 mm noise). The six
timing captures take 26.7 s against 26.9 s (best of three runs).

### Ground and pipe search

Before these changes the ground was one plane fitted by random sampling, and one random stream
drew the pipe hypotheses. In these captures, which frame the trench closely, the ground around the
opening is small and uneven (one side of Water Area 1 lies 0.6 m higher, and Heating Area 1 is a
bent, V-shaped trench): the plane, the frame and the pipes found changed with the seed. Now:

- The ground starts from the plane of the scan's upper envelope (cells deeper than the ground around
  them are dropped), fitted without random sampling. The refit on the ground around the trench adds
  a smooth height field on cells of 0.2 m or more where the ground spreads over 1.25 times as much
  about the plane as about the field. If no trench is found against that surface, the detection is
  repeated against the plane alone, where a refit that would sink under the depression's floor
  keeps the plane that found it.
- The walls refine the footprint of the depression only while they leave it at least 0.15 m wide
  and long. A pipe across the middle of a small synthetic pit, halfway down, had pulled both wall
  lines onto its flanks and left no trench.
- The pipe search runs on four random streams drawn from the seed, and keeps the run whose cylinders
  explain the candidate points best (the MSAC score of all of them about the nearest cylinder).
  A cylinder counts only when another stream fits one on most of the same points.
- A RANSAC circle with more points in its core than on its rim is not refined: a pipe seen from
  outside is a hollow shell, and such a fit would be dropped later for enclosing material.
- A cylinder with over 10% of its inliers more than 30° below its equator (and three noise sigmas
  below it) is rejected: a scan from above never sees the underside of a pipe. In Heating Area 1
  and Water Area 3 at the default seed, the runs kept had at most 0.5% of their labelled points
  there, the two rejected ones 18% and 21% (a DN443 circle over a real run, and a DN180 circle
  11 cm below the ground, with 52,705 and 44,872 false positives).
- In a pit about as wide as it is long (sides within 10% of each other), the walls, floor line and
  pipes are fitted along both axes, and the axis along which the pipes hold more inliers is kept.
  Water Area 1 is such a pit: its axis now lies at 85° instead of 174°.

Two variants were dropped along the way. Starting from the smooth surface instead of the plane
followed walls battered 45° or more into a shallow opening (a 0.4 m deep, 4 m long synthetic trench
came out 1.5 m long). Pooling the cylinders of all four streams, instead of keeping the best run,
failed two synthetic pipe tests (two small pipes 5 cm apart at 16 mm noise, and ducts the second
search lost).

All of this was designed and tuned on the development captures (Heating Area 1, Water Areas 1–3).
The test captures were scored four times, and nothing was changed after the fourth:

1. after the first change (the surface ground, still with one random stream): 98.44% precision and
   11.80% recall pooled, with Heating Area 2 stopping with "no trench found: degenerate footprint";
2. with all the changes above except the footprint check: 97.07% / 11.94%, Heating Area 2 stopping
   again;
3. with the footprint check, added for that error. The check was found and tested on the synthetic
   pit; Heating Area 2 was analysed once to see that it no longer stopped before the third scoring;
4. with the cross-stream check and the core test, designed on Heating Area 1 and Water Area 1
   (see below): the same counts as the third scoring at every seed of every test capture.

Precision / recall at the default seed, and over seeds 0–7 with the counts summed over the eight
runs (in brackets: seeds at which anything was found). "First change" is evaluation 1 above.

| Capture | Before, seed 0 | First change, seed 0 | Now, seed 0 | Before, seeds 0–7 | Now, seeds 0–7 |
|---|---|---|---|---|---|
| Heating Area 1 (dev) | — / 0.00% | 88.05% / 33.43% | 99.79% / 37.50% | 99.44% / 12.10% (4) | 99.79% / 37.49% (8) |
| Water Area 1 (dev) | — / 0.00% | — / 0.00% | 98.44% / 32.97% | 88.05% / 29.01% (6) | 98.40% / 32.96% (8) |
| Water Area 2 (dev) | 98.69% / 11.77% | 98.68% / 11.83% | 98.85% / 11.75% | 98.69% / 11.77% (8) | 98.85% / 11.75% (8) |
| Water Area 3 (dev) | 94.56% / 31.22% | 94.59% / 31.32% | 95.20% / 31.12% | 94.51% / 23.41% (6) | 94.78% / 31.17% (8) |
| Development pooled | 95.40% / 3.32% | 88.84% / 29.06% | 99.30% / 35.05% | 96.54% / 14.51% | 99.27% / 35.05% |
| Heating Area 2 (test) | — / 0.00% | stops: no trench | — / 0.00% | — / 0.00% (0) | — / 0.00% (0) |
| Water Area 4 (test) | 98.62% / 44.17% | 98.44% / 44.91% | 97.07% / 45.47% | 98.63% / 42.67% (8) | 97.07% / 45.47% (8) |
| Water Area 5 (test) | — / 0.00% | — / 0.00% | — / 0.00% | 92.36% / 2.13% (4) | — / 0.00% (0) |
| Test pooled | 98.62% / 11.60% | 98.44% / 11.80% | 97.07% / 11.94% | 98.30% / 11.78% | 97.07% / 11.94% |

Heating Area 2 lost its two runs with the stretch search and the end-wall rule (see Missed utility
points on the 197 development-area captures); before them it read 100.00% / 29.90% at every seed,
and the test pooled 98.63% / 25.93%. Over seeds 0–7 every capture now finds the same number of
runs at every seed. Matched utility
points vary by at most 0.6% (Water Area 3: 37,603–37,809); false positives vary most in Water Area 3
(1,899–2,228), Heating Area 1 (778–923) and Water Area 1 (656–709), and not at all in Water
Areas 2 and 4 and Heating Area 2. Not every capture gained. Water Area 2 matched 20 points fewer (9,919). Water Area 4 has
twice the false positives (1,725 instead of 778). Water Area 5 no longer finds the run (5,475–5,503
points) it found at four seeds. At three seeds Water Area 1 matched more before (51,717–62,921
points, two of them with 15,964 and 22,752 false positives) than the 41,444 it matches now.

Two development results rested on a thin margin, and one still does. This was traced on the
development captures after the third scoring:

- In Heating Area 1 the run at 47° to the axis was found by only 6 of the 16 streams at seeds 0–3.
  At seeds 4 and 7 the one stream that found it fitted 0.171 and 0.169 m (rms 9.3 and 8.8 mm,
  against 0.156 m and 5.4 mm at the other seeds), with 6,325 and 4,593 false positives. The six
  circles refined per extraction were taken by circles through the mixed material of the banks.
  With the core test it is found by 11 of 16 streams, but two false runs (r 0.11–0.12 m, rms
  14 mm, 46,418 and 48,735 false positives) then won the best score at seeds 2 and 5. Each was
  found by one stream only, while every run kept at seeds 0–7 was found by two or more. With both
  checks, Heating Area 1 keeps its three runs at every seed, with 778–923 false positives.
- Water Area 1 is fitted in the turned frame. Its floor line there starts from the detector's slope
  along the other axis (−6.1%) and comes out 7 mm lower and 1.7% steeper than where repeated
  refinement settles from any start (−0.2% to −0.4%). From a level start the candidates form one
  blob instead of two, the six circles refined per extraction are all 0.31–0.72 m circles through
  mixed material, and no run is found at any of seeds 0–7. The current line finds two runs at all
  eight. This is unresolved.
- The largest labelled utility in Water Area 1 is about 0.8 m wide and lies 1.2 m above the floor.
  The search fits a 0.17 m cylinder to its crown. 99.6% of that cylinder's rim points are labelled
  utility, but its core holds 5.8% as many points as its rim (also labelled utility). The enclosure
  test (2%) therefore drops it: the object is not a cylinder of that size. Nearly all of those
  points lie in the outer half of the core, and 89% of the rim within 30° of the top: the test now
  drops it as a cylinder seen by its crown alone.

These changes were measured on the development captures, and none was adopted:

| Change | Effect | Cost |
|---|---|---|
| Underside test before a fit removes its points, not after the search | — | Heating Area 1 lost a run (3 to 2, recall 37.5% to 26.0%) |
| 12 circles refined per extraction instead of 6 | 47° run found by 10 of 16 streams at seeds 0–3 | 25% slower |
| The cross-stream check without the core test | the false runs go | Heating Area 1 lost the 47° run at 4 of 8 seeds |
| The four streams run in threads | — | twice as slow: the fits call back into Python, which holds the interpreter lock |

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
With the changes above the medians over seeds 0–7 were 1,319, 2,435 and 744 ms, against 220, 418
and 270 ms before, measured the same way; on the development captures 1,442, 2,461, 758 and
1,091 ms against 523, 387, 214 and 333 ms (Heating Area 1, Water Areas 1–3). Most of the rise is the four
pipe-search streams; Water Area 1 also runs the search along both axes of its pit.
The timings exclude reading and writing PLY files.

## Reproduce

The learned segmentation, from a list with one `AREA PATH` line per capture (`dev.txt`: the 197
development-area captures, `test.txt`: the 113 test-area captures):

```bash
uv pip install --python .venv/bin/python -e ".[learned]"
.venv/bin/python scripts/opentrench_segment.py prep dev.txt out/seg/dev
.venv/bin/python scripts/opentrench_segment.py prep test.txt out/seg/test
.venv/bin/python scripts/opentrench_segment.py train out/seg/val.pt --holdout --iters 3000
.venv/bin/python scripts/opentrench_segment.py eval out/seg/val.pt --split val
.venv/bin/python scripts/opentrench_segment.py train out/seg/model.pt --iters 3000
.venv/bin/python scripts/opentrench_segment.py train out/seg/lidar.pt --lidar --iters 3000
.venv/bin/python scripts/opentrench_segment.py train out/seg/lidar9k.pt --lidar --iters 9000
.venv/bin/python scripts/opentrench_segment.py train out/seg/val36k.pt --holdout --lidar --iters 36000
.venv/bin/python scripts/opentrench_segment.py train out/seg/lidar36k.pt --lidar --iters 36000
.venv/bin/python scripts/opentrench_segment.py eval out/seg/model.pt --split test
```

`eval` scores the network alone; the analysis uses it with
`AnalysisConfig(segmentation_weights="out/seg/model.pt")`.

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

The combined labels come from a baseline trained on the four development captures:

```bash
PYTHONPATH="$PWD/$deps:$PWD/src" .venv/bin/python scripts/opentrench_baseline.py --combine \
  --train "$data/Area_1_Site_2_part_3.ply" "$data/Area_1_Site_01.ply" \
  "$data/Area_2_Site_01.ply" "$data/Area_3_Site_02.ply" \
  --test "$data/Area_2_Site_1_part_1.ply" "$data/Area_4_Site_01.ply" "$data/Area_5_Site_01.ply" \
  --out "$data/predictions-combined"
```

With the four development-area folders extracted from the Kaggle archive into `$k` (197 captures,
the four development captures included), the larger training set is:

```bash
k=out/kaggle/extracted/OpenTrench3D/OpenTrench3D
PYTHONPATH="$PWD/$deps:$PWD/src" .venv/bin/python scripts/opentrench_baseline.py --combine \
  --samples-per-class 4000 --max-depth 0 --min-samples-leaf 2 \
  --train "$k"/{Water_Area_1,Water_Area_2,Water_Area_3,Heating_Area_1_Finetuning_All}/*.ply \
  --test "$data/Area_2_Site_1_part_1.ply" "$data/Area_4_Site_01.ply" "$data/Area_5_Site_01.ply" \
  --out "$data/predictions-combined-197"
```

The scored run listed the four development captures first, so this file order samples slightly
different voxels.

Every capture of each area, with the test areas extracted into `$t` (the second run is the
four-capture training):

```bash
t=out/kaggle/test-areas/OpenTrench3D/OpenTrench3D
areas=(--area H1 "$k"/Heating_Area_1_Finetuning_All/*.ply --area W1 "$k"/Water_Area_1/*.ply
  --area W2 "$k"/Water_Area_2/*.ply --area W3 "$k"/Water_Area_3/*.ply
  --test-area H2 "$t"/Heating_Area_2/*.ply --test-area W4 "$t"/Water_Area_4/*.ply
  --test-area W5 "$t"/Water_Area_5/*.ply --cache out/kaggle/cache)
PYTHONPATH="$PWD/$deps:$PWD/src" .venv/bin/python scripts/opentrench_areas.py "${areas[@]}"
PYTHONPATH="$PWD/$deps:$PWD/src" .venv/bin/python scripts/opentrench_areas.py "${areas[@]}" \
  --train-only "$k"/Heating_Area_1_Finetuning_All/Area_1_Site_2_part_3.ply \
  "$k"/Water_Area_1/Area_1_Site_01.ply "$k"/Water_Area_2/Area_2_Site_01.ply \
  "$k"/Water_Area_3/Area_3_Site_02.ply --samples-per-class 25000 --max-depth 16 --min-samples-leaf 8
```

Score them by passing `combined_<scan>.ply` from that folder as `--opentrench-predictions`.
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
