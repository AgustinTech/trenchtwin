# Known limits

The figures below come from the synthetic sweeps and from [OPENTRENCH3D.md](OPENTRENCH3D.md);
the summary is in the [README](../README.md#known-limits).

Dimensions (depth, width, diameters, cover, positions) have been validated on synthetic scenes
only. On real scans (the OpenTrench3D photogrammetry captures) only the utility point labels are
scored. Nothing has yet been checked against field measurements of real phone scans.

## Trench shape and opening

The geometry uses a straight trench axis. A QA warning flags bends when both walls provide enough
evidence. For a supported elbow, the engine can fit visible pipes on individual straight runs and
marks that search as partial. Dimensions for curved trenches are approximate. A scan with a
surface over most of the opening at ground level (a ceiling, lid or plate) is not taken for an
open trench: the analysis fails QA and searches no pipes. An indoor phone scan had passed for a
2.5 m deep trench, and two pipes had been fitted to things on the floor. On the 7 OpenTrench3D scans
such a surface covered at most 16 % of the opening; in the indoor scan, all of it. Accuracy against
independent field measurements has yet to be established.

## Pipes, floor, walls and ground

- Pipes are fitted at any angle to the trench axis. The along-axis search reaches 35°; a
  second search runs across the trench (55–90°) and two more with their axis at 45° either
  side (35–55°), for crossing pipes hanging or on the floor. The rules of the one across were
  set on 60 synthetic scenes (DN110–DN315, 4–12 mm noise), where it found 42 of 42 pipes
  crossing at 60–90° (diameter within 5.5 mm, cover within 3 mm) and 4 of 7 at 55°. On 70
  further scenes (with along-trench pipes, battered walls, wavy and stepped floors, 3–15 mm
  noise) it found 47 of 55 crossing pipes and added no wrong pipe. Of 20 pipes crossing at
  35–55° (DN110–DN315, 6 mm noise) 3 were found before the 45° searches and 20 with them
  (diameter within 5 mm, angle within 0.1°); on 70 held-out scenes with pipes at 5–90° they
  added 2 found pipes and no wrong one. Of 80 pipes crossing at 60–90° at a 0.15–0.4 m floor
  step (DN110–DN315 resting on the upper level or on the lower one, 3–15 mm noise) 56 were
  found, diameter within 7 mm: 39 of the 41 on the upper level and 17 of the 39 on the lower
  one (17 of the 23 seen over at least half their run, none of the 16 running mostly under the
  upper level), and no wrong pipe was reported. A pipe lying across the floor a few centimetres
  from a step can be taken for its edge, and the step is then modelled at the pipe. 17 were
  found while every run beside a step was dropped, before only the step's face was left out of
  the search; and before an along-trench run at that search's limit with the rest of a pipe
  beside it was dropped, a DN200 or DN315 crossing at 60° came out in 3 scenes as one or two
  pieces at 34–36° (74–159 mm). The search across adds up to 0.17 s on the OpenTrench3D scans,
  the 45° searches 0.07–0.22 s more, and they found nothing more there.
- When the scan noise is over a quarter of a pipe's radius (small ducts in a noisy scan), its
  diameter and cover may be a few centimetres off. The analysis warns about it.
- A duct whose radius is under about 2.5 times the scan noise (DN50 at 10 mm noise, DN80 at
  16 mm) is often not detected. In 18 scenes of DN40–90 ducts at 9–20 mm noise, every duct
  above that size was found, but only 2 of the 14 below it, and those about 2 cm off.
- Small ducts that cover most of a narrow floor at high noise may not be detected. Depth is
  then measured to the floor beside them and can be 1–2 cm short. The analysis warns that
  something lies on the floor. In a sparse scan of a narrow trench (a few hundred points per
  m² on the floor) depth can be up to 4 cm short; the analysis then warns that the floor
  level could not be checked against the foot of the walls.
- On a floor undulating by ±1.5–5 cm along the trench (4–12 mm scan noise, 156 scenes), a
  pipe's diameter was up to 1 cm off in trenches 0.5 m or wider and up to 2.2 cm in narrower
  ones. No warning says so. A duct bending with such a floor (51 scenes, DN110–DN250, 4–12 mm
  noise) was within 5 mm in the 42 trenches 0.5 m or wider; in 0.4 m trenches a DN240 bending
  with a ±5 cm wave was missed at 8 and 12 mm noise.
- The floor is sampled every 0.25 m along the axis. One step in the floor, vertical or a ramp
  up to 1 m long, is modelled when it is 10 cm or more, both levels are seen over a metre each
  and the foot of the walls agrees with them. On 40 scenes with 0.15–0.45 m steps and 12 with
  0.3–0.45 m ramps over 0.15–0.8 m (6 mm noise, no pipes), mean depth was within 0.4 mm and
  4.5 mm, and no pipe was reported. A smaller step, a second step, or a step without the wall
  foot in view is sampled at the stations; a station whose window straddles it takes the
  lower level.
  On 70 held-out scenes with 0.16–0.4 m steps (DN110–DN315 along the trench, pipes crossing
  above them at 60–90°, empty trenches; 0–15° walls, 3–15 mm noise) all 81 pipes were found,
  diameter within 6 mm (mean 1.6 mm), and no wrong pipe was reported. On 70 more such scenes
  all 92 pipes were found (within 5 mm) and no wrong pipe. Before a level seen beside one wall
  only counted for a step, two pipes side by side that hid half the floor left the step
  unmodelled there: 89 were found, one 12 mm off, with one wrong pipe.
- A pipe 0.5–4 cm from a wall in a 10–13 mm noise scan makes the bottom width read about 2 mm
  narrow (up to 5 mm, 48 scenes). A pipe within about 1 cm of a wall was missed in 10 of 72
  scenes whose scan also held the wall directly behind it; no warning says so. Of 108 DN110
  or DN160 lying on the floor 0.5–2 cm from a wall (6–13 mm noise), 105 were sized within
  10 % (at least 1 cm) and three came out 17–55 mm small. Before a free fit with its bottom
  above the floor stopped passing for a pipe sunk in its bedding, 83 were (a DN110 at 10 mm
  noise came out 89–98 mm).
- Two pipes side by side were tested in 144 scenes (DN110 or DN160 pairs touching, 2 cm or
  5 cm apart, 6–16 mm noise). 287 of the 288 pipes were sized within 10 % (at least 1 cm), and
  11 of the pipes reported came out more than 15 mm off, 10 of them in DN110 pairs touching or
  2 cm apart at 13–16 mm noise. Before each pipe was refitted without the points it shares
  with the other, and a fit that cut into the floor was retried on the hypothesis's own width,
  the counts were 205 and 34 (a DN110 pair 5 cm apart at 16 mm noise was lost in 12 of 12
  scenes). Up to 10 mm noise every pipe of the 72 pairs was found, 2 mm small to 5 mm large.
  Two DN110 at 13–16 mm noise that touch or lie 2 cm apart were often taken as one 118–165 mm
  pipe, found with a 71–75 mm piece beside one of them, found up to 18 mm too large, or
  missed (and a DN160 pair 2 cm apart at 16 mm noise once as one 199 mm pipe). At 16 mm the
  DN110 diameters are reported as uncertain; at 13 mm no warning says so.
- A floor falling 14% across the trench next to a wall battered 17° read 2 cm too deep
  (one scene; cross-falls up to 12% next to vertical walls stay within about 6 mm).
- Depth is measured from a surface fitted to the ground around the opening: a plane, plus a
  smooth height field on cells of 0.2 m or more where the ground rises and falls beyond what
  a plane fits. On synthetic tilted, curved and stepped ground beside a 1 m trench it keeps
  within 3 cm of the ground beside the rims; a vertical step is smoothed over a few decimetres.
  A scan that frames the trench closely (a few decimetres of ground around a wide opening, or a
  bench seen to the edge of the scan) no longer tilts that ground into the trench: on such
  synthetic scenes it stays within 5 cm of the rims (it came out up to 0.66 m off). Where the
  ground around the opening was scanned beside one wall only, its height is refitted and its
  slope across the trench kept from the rest of the scan; a scan with nothing beyond the far
  wall can still put the ground under that rim (OpenTrench3D Heating Area 1 Site 6 part 6 is
  reported 0.32 m deep against about 1.1 m).
- Every measurement uses one straight axis. A trench that curves in plan is reported when
  its walls bow more than 10 cm off a straight line; its width can then be several
  centimetres off (9 cm for a 0.37 m trench bowing 57 cm over 9 m). A pipe that bends along a
  trench longer than 2 m is reported as straight runs of up to 2 m end to end, one utility each;
  the clearance check skips runs of one pipe.
- In a pit about as wide as it is long, the axis is ambiguous, so length and width may be
  swapped. The analysis warns about it, and searches the pipes along both axes, keeping the
  one along which they hold more points.
- On most OpenTrench3D photogrammetry captures the pipes found barely change with the random
  seed: the ground is fitted without random sampling, and the pipe search keeps the best of four
  random runs, counting only the cylinders that two runs agree on. Over seeds 0–7, five of the
  seven captures of the first comparison find the same runs at every seed (matched points vary
  by under 1%, false positives by at most 1,006 points). Since the pipe search sizes its bands
  from the scan noise, two development captures do not: `Water_Area_1/Area_1_Site_01` finds 2–3
  runs (41,400–62,872 matched points) and `Water_Area_3/Area_3_Site_02` 2–5 (240–19,103 false
  positives). Recall on the three test
  captures rose from 12% to 26% at 98.6% precision, and the analysis takes three to six times as
  long on them (see [docs/OPENTRENCH3D.md](docs/OPENTRENCH3D.md)). Since the search in stretches
  for pipes that bend and the end-wall rule, the Heating Area 2 capture finds nothing (a test
  capture, not inspected): recall on the three was then 12% at 97.1% precision; it is now 28% at
  76.3% (Water Area 5 finds four runs, one of them false). Over all 113 captures of the three
  test areas, TrenchTwin's utility IoU is 26.1% at 85.2% precision (26.0% before a pipe found in
  one 2 m stretch was grown into the next; 16.3% at 85.5% before the pipe search sized its bands
  from the scan noise where the floor is rough; 14.6% at 87.7% before the end-wall rule;
  keeping the floor beside a pipe as floor, dropping cylinders fitted to the trench's rim and
  keeping end walls whose foot lies behind their face raised precision from 83.0%). A
  research script that adds a trained point classifier's utility points inside TrenchTwin's pipe
  search reaches 50.6% there (74.0% precision, with the pipe search before that change), trained on
  197 captures of other areas; it needs RGB,
  labels no pipe geometry, and is not part of the analysis. With the optional learned segmentation
  (`AnalysisConfig.segmentation_weights`: a point network trained on the 197 development-area
  captures, which needs RGB and labels the utility points while the pipes stay fitted
  cylinders), the utility IoU over the 113 test captures is 81.8% at 92.7% precision and 87.4%
  recall, scored once. Trained also on simulated phone-LiDAR degradations (`--lidar`) for
  36,000 steps, it gives 85.8% there (95.2% precision) and 81.9% on the same captures degraded by
  10 mm depth noise, smoothing, holes and misregistered colour (42.0% for the first model; 73.7%
  under the most severe degradation, against 67.5% for a 3,000-step `--lidar` training). The
  analysis then also fits pipes to the segmented points: the reported pipes' surfaces cover
  86.1% of the annotated utility points of the test captures instead of 28.7%, at 91.8%
  precision instead of 80.9%, and every one of the 113 captures reports a pipe instead of 86.
  The points the network is sure are utility and no pipe explains (fittings, valve bodies,
  stretches no cylinder fits) are reported as utility parts, boxes: pipes and parts then cover
  89.3% of those points at 91.9% precision, scored once.
