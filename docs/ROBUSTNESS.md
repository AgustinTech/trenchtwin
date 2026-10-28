# Synthetic robustness probes

This is an exploratory stress test of TrenchTwin 0.1.0, not field validation. Reproduce it
from the repository root with `.venv/bin/python benchmarks/run_robustness.py`. The scene
builder and scoring code are in `benchmarks/robustness_scenes.py` and
`benchmarks/run_robustness.py`; seeds are 17, 23 and 41. The input to `process` is only a
`PointCloud`: construction labels and references are never supplied to the detector.

All cases start from a 6 m by 1.2 m by 1.4 m synthetic trench at 31° yaw, sampled at
900 points/m². The baseline has one DN110 pipe, 4 mm surface noise and 0.2% uniform outliers.
The other cases change the *observed points* as follows:

- **Curved:** a 0.8 m sinusoidal lateral bend, applied to ground, walls and floor using
  the curve normal; no pipe. Length reference is the numerical centre-line arc length.
- **Partial occlusion:** remove all observations where the trench-frame longitudinal
  coordinate is within 1 m of the centre and the lateral coordinate is positive.
- **Clutter and noise:** 30 mm surface noise, 5% uniform outliers and 2,500 points on
  an irregular raised rubble patch in the trench.
- **Angled pipe:** a separately sampled upper-half cylinder 8° off the trench direction,
  with the corresponding floor visibility gap. Its ends remain inside the trench.

Pipe match means a detected axis is within 12 cm transverse to the known axis. Radius
and direction errors are reported only for a match. Errors below are signed: estimated
minus reference. A successful pipeline return or a passing QA verdict does not imply
accurate geometry; QA has no rule for a curved centre line.

| Case | Seed | Input points | Pipeline | Depth Δ (cm) | Width Δ (cm) | Length Δ (cm) | Pipe match | False pipes | Radius Δ (mm) | Axis Δ (°) | Curved centre-line max Δ (cm) | QA |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 17 | 96,429 | returned | +0.0 | +0.0 | +0.0 | 1/1 | 0 | +0.2 | 0.0 | — | pass |
| baseline | 23 | 96,413 | returned | -0.0 | +0.0 | -0.0 | 1/1 | 0 | -0.1 | 0.0 | — | pass |
| baseline | 41 | 96,415 | returned | -0.0 | -0.0 | +0.0 | 1/1 | 0 | -0.0 | 0.0 | — | pass |
| curved | 17 | 96,096 | returned | -0.0 | +61.8 | -15.4 | 0/0 | 6 | — | — | 48.0 | fail |
| curved | 23 | 96,096 | returned | -0.0 | +63.0 | -13.2 | 0/0 | 6 | — | — | 47.3 | fail |
| curved | 41 | 96,096 | returned | -0.0 | +61.7 | -18.2 | 0/0 | 6 | — | — | 47.5 | fail |
| partial_occlusion | 17 | 87,222 | returned | +0.0 | +0.0 | +0.0 | 1/1 | 0 | +0.2 | 0.0 | — | pass |
| partial_occlusion | 23 | 87,479 | returned | -0.0 | +0.0 | -0.0 | 1/1 | 0 | -0.0 | 0.0 | — | pass |
| partial_occlusion | 41 | 87,271 | returned | -0.0 | -0.0 | +0.0 | 1/1 | 0 | -0.0 | 0.0 | — | pass |
| clutter_noise | 17 | 103,549 | returned | -0.6 | +0.1 | +0.3 | 0/1 | 0 | — | — | — | pass |
| clutter_noise | 23 | 103,532 | returned | -0.6 | +0.1 | -0.1 | 0/1 | 0 | — | — | — | pass |
| clutter_noise | 41 | 103,534 | returned | -0.7 | -0.0 | +0.1 | 0/1 | 0 | — | — | — | pass |
| angled_pipe | 17 | 96,410 | returned | +0.0 | +0.0 | -0.0 | 0/1 | 0 | — | — | — | pass |
| angled_pipe | 23 | 96,452 | returned | -0.0 | -0.0 | -0.1 | 0/1 | 0 | — | — | — | pass |
| angled_pipe | 41 | 96,433 | returned | -0.0 | -0.0 | +0.0 | 0/1 | 0 | — | — | — | pass |

## Interpretation

In this run the curved case produced 18 false pipe detections across
three seeds; a straight centre line and rectangular footprint substantially
misrepresent the bend. The clutter/noise case matched
0/3 real pipes and produced 0 false
detections. The angled case matched 0/3 pipes; QA
nevertheless passed in 3/3 cases, so a green QA badge
cannot certify pipe-detection completeness. The partial occlusion case retained
its pipe in 3 of 3 cases under this one deliberately
moderate mask.

The curved and angled cases are outside the current straight-trench/near-parallel-pipe
contract. The table exposes both silent inaccuracies and explicit failures; it must not
be read as a population accuracy estimate. Three fixed seeds and one geometry per case
cannot represent scanner-specific depth noise, missing returns, registration drift,
colour, reflective pipes, water, soil or real site clutter. The original benchmark in
[BENCHMARK.md](BENCHMARK.md) covers the generator's supported straight geometry only.

A real LiDAR trench scan with independent tape/total-station reference remains necessary
before any claim about field measurement error. Use this report to target such a scan,
especially the curvature, occlusion and angled-pipe cases.
