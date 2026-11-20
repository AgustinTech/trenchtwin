"""Analysis and QA configuration. All lengths in metres."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass(slots=True)
class QAConfig:
    """Acceptance thresholds. ``None`` disables a design-target check."""

    #: Fewer input points than this fails the scan.
    min_points: int = 1_000
    #: Plan density below this (points/m2) warns.
    min_density_pts_m2: float = 100.0
    #: Fraction of stations with floor data below this warns.
    min_floor_coverage: float = 0.90

    min_depth: float = 0.50
    max_depth: float = 6.00
    #: Design depth and tolerance (mean depth must be within ±tol).
    design_depth: float | None = None
    depth_tolerance: float = 0.05

    #: Minimum bottom width.
    min_width: float = 0.40
    design_width: float | None = None
    width_tolerance: float = 0.05

    #: |floor slope| above this warns (percent).
    max_floor_slope_pct: float = 5.0
    #: Design floor fall (percent) and tolerance. Compared by magnitude: which end of a scan
    #: is station 0 is arbitrary, so the direction of fall is reported, not checked.
    design_slope_pct: float | None = None
    slope_tolerance_pct: float = 0.2
    #: RMS floor unevenness above this warns.
    max_floor_roughness: float = 0.05

    #: Minimum cover over utilities (ground to crown); below fails.
    min_utility_cover: float = 0.60
    #: Minimum clear distance between two utilities; below warns.
    min_utility_clearance: float = 0.20

    #: Depth beyond which near-vertical walls need shoring (Spanish practice: 1.30 m).
    shoring_depth: float = 1.30
    #: Walls steeper than this (degrees from horizontal) count as unsupported.
    safe_wall_angle_deg: float = 60.0


@dataclass(slots=True)
class AnalysisConfig:
    #: Voxel size for downsampling before analysis (0 disables).
    voxel_size: float = 0.02
    #: Statistical outlier removal: neighbours and std-dev multiplier (k=0 disables).
    outlier_k: int = 8
    outlier_std: float = 3.0
    #: Distance between reported cross-sections.
    section_interval: float = 1.0
    #: Half thickness of the slab used for each cross-section.
    section_half_width: float = 0.05
    #: Longitudinal profile sampling step.
    profile_step: float = 0.25
    #: Utility detection.
    utility_min_points: int = 40
    utility_min_radius: float = 0.02
    utility_max_radius: float = 0.80
    #: RANSAC iterations for plane / cylinder fits.
    ransac_iterations: int = 400
    #: Seed for every random choice. Same input + config -> same output.
    seed: int = 0
    #: Trained utility segmentation network (``scripts/opentrench_segment.py``; needs
    #: ``trenchtwin[learned]`` and a coloured scan). Utility labels then come from the network
    #: instead of the fitted pipes, and cylinders are also fitted to the utility points it marks
    #: that no found pipe explains. None: off.
    segmentation_weights: str | None = None
    qa: QAConfig = field(default_factory=QAConfig)

    def __post_init__(self) -> None:
        """Validate field values; raise ``ValueError`` for illegal combinations."""
        if self.voxel_size < 0:
            raise ValueError("voxel_size must be >= 0 (use 0 to disable downsampling)")
        if self.section_interval <= 0:
            raise ValueError("section_interval must be > 0")
        if self.profile_step <= 0:
            raise ValueError("profile_step must be > 0")
        if self.ransac_iterations <= 0:
            raise ValueError("ransac_iterations must be > 0")
        if not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if self.utility_min_radius <= 0:
            raise ValueError("utility_min_radius must be > 0")
        if self.utility_max_radius <= self.utility_min_radius:
            raise ValueError("utility_max_radius must be > utility_min_radius")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AnalysisConfig:
        """Build from a (possibly partial) dict. Unknown keys raise ``ValueError``."""
        data = dict(data or {})
        qa_data = data.pop("qa", None) or {}
        known = {f.name for f in fields(cls)} - {"qa"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown analysis config keys: {sorted(unknown)}")
        qa_known = {f.name for f in fields(QAConfig)}
        qa_unknown = set(qa_data) - qa_known
        if qa_unknown:
            raise ValueError(f"unknown QA config keys: {sorted(qa_unknown)}")
        return cls(**data, qa=QAConfig(**qa_data))
