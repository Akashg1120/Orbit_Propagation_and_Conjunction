"""Editable settings for the simplified conjunction demonstration.

No command-line parser or external configuration file is used. Modify the
constants in this module and the orbital elements in data/initial_conditions.py,
then run ``python main.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.time import Time


@dataclass(frozen=True)
class AnalysisSettings:
    start: Time = field(
        default_factory=lambda: Time("2026-07-19T00:00:00", scale="utc")
    )
    duration: u.Quantity = 7.0 * u.day


@dataclass(frozen=True)
class PropagationSettings:
    """Low-fidelity demonstration model: two-body gravity with optional J2."""

    include_j2: bool = False
    relative_tolerance: float = 1.0e-10
    ephemeris_step: u.Quantity = 30.0 * u.s


@dataclass(frozen=True)
class ConjunctionSettings:
    expected_tca: Time | None = field(
        default_factory=lambda: Time(
            "2026-07-20T00:17:07.749565", scale="utc"
        )
    )
    search_half_window: u.Quantity = 2.0 * u.hour
    coarse_step: u.Quantity = 60.0 * u.s
    maximum_events: int = 10


@dataclass(frozen=True)
class ManeuverSettings:
    """Settings for continuous RTN maneuver optimization.

    The optimizer builds a local linear sensitivity model at each burn lead
    time, optimizes a three-component RTN impulse with SciPy, and then validates
    the optimized impulse with a full nonlinear repropagation.
    """

    burn_lead_times: tuple[u.Quantity, ...] = (
        24.0 * u.hour,
        12.0 * u.hour,
        6.0 * u.hour,
        3.0 * u.hour,
        1.0 * u.hour,
    )
    maximum_delta_v: u.Quantity = 0.50 * u.m / u.s
    sensitivity_delta_v: u.Quantity = 0.01 * u.m / u.s
    target_miss_distance: u.Quantity = 5.0 * u.km
    evaluation_half_window: u.Quantity = 3.0 * u.hour
    coarse_step: u.Quantity = 60.0 * u.s
    maneuver_ephemeris_step: u.Quantity = 60.0 * u.s
    wet_mass: u.Quantity = 500.0 * u.kg
    specific_impulse: u.Quantity = 220.0 * u.s

    # Normalized weighted objective:
    # J = w_pc * Pc/Pc_baseline
    #   + w_dv * ||dv||/dv_max
    #   + w_miss * target/(target + miss_distance)
    collision_probability_weight: float = 0.65
    delta_v_weight: float = 0.15
    miss_distance_weight: float = 0.20

    optimizer_max_iterations: int = 35
    optimizer_population_multiplier: int = 8
    optimizer_tolerance: float = 1.0e-6
    optimizer_seed: int = 24_680


@dataclass(frozen=True)
class CollisionProbabilitySettings:
    """Fixed position covariance used at every evaluated encounter.

    The covariance is not propagated. The same inertial 3 x 3 position
    covariance matrices are projected into each encounter plane.
    """

    enabled: bool = True
    hard_body_radius: u.Quantity = 10.0 * u.m
    quadrature_absolute_tolerance: float = 1.0e-12
    quadrature_relative_tolerance: float = 1.0e-8
    primary_position_covariance: u.Quantity = field(
        default_factory=lambda: np.diag([0.0004, 0.0025, 0.0004]) * u.km**2
    )
    secondary_position_covariance: u.Quantity = field(
        default_factory=lambda: np.diag([0.0009, 0.0036, 0.0009]) * u.km**2
    )


@dataclass(frozen=True)
class OutputSettings:
    directory: Path = Path("output")
    distance_history_step: u.Quantity = 300.0 * u.s
    save_orbit_plot: bool = True
    save_distance_plot: bool = True
    save_maneuver_plot: bool = True


ANALYSIS = AnalysisSettings()
PROPAGATION = PropagationSettings()
CONJUNCTION = ConjunctionSettings()
MANEUVERS = ManeuverSettings()
COLLISION_PROBABILITY = CollisionProbabilitySettings()
OUTPUT = OutputSettings()
