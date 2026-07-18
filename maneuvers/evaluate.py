"""Optimize and nonlinearly validate collision-avoidance maneuvers."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from astropy import units as u
from astropy.time import Time

from config import (
    CollisionProbabilitySettings,
    ManeuverSettings,
    PropagationSettings,
)
from conjunction.closest_approach import ConjunctionEvent, find_closest_approaches
from conjunction.collision_metrics import estimate_collision_probability
from conjunction.interpolation import Ephemeris, build_ephemeris
from maneuvers.impulsive import (
    apply_rtn_impulse,
    delta_v_magnitude,
    propellant_required,
)
from maneuvers.optimizer import (
    maneuver_objective,
    optimize_rtn_impulse,
    rank_candidates,
)


@dataclass(frozen=True)
class ManeuverCandidate:
    burn_epoch: Time
    lead_time: u.Quantity
    delta_v_rtn: u.Quantity
    delta_v: u.Quantity
    tca_epoch: Time
    miss_distance: u.Quantity
    improvement: u.Quantity
    relative_speed: u.Quantity
    collision_probability: float
    objective_value: float
    propellant: u.Quantity
    meets_target: bool
    optimizer_success: bool
    optimizer_message: str
    optimizer_function_evaluations: int
    surrogate_miss_distance: u.Quantity
    surrogate_collision_probability: float

    @property
    def delta_v_m_s(self) -> float:
        return float(self.delta_v.to_value(u.m / u.s))

    @property
    def delta_v_r_m_s(self) -> float:
        return float(self.delta_v_rtn[0].to_value(u.m / u.s))

    @property
    def delta_v_t_m_s(self) -> float:
        return float(self.delta_v_rtn[1].to_value(u.m / u.s))

    @property
    def delta_v_n_m_s(self) -> float:
        return float(self.delta_v_rtn[2].to_value(u.m / u.s))

    @property
    def miss_distance_km(self) -> float:
        return float(self.miss_distance.to_value(u.km))

    @property
    def improvement_km(self) -> float:
        return float(self.improvement.to_value(u.km))

    @property
    def propellant_kg(self) -> float:
        return float(self.propellant.to_value(u.kg))


def _build_encounter_sensitivity(
    primary: Ephemeris,
    secondary: Ephemeris,
    baseline: ConjunctionEvent,
    burn_epoch: Time,
    propagation_settings: PropagationSettings,
    maneuver_settings: ManeuverSettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate one-sided encounter-state sensitivity to R, T, and N impulses."""
    position, velocity = primary.state_at(burn_epoch)
    epsilon = maneuver_settings.sensitivity_delta_v.to_value(u.m / u.s)
    if epsilon <= 0.0:
        raise ValueError("sensitivity_delta_v must be positive.")

    sensitivity_settings = replace(
        propagation_settings,
        ephemeris_step=maneuver_settings.maneuver_ephemeris_step,
    )
    position_sensitivity = np.zeros((3, 3), dtype=float)
    velocity_sensitivity = np.zeros((3, 3), dtype=float)

    secondary_position, secondary_velocity = secondary.state_at(baseline.epoch)
    baseline_position = baseline.relative_position.to_value(u.km)
    baseline_velocity = baseline.relative_velocity.to_value(u.km / u.s)

    for axis in range(3):
        perturbation = np.zeros(3, dtype=float)
        perturbation[axis] = epsilon
        postburn_orbit = apply_rtn_impulse(
            position,
            velocity,
            burn_epoch,
            perturbation * u.m / u.s,
        )
        perturbed = build_ephemeris(
            postburn_orbit,
            burn_epoch,
            baseline.epoch,
            sensitivity_settings,
        )
        perturbed_position, perturbed_velocity = perturbed.state_at(baseline.epoch)
        relative_position = (secondary_position - perturbed_position).to_value(u.km)
        relative_velocity = (
            secondary_velocity - perturbed_velocity
        ).to_value(u.km / u.s)
        position_sensitivity[:, axis] = (
            relative_position - baseline_position
        ) / epsilon
        velocity_sensitivity[:, axis] = (
            relative_velocity - baseline_velocity
        ) / epsilon

    return position_sensitivity, velocity_sensitivity


def evaluate_maneuvers(
    primary: Ephemeris,
    secondary: Ephemeris,
    baseline: ConjunctionEvent,
    baseline_collision_probability: float | None,
    analysis_end: Time,
    propagation_settings: PropagationSettings,
    maneuver_settings: ManeuverSettings,
    collision_settings: CollisionProbabilitySettings,
) -> list[ManeuverCandidate]:
    """Optimize one continuous RTN impulse at each configured lead time.

    A finite-difference sensitivity model makes the SciPy optimization cheap.
    Only the optimized result for each lead time is then fully repropagated and
    evaluated at its new closest approach.
    """
    candidates: list[ManeuverCandidate] = []
    validation_settings = replace(
        propagation_settings,
        ephemeris_step=maneuver_settings.maneuver_ephemeris_step,
    )

    total_cases = len(maneuver_settings.burn_lead_times)
    for index, lead_time in enumerate(maneuver_settings.burn_lead_times, start=1):
        burn_epoch = baseline.epoch - lead_time.to(u.s)
        print(
            f"  Maneuver optimization {index}/{total_cases}: "
            f"lead time {lead_time.to_value(u.hour):g} h",
            flush=True,
        )
        if burn_epoch <= primary.start or burn_epoch >= baseline.epoch:
            print("    skipped: burn epoch outside available ephemeris", flush=True)
            continue

        position_sensitivity, velocity_sensitivity = _build_encounter_sensitivity(
            primary,
            secondary,
            baseline,
            burn_epoch,
            propagation_settings,
            maneuver_settings,
        )
        optimized = optimize_rtn_impulse(
            baseline.relative_position,
            baseline.relative_velocity,
            position_sensitivity,
            velocity_sensitivity,
            baseline_collision_probability,
            maneuver_settings,
            collision_settings,
        )

        impulse = optimized.delta_v_rtn
        impulse_magnitude = delta_v_magnitude(impulse)
        if impulse_magnitude <= 1.0e-9 * u.m / u.s:
            event = baseline
        else:
            position, velocity = primary.state_at(burn_epoch)
            postburn_orbit = apply_rtn_impulse(
                position,
                velocity,
                burn_epoch,
                impulse,
            )
            search_start = max(
                burn_epoch,
                baseline.epoch - maneuver_settings.evaluation_half_window,
            )
            search_end = min(
                analysis_end,
                baseline.epoch + maneuver_settings.evaluation_half_window,
            )
            maneuvered = build_ephemeris(
                postburn_orbit,
                burn_epoch,
                search_end,
                validation_settings,
            )
            events = find_closest_approaches(
                maneuvered,
                secondary,
                search_start,
                search_end,
                coarse_step=maneuver_settings.coarse_step,
                maximum_events=1,
            )
            if not events:
                print("    skipped: no post-maneuver TCA found", flush=True)
                continue
            event = events[0]

        if collision_settings.enabled:
            probability = estimate_collision_probability(
                event.relative_position,
                event.relative_velocity,
                collision_settings.primary_position_covariance,
                collision_settings.secondary_position_covariance,
                collision_settings.hard_body_radius,
                collision_settings.quadrature_absolute_tolerance,
                collision_settings.quadrature_relative_tolerance,
            )
        else:
            probability = 0.0

        objective = maneuver_objective(
            probability,
            impulse_magnitude,
            event.miss_distance,
            baseline_collision_probability,
            maneuver_settings,
        )
        candidate = ManeuverCandidate(
            burn_epoch=burn_epoch,
            lead_time=lead_time,
            delta_v_rtn=impulse,
            delta_v=impulse_magnitude,
            tca_epoch=event.epoch,
            miss_distance=event.miss_distance,
            improvement=event.miss_distance - baseline.miss_distance,
            relative_speed=event.relative_speed,
            collision_probability=probability,
            objective_value=objective.total,
            propellant=propellant_required(
                impulse,
                maneuver_settings.wet_mass,
                maneuver_settings.specific_impulse,
            ),
            meets_target=bool(
                event.miss_distance >= maneuver_settings.target_miss_distance
            ),
            optimizer_success=optimized.success,
            optimizer_message=optimized.message,
            optimizer_function_evaluations=optimized.function_evaluations,
            surrogate_miss_distance=optimized.surrogate_miss_distance,
            surrogate_collision_probability=optimized.surrogate_collision_probability,
        )
        candidates.append(candidate)
        print(
            "    validated: "
            f"|dv|={candidate.delta_v_m_s:.6f} m/s, "
            f"miss={candidate.miss_distance_km:.6f} km, "
            f"Pc={candidate.collision_probability:.6e}, "
            f"J={candidate.objective_value:.6f}",
            flush=True,
        )

    return rank_candidates(candidates)
