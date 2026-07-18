"""Continuous three-axis RTN maneuver optimization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from scipy.optimize import differential_evolution

from config import CollisionProbabilitySettings, ManeuverSettings
from conjunction.collision_metrics import estimate_collision_probability


@dataclass(frozen=True)
class ManeuverObjective:
    total: float
    collision_probability_term: float
    delta_v_term: float
    miss_distance_term: float


@dataclass(frozen=True)
class ManeuverOptimizationResult:
    delta_v_rtn: u.Quantity
    surrogate_relative_position: u.Quantity
    surrogate_relative_velocity: u.Quantity
    surrogate_miss_distance: u.Quantity
    surrogate_collision_probability: float
    objective: ManeuverObjective
    success: bool
    message: str
    function_evaluations: int


def maneuver_objective(
    collision_probability: float,
    delta_v_magnitude: u.Quantity,
    miss_distance: u.Quantity,
    baseline_collision_probability: float | None,
    settings: ManeuverSettings,
) -> ManeuverObjective:
    """Evaluate the normalized multi-objective scalar cost."""
    weights = np.array(
        [
            settings.collision_probability_weight,
            settings.delta_v_weight,
            settings.miss_distance_weight,
        ],
        dtype=float,
    )
    if np.any(weights < 0.0) or np.sum(weights) <= 0.0:
        raise ValueError("Maneuver objective weights must be nonnegative and nonzero.")
    weights /= np.sum(weights)

    baseline_reference = max(
        float(baseline_collision_probability or 0.0),
        1.0e-12,
    )
    pc_term = min(max(float(collision_probability), 0.0) / baseline_reference, 10.0)

    maximum_delta_v = settings.maximum_delta_v.to_value(u.m / u.s)
    delta_v_term = delta_v_magnitude.to_value(u.m / u.s) / maximum_delta_v

    target = settings.target_miss_distance.to_value(u.km)
    miss = max(miss_distance.to_value(u.km), 0.0)
    miss_term = target / (target + miss)

    total = float(
        weights[0] * pc_term
        + weights[1] * delta_v_term
        + weights[2] * miss_term
    )
    return ManeuverObjective(
        total=total,
        collision_probability_term=float(pc_term),
        delta_v_term=float(delta_v_term),
        miss_distance_term=float(miss_term),
    )


def optimize_rtn_impulse(
    baseline_relative_position: u.Quantity,
    baseline_relative_velocity: u.Quantity,
    position_sensitivity: np.ndarray,
    velocity_sensitivity: np.ndarray,
    baseline_collision_probability: float | None,
    maneuver_settings: ManeuverSettings,
    collision_settings: CollisionProbabilitySettings,
) -> ManeuverOptimizationResult:
    """Optimize RTN delta-v using a linearized encounter-state surrogate.

    The sensitivity matrices map RTN impulse components in m/s to changes in
    relative position [km] and relative velocity [km/s] at baseline TCA. The
    optimized result must subsequently be validated by nonlinear propagation.
    """
    position_sensitivity = np.asarray(position_sensitivity, dtype=float)
    velocity_sensitivity = np.asarray(velocity_sensitivity, dtype=float)
    if position_sensitivity.shape != (3, 3):
        raise ValueError("position_sensitivity must be a 3 x 3 matrix.")
    if velocity_sensitivity.shape != (3, 3):
        raise ValueError("velocity_sensitivity must be a 3 x 3 matrix.")

    maximum_delta_v = maneuver_settings.maximum_delta_v.to_value(u.m / u.s)
    if maximum_delta_v <= 0.0:
        raise ValueError("maximum_delta_v must be positive.")

    baseline_position_km = baseline_relative_position.to_value(u.km)
    baseline_velocity_km_s = baseline_relative_velocity.to_value(u.km / u.s)

    def evaluate_vector(delta_v_components: np.ndarray) -> tuple[
        ManeuverObjective,
        u.Quantity,
        u.Quantity,
        u.Quantity,
        float,
    ]:
        delta_v_components = np.asarray(delta_v_components, dtype=float)
        magnitude = np.linalg.norm(delta_v_components) * u.m / u.s
        predicted_position = (
            baseline_position_km + position_sensitivity @ delta_v_components
        ) * u.km
        predicted_velocity = (
            baseline_velocity_km_s + velocity_sensitivity @ delta_v_components
        ) * u.km / u.s
        miss_distance = np.linalg.norm(predicted_position.to_value(u.km)) * u.km

        if collision_settings.enabled:
            probability = estimate_collision_probability(
                predicted_position,
                predicted_velocity,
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
            magnitude,
            miss_distance,
            baseline_collision_probability,
            maneuver_settings,
        )
        return (
            objective,
            predicted_position,
            predicted_velocity,
            miss_distance,
            probability,
        )

    def scalar_objective(delta_v_components: np.ndarray) -> float:
        objective, _, _, _, _ = evaluate_vector(delta_v_components)
        magnitude_ratio = np.linalg.norm(delta_v_components) / maximum_delta_v
        sphere_penalty = 0.0
        if magnitude_ratio > 1.0:
            sphere_penalty = 100.0 * (magnitude_ratio - 1.0) ** 2
        return objective.total + sphere_penalty

    bounds = [(-maximum_delta_v, maximum_delta_v)] * 3
    result = differential_evolution(
        scalar_objective,
        bounds=bounds,
        maxiter=maneuver_settings.optimizer_max_iterations,
        popsize=maneuver_settings.optimizer_population_multiplier,
        tol=maneuver_settings.optimizer_tolerance,
        seed=maneuver_settings.optimizer_seed,
        polish=True,
        workers=1,
        updating="immediate",
        x0=np.zeros(3),
    )

    optimized_components = np.asarray(result.x, dtype=float)
    magnitude = np.linalg.norm(optimized_components)
    if magnitude > maximum_delta_v:
        optimized_components *= maximum_delta_v / magnitude

    objective, predicted_position, predicted_velocity, miss_distance, probability = (
        evaluate_vector(optimized_components)
    )
    return ManeuverOptimizationResult(
        delta_v_rtn=optimized_components * u.m / u.s,
        surrogate_relative_position=predicted_position,
        surrogate_relative_velocity=predicted_velocity,
        surrogate_miss_distance=miss_distance,
        surrogate_collision_probability=probability,
        objective=objective,
        success=bool(result.success),
        message=str(result.message),
        function_evaluations=int(result.nfev),
    )


def rank_candidates(candidates: list) -> list:
    """Rank nonlinear validated candidates by the configured objective value."""
    return sorted(candidates, key=lambda candidate: candidate.objective_value)


def recommended_candidate(candidates: list):
    """Return the lowest-objective candidate, or None when none were evaluated."""
    ranked = rank_candidates(candidates)
    return ranked[0] if ranked else None
