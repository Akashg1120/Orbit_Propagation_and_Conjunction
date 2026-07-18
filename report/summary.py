"""Console, JSON, and CSV reporting."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from astropy import units as u
from astropy.time import Time

from conjunction.closest_approach import ConjunctionEvent
from maneuvers.evaluate import ManeuverCandidate


def format_utc(epoch: Time, precision: int = 6) -> str:
    utc_epoch = epoch.utc.replicate()
    utc_epoch.precision = precision
    return f"{utc_epoch.isot}Z"


def write_distance_history_csv(
    output_path: Path,
    epochs: Time,
    distances: u.Quantity,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch_utc", "relative_distance_km"])
        for epoch, distance in zip(epochs, distances):
            writer.writerow(
                [format_utc(epoch), f"{distance.to_value(u.km):.9f}"]
            )


def write_maneuver_candidates_csv(
    output_path: Path,
    candidates: list[ManeuverCandidate],
) -> None:
    columns = [
        "burn_epoch_utc",
        "lead_time_hours",
        "delta_v_r_m_s",
        "delta_v_t_m_s",
        "delta_v_n_m_s",
        "delta_v_magnitude_m_s",
        "tca_epoch_utc",
        "miss_distance_km",
        "improvement_km",
        "relative_speed_km_s",
        "collision_probability",
        "objective_value",
        "propellant_kg",
        "meets_target",
        "optimizer_success",
        "optimizer_function_evaluations",
        "surrogate_miss_distance_km",
        "surrogate_collision_probability",
        "optimizer_message",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for candidate in candidates:
            writer.writerow(
                {
                    "burn_epoch_utc": format_utc(candidate.burn_epoch),
                    "lead_time_hours": candidate.lead_time.to_value(u.hour),
                    "delta_v_r_m_s": candidate.delta_v_r_m_s,
                    "delta_v_t_m_s": candidate.delta_v_t_m_s,
                    "delta_v_n_m_s": candidate.delta_v_n_m_s,
                    "delta_v_magnitude_m_s": candidate.delta_v_m_s,
                    "tca_epoch_utc": format_utc(candidate.tca_epoch),
                    "miss_distance_km": candidate.miss_distance_km,
                    "improvement_km": candidate.improvement_km,
                    "relative_speed_km_s": candidate.relative_speed.to_value(
                        u.km / u.s
                    ),
                    "collision_probability": candidate.collision_probability,
                    "objective_value": candidate.objective_value,
                    "propellant_kg": candidate.propellant_kg,
                    "meets_target": candidate.meets_target,
                    "optimizer_success": candidate.optimizer_success,
                    "optimizer_function_evaluations": (
                        candidate.optimizer_function_evaluations
                    ),
                    "surrogate_miss_distance_km": (
                        candidate.surrogate_miss_distance.to_value(u.km)
                    ),
                    "surrogate_collision_probability": (
                        candidate.surrogate_collision_probability
                    ),
                    "optimizer_message": candidate.optimizer_message,
                }
            )


def _candidate_to_dict(candidate: ManeuverCandidate) -> dict:
    return {
        "burn_epoch_utc": format_utc(candidate.burn_epoch),
        "lead_time_hours": candidate.lead_time.to_value(u.hour),
        "delta_v_rtn_m_s": candidate.delta_v_rtn.to_value(u.m / u.s).tolist(),
        "delta_v_magnitude_m_s": candidate.delta_v_m_s,
        "tca_epoch_utc": format_utc(candidate.tca_epoch),
        "miss_distance_km": candidate.miss_distance_km,
        "improvement_km": candidate.improvement_km,
        "relative_speed_km_s": candidate.relative_speed.to_value(u.km / u.s),
        "collision_probability": candidate.collision_probability,
        "objective_value": candidate.objective_value,
        "propellant_kg": candidate.propellant_kg,
        "meets_target": candidate.meets_target,
        "optimizer_success": candidate.optimizer_success,
        "optimizer_message": candidate.optimizer_message,
        "optimizer_function_evaluations": candidate.optimizer_function_evaluations,
        "surrogate_miss_distance_km": candidate.surrogate_miss_distance.to_value(
            u.km
        ),
        "surrogate_collision_probability": (
            candidate.surrogate_collision_probability
        ),
    }


def build_summary(
    analysis_start: Time,
    analysis_end: Time,
    baseline: ConjunctionEvent,
    candidates: list[ManeuverCandidate],
    collision_probability: float | None,
) -> dict:
    recommended = candidates[0] if candidates else None
    return {
        "analysis_start_utc": format_utc(analysis_start),
        "analysis_end_utc": format_utc(analysis_end),
        "model_scope": {
            "propagation": "two-body gravity with optional J2",
            "covariance": "fixed 3x3 inertial position covariance; not propagated",
            "maneuver": "continuous three-component RTN impulse",
        },
        "baseline": {
            "tca_utc": format_utc(baseline.epoch),
            "miss_distance_km": baseline.miss_distance_km,
            "relative_speed_km_s": baseline.relative_speed_km_s,
            "relative_position_km": baseline.relative_position.to_value(u.km).tolist(),
            "relative_velocity_km_s": baseline.relative_velocity.to_value(
                u.km / u.s
            ).tolist(),
            "collision_probability": collision_probability,
        },
        "candidate_count": len(candidates),
        "recommended_candidate": (
            _candidate_to_dict(recommended) if recommended is not None else None
        ),
        "software": {
            "propagation": "poliastro CowellPropagator",
            "tca_optimization": "scipy.optimize.minimize_scalar",
            "maneuver_optimization": "scipy.optimize.differential_evolution",
            "collision_probability": "scipy.integrate.quad",
            "interpolation": "scipy.interpolate.CubicHermiteSpline",
            "units_and_time": "astropy.units and astropy.time",
        },
    }


def write_summary_json(output_path: Path, summary: dict) -> None:
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)


def print_summary(summary: dict) -> None:
    baseline = summary["baseline"]
    print("\nOrbit conjunction analysis")
    print(
        f"Analysis interval: {summary['analysis_start_utc']} "
        f"to {summary['analysis_end_utc']}"
    )
    print(f"TCA: {baseline['tca_utc']}")
    print(f"Miss distance: {baseline['miss_distance_km']:.6f} km")
    print(f"Relative speed: {baseline['relative_speed_km_s']:.6f} km/s")
    probability = baseline["collision_probability"]
    if probability is not None:
        print(f"Fixed-covariance collision probability: {probability:.8e}")

    recommended = summary["recommended_candidate"]
    if recommended is None:
        print("No maneuver candidate was evaluated.")
        return

    delta_v = recommended["delta_v_rtn_m_s"]
    print("Recommended optimized maneuver")
    print(f"Burn epoch: {recommended['burn_epoch_utc']}")
    print(
        "RTN delta-v: "
        f"[{delta_v[0]:.6f}, {delta_v[1]:.6f}, {delta_v[2]:.6f}] m/s"
    )
    print(
        f"Delta-v magnitude: {recommended['delta_v_magnitude_m_s']:.6f} m/s"
    )
    print(
        "Post-maneuver collision probability: "
        f"{recommended['collision_probability']:.8e}"
    )
    print(
        "Post-maneuver miss distance: "
        f"{recommended['miss_distance_km']:.6f} km"
    )
    print(f"Objective value: {recommended['objective_value']:.6f}")
    print(f"Meets target: {recommended['meets_target']}")
