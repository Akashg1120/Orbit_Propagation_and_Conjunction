"""Time and distance of closest-approach computation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.time import Time
from scipy.optimize import minimize_scalar

from conjunction.interpolation import Ephemeris


@dataclass(frozen=True)
class ConjunctionEvent:
    epoch: Time
    miss_distance: u.Quantity
    relative_speed: u.Quantity
    relative_position: u.Quantity
    relative_velocity: u.Quantity

    @property
    def miss_distance_km(self) -> float:
        return float(self.miss_distance.to_value(u.km))

    @property
    def relative_speed_km_s(self) -> float:
        return float(self.relative_speed.to_value(u.km / u.s))


def relative_state(
    epoch: Time,
    primary: Ephemeris,
    secondary: Ephemeris,
) -> tuple[u.Quantity, u.Quantity]:
    primary_r, primary_v = primary.state_at(epoch)
    secondary_r, secondary_v = secondary.state_at(epoch)
    return (
        (secondary_r - primary_r).to(u.km),
        (secondary_v - primary_v).to(u.km / u.s),
    )


def find_closest_approaches(
    primary: Ephemeris,
    secondary: Ephemeris,
    start: Time,
    end: Time,
    coarse_step: u.Quantity = 60.0 * u.s,
    maximum_events: int = 10,
) -> list[ConjunctionEvent]:
    """Screen distance samples and refine local minima with SciPy."""
    duration_seconds = (end - start).to_value(u.s)
    coarse_step_seconds = coarse_step.to_value(u.s)
    if duration_seconds <= 0.0:
        raise ValueError("Search end must be after search start.")
    if coarse_step_seconds <= 0.0:
        raise ValueError("Coarse search step must be positive.")
    if maximum_events <= 0:
        raise ValueError("maximum_events must be positive.")

    sample_count = max(3, int(np.ceil(duration_seconds / coarse_step_seconds)) + 1)
    times_seconds = np.linspace(0.0, duration_seconds, sample_count)

    def squared_distance(elapsed_seconds: float) -> float:
        epoch = start + float(elapsed_seconds) * u.s
        delta_r, _ = relative_state(epoch, primary, secondary)
        delta_r_km = delta_r.to_value(u.km)
        return float(np.dot(delta_r_km, delta_r_km))

    sampled_distance_squared = np.array(
        [squared_distance(value) for value in times_seconds], dtype=float
    )

    brackets: list[tuple[float, float]] = []
    for index in range(1, sample_count - 1):
        left = sampled_distance_squared[index - 1]
        center = sampled_distance_squared[index]
        right = sampled_distance_squared[index + 1]
        if center <= left and center <= right and (center < left or center < right):
            brackets.append((times_seconds[index - 1], times_seconds[index + 1]))

    candidate_times = [0.0, duration_seconds]
    for lower, upper in brackets:
        result = minimize_scalar(
            squared_distance,
            bounds=(lower, upper),
            method="bounded",
            options={"xatol": 1.0e-6},
        )
        if result.success:
            candidate_times.append(float(result.x))

    candidate_times.sort()
    unique_times: list[float] = []
    for value in candidate_times:
        if not unique_times or abs(value - unique_times[-1]) > 1.0e-3:
            unique_times.append(value)

    events: list[ConjunctionEvent] = []
    for elapsed_seconds in unique_times:
        epoch = start + elapsed_seconds * u.s
        delta_r, delta_v = relative_state(epoch, primary, secondary)
        events.append(
            ConjunctionEvent(
                epoch=epoch,
                miss_distance=np.linalg.norm(delta_r.to_value(u.km)) * u.km,
                relative_speed=(
                    np.linalg.norm(delta_v.to_value(u.km / u.s)) * u.km / u.s
                ),
                relative_position=delta_r,
                relative_velocity=delta_v,
            )
        )

    events.sort(key=lambda event: event.miss_distance.to_value(u.km))
    return events[:maximum_events]
