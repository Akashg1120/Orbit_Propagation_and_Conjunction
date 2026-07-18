"""Orbit propagation and sampled trajectory generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.time import Time, TimeDelta
from poliastro.twobody import Orbit
from poliastro.twobody.sampling import EpochsArray

from config import PropagationSettings
from propagation.dynamics import create_cowell_propagator


@dataclass(frozen=True)
class PropagatedTrajectory:
    source_orbit: Orbit
    start: Time
    end: Time
    epochs: Time
    offsets_seconds: np.ndarray
    positions: u.Quantity
    velocities: u.Quantity


def _sample_offsets(duration_seconds: float, step_seconds: float) -> np.ndarray:
    offsets = np.arange(0.0, duration_seconds, step_seconds, dtype=float)
    if offsets.size == 0 or offsets[0] != 0.0:
        offsets = np.insert(offsets, 0, 0.0)
    if duration_seconds - offsets[-1] > 1.0e-9:
        offsets = np.append(offsets, duration_seconds)
    else:
        offsets[-1] = duration_seconds
    return offsets


def propagate_orbit(
    initial_orbit: Orbit,
    start: Time,
    end: Time,
    settings: PropagationSettings,
) -> PropagatedTrajectory:
    """Propagate an orbit onto a common sampled interval using poliastro."""
    if end <= start:
        raise ValueError("Propagation end must be after propagation start.")

    step_seconds = settings.ephemeris_step.to_value(u.s)
    if step_seconds <= 0.0:
        raise ValueError("Ephemeris step must be positive.")

    propagator = create_cowell_propagator(settings)
    seconds_to_start = (start - initial_orbit.epoch).to_value(u.s)
    if abs(seconds_to_start) <= 1.0e-12:
        orbit_at_start = initial_orbit
    else:
        orbit_at_start = initial_orbit.propagate(start, method=propagator)

    duration_seconds = (end - start).to_value(u.s)
    offsets_seconds = _sample_offsets(duration_seconds, step_seconds)
    epochs = start + TimeDelta(offsets_seconds, format="sec")

    ephemeris = orbit_at_start.to_ephem(
        strategy=EpochsArray(epochs=epochs, method=propagator)
    )
    positions, velocities = ephemeris.rv()
    return PropagatedTrajectory(
        source_orbit=initial_orbit,
        start=start,
        end=end,
        epochs=epochs,
        offsets_seconds=offsets_seconds,
        positions=positions.to(u.km),
        velocities=velocities.to(u.km / u.s),
    )
