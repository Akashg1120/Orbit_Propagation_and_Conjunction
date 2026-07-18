"""Continuous state interpolation for sampled poliastro trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.time import Time
from poliastro.twobody import Orbit
from scipy.interpolate import CubicHermiteSpline

from config import PropagationSettings
from propagation.propagator import PropagatedTrajectory, propagate_orbit


@dataclass
class Ephemeris:
    source_orbit: Orbit
    trajectory: PropagatedTrajectory
    _position_spline: CubicHermiteSpline

    @property
    def start(self) -> Time:
        return self.trajectory.start

    @property
    def end(self) -> Time:
        return self.trajectory.end

    @property
    def sample_epochs(self) -> Time:
        return self.trajectory.epochs

    @property
    def positions(self) -> u.Quantity:
        return self.trajectory.positions

    @property
    def velocities(self) -> u.Quantity:
        return self.trajectory.velocities

    @classmethod
    def from_trajectory(cls, trajectory: PropagatedTrajectory) -> "Ephemeris":
        position_values = np.asarray(
            trajectory.positions.to_value(u.km), dtype=float
        )
        velocity_values = np.asarray(
            trajectory.velocities.to_value(u.km / u.s), dtype=float
        )
        spline = CubicHermiteSpline(
            trajectory.offsets_seconds,
            position_values,
            velocity_values,
            axis=0,
            extrapolate=False,
        )
        return cls(
            source_orbit=trajectory.source_orbit,
            trajectory=trajectory,
            _position_spline=spline,
        )

    def state_at(self, epoch: Time) -> tuple[u.Quantity, u.Quantity]:
        if not epoch.isscalar:
            raise ValueError("state_at expects a scalar Astropy Time.")
        if epoch < self.start or epoch > self.end:
            raise ValueError("Requested epoch lies outside the ephemeris interval.")
        elapsed_seconds = (epoch - self.start).to_value(u.s)
        position = np.asarray(self._position_spline(elapsed_seconds)) * u.km
        velocity = (
            np.asarray(self._position_spline(elapsed_seconds, 1)) * u.km / u.s
        )
        return position, velocity

    def states_at_offsets(
        self, offsets_seconds: np.ndarray
    ) -> tuple[u.Quantity, u.Quantity]:
        offsets = np.asarray(offsets_seconds, dtype=float)
        duration_seconds = (self.end - self.start).to_value(u.s)
        if np.any(offsets < 0.0) or np.any(offsets > duration_seconds):
            raise ValueError("Offsets lie outside the ephemeris interval.")
        positions = np.asarray(self._position_spline(offsets)) * u.km
        velocities = np.asarray(self._position_spline(offsets, 1)) * u.km / u.s
        return positions, velocities


def build_ephemeris(
    initial_orbit: Orbit,
    start: Time,
    end: Time,
    settings: PropagationSettings,
) -> Ephemeris:
    """Propagate and build a continuous Hermite ephemeris."""
    trajectory = propagate_orbit(initial_orbit, start, end, settings)
    return Ephemeris.from_trajectory(trajectory)
