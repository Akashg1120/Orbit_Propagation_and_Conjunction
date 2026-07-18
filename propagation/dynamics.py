"""Cowell force models used by poliastro."""

from __future__ import annotations

import numpy as np
from astropy import units as u
from poliastro.bodies import Earth
from poliastro.core.perturbations import J2_perturbation
from poliastro.core.propagation import func_twobody
from poliastro.twobody.propagation import CowellPropagator

from config import PropagationSettings


def j2_dynamics(t0: float, state: np.ndarray, gravitational_parameter: float) -> np.ndarray:
    """Return two-body plus J2 state derivatives in km and seconds."""
    derivative = func_twobody(t0, state, gravitational_parameter)
    ax, ay, az = J2_perturbation(
        t0,
        state,
        gravitational_parameter,
        J2=Earth.J2.value,
        R=Earth.R.to_value(u.km),
    )
    return derivative + np.array([0.0, 0.0, 0.0, ax, ay, az])


def create_cowell_propagator(settings: PropagationSettings) -> CowellPropagator:
    """Create the poliastro Cowell propagator for the configured force model."""
    if settings.relative_tolerance <= 0.0:
        raise ValueError("Propagation relative tolerance must be positive.")
    if settings.include_j2:
        return CowellPropagator(
            rtol=settings.relative_tolerance,
            f=j2_dynamics,
        )
    return CowellPropagator(rtol=settings.relative_tolerance)
