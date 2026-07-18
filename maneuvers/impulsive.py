"""Impulsive RTN maneuver construction and propellant calculations."""

from __future__ import annotations

import math

import numpy as np
from astropy import units as u
from astropy.constants import g0
from astropy.time import Time
from poliastro.bodies import Earth
from poliastro.twobody import Orbit

from propagation.frames import rtn_vector_to_inertial


def delta_v_magnitude(delta_v_rtn: u.Quantity) -> u.Quantity:
    """Return the norm of a three-component RTN impulse."""
    values = np.asarray(delta_v_rtn.to_value(u.m / u.s), dtype=float)
    if values.shape != (3,):
        raise ValueError("delta_v_rtn must contain [radial, transverse, normal].")
    return np.linalg.norm(values) * u.m / u.s


def apply_rtn_impulse(
    position: u.Quantity,
    velocity: u.Quantity,
    epoch: Time,
    delta_v_rtn: u.Quantity,
) -> Orbit:
    """Apply a three-component RTN impulse and return the post-burn orbit."""
    magnitude = delta_v_magnitude(delta_v_rtn)
    if magnitude <= 0.0 * u.m / u.s:
        raise ValueError("Impulse magnitude must be positive.")

    inertial_delta_v = rtn_vector_to_inertial(
        delta_v_rtn.to(u.km / u.s),
        position,
        velocity,
    )
    return Orbit.from_vectors(
        Earth,
        position.to(u.km),
        velocity.to(u.km / u.s) + inertial_delta_v,
        epoch=epoch,
    )


def propellant_required(
    delta_v: u.Quantity,
    wet_mass: u.Quantity,
    specific_impulse: u.Quantity,
) -> u.Quantity:
    """Estimate propellant using the Tsiolkovsky rocket equation."""
    wet_mass = wet_mass.to(u.kg)
    specific_impulse = specific_impulse.to(u.s)
    if wet_mass <= 0.0 * u.kg or specific_impulse <= 0.0 * u.s:
        raise ValueError("Wet mass and specific impulse must be positive.")

    if np.shape(delta_v) == (3,):
        magnitude = delta_v_magnitude(delta_v)
    else:
        magnitude = abs(delta_v).to(u.m / u.s)
    exponent = -(magnitude / (g0 * specific_impulse)).decompose().value
    return (wet_mass * (1.0 - math.exp(exponent))).to(u.kg)
