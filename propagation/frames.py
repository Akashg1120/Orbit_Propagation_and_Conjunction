"""Reference-frame transformations for maneuver construction."""

from __future__ import annotations

import numpy as np
from astropy import units as u


def rtn_basis(position: u.Quantity, velocity: u.Quantity) -> np.ndarray:
    """Return the inertial-to-RTN basis as columns [R, T, N]."""
    r = np.asarray(position.to_value(u.km), dtype=float)
    v = np.asarray(velocity.to_value(u.km / u.s), dtype=float)

    r_norm = np.linalg.norm(r)
    angular_momentum = np.cross(r, v)
    h_norm = np.linalg.norm(angular_momentum)
    if r_norm == 0.0 or h_norm == 0.0:
        raise ValueError("RTN frame is undefined for a degenerate state.")

    radial = r / r_norm
    normal = angular_momentum / h_norm
    transverse = np.cross(normal, radial)
    transverse /= np.linalg.norm(transverse)
    return np.column_stack((radial, transverse, normal))


def rtn_vector_to_inertial(
    rtn_vector: u.Quantity,
    position: u.Quantity,
    velocity: u.Quantity,
) -> u.Quantity:
    """Transform a three-component RTN vector into the inertial frame."""
    if np.shape(rtn_vector) != (3,):
        raise ValueError("rtn_vector must contain exactly three components.")
    basis = rtn_basis(position, velocity)
    return (basis @ rtn_vector.to_value(rtn_vector.unit)) * rtn_vector.unit
