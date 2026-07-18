"""Encounter-plane geometry and deterministic collision probability."""

from __future__ import annotations

import math

import numpy as np
from astropy import units as u
from scipy.integrate import quad
from scipy.stats import norm


def encounter_plane_basis(
    relative_position: u.Quantity,
    relative_velocity: u.Quantity,
) -> np.ndarray:
    """Return a two-axis orthonormal basis normal to relative velocity."""
    position = np.asarray(relative_position.to_value(u.km), dtype=float)
    velocity = np.asarray(relative_velocity.to_value(u.km / u.s), dtype=float)
    speed = np.linalg.norm(velocity)
    if speed == 0.0:
        raise ValueError("Encounter plane is undefined for zero relative velocity.")

    velocity_hat = velocity / speed
    projected_position = position - np.dot(position, velocity_hat) * velocity_hat
    if np.linalg.norm(projected_position) < 1.0e-12:
        trial = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(trial, velocity_hat)) > 0.9:
            trial = np.array([0.0, 1.0, 0.0])
        projected_position = trial - np.dot(trial, velocity_hat) * velocity_hat

    first_axis = projected_position / np.linalg.norm(projected_position)
    second_axis = np.cross(velocity_hat, first_axis)
    second_axis /= np.linalg.norm(second_axis)
    return np.vstack((first_axis, second_axis))


def project_encounter_distribution(
    relative_position: u.Quantity,
    relative_velocity: u.Quantity,
    primary_position_covariance: u.Quantity,
    secondary_position_covariance: u.Quantity,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the relative mean and fixed covariance into the encounter plane."""
    basis = encounter_plane_basis(relative_position, relative_velocity)
    combined_covariance = (
        primary_position_covariance.to_value(u.km**2)
        + secondary_position_covariance.to_value(u.km**2)
    )
    mean = basis @ relative_position.to_value(u.km)
    covariance = basis @ combined_covariance @ basis.T
    covariance = 0.5 * (covariance + covariance.T)

    eigenvalues = np.linalg.eigvalsh(covariance)
    if np.any(eigenvalues <= 0.0):
        raise ValueError("Encounter-plane covariance must be positive definite.")
    return mean, covariance


def _gaussian_probability_inside_circle(
    mean: np.ndarray,
    covariance: np.ndarray,
    radius: float,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> float:
    """Integrate a correlated 2-D Gaussian over a circle using 1-D quadrature."""
    if radius <= 0.0:
        raise ValueError("Hard-body radius must be positive.")

    variance_x = float(covariance[0, 0])
    variance_y = float(covariance[1, 1])
    covariance_xy = float(covariance[0, 1])
    if variance_x <= 0.0 or variance_y <= 0.0:
        raise ValueError("Covariance diagonal entries must be positive.")

    sigma_x = math.sqrt(variance_x)
    conditional_variance = variance_y - covariance_xy**2 / variance_x
    conditional_variance = max(conditional_variance, np.finfo(float).eps)
    conditional_sigma = math.sqrt(conditional_variance)

    def integrand(x_value: float) -> float:
        y_limit = math.sqrt(max(0.0, radius**2 - x_value**2))
        density_x = norm.pdf(x_value, loc=mean[0], scale=sigma_x)
        conditional_mean = mean[1] + (
            covariance_xy / variance_x
        ) * (x_value - mean[0])
        upper = norm.cdf(
            y_limit,
            loc=conditional_mean,
            scale=conditional_sigma,
        )
        lower = norm.cdf(
            -y_limit,
            loc=conditional_mean,
            scale=conditional_sigma,
        )
        return float(density_x * (upper - lower))

    probability, _ = quad(
        integrand,
        -radius,
        radius,
        epsabs=absolute_tolerance,
        epsrel=relative_tolerance,
        limit=100,
    )
    return float(np.clip(probability, 0.0, 1.0))


def estimate_collision_probability(
    relative_position: u.Quantity,
    relative_velocity: u.Quantity,
    primary_position_covariance: u.Quantity,
    secondary_position_covariance: u.Quantity,
    hard_body_radius: u.Quantity,
    absolute_tolerance: float = 1.0e-12,
    relative_tolerance: float = 1.0e-8,
) -> float:
    """Compute fixed-covariance encounter-plane collision probability.

    The position covariance is not propagated. It is assumed to be applicable
    at the evaluated encounter and expressed in the same inertial frame as the
    relative state.
    """
    if absolute_tolerance <= 0.0 or relative_tolerance <= 0.0:
        raise ValueError("Quadrature tolerances must be positive.")

    mean, covariance = project_encounter_distribution(
        relative_position,
        relative_velocity,
        primary_position_covariance,
        secondary_position_covariance,
    )
    return _gaussian_probability_inside_circle(
        mean,
        covariance,
        hard_body_radius.to_value(u.km),
        absolute_tolerance,
        relative_tolerance,
    )
