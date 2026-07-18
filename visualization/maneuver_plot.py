"""Collision-avoidance optimization trade-space visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from astropy import units as u

from maneuvers.evaluate import ManeuverCandidate


def plot_maneuver_trade_space(
    candidates: list[ManeuverCandidate],
    output_path: Path,
) -> None:
    """Plot delta-v against collision probability and miss distance."""
    if not candidates:
        return

    delta_v = [candidate.delta_v_m_s for candidate in candidates]
    probabilities = [
        max(candidate.collision_probability, 1.0e-16) for candidate in candidates
    ]
    miss_distances = [candidate.miss_distance_km for candidate in candidates]
    labels = [f"{candidate.lead_time.to_value(u.hour):g} h" for candidate in candidates]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(delta_v, probabilities)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Delta-v magnitude [m/s]")
    axes[0].set_ylabel("Post-maneuver collision probability")
    axes[0].set_title("Risk versus maneuver cost")
    axes[0].grid(True)

    axes[1].scatter(delta_v, miss_distances)
    axes[1].set_xlabel("Delta-v magnitude [m/s]")
    axes[1].set_ylabel("Post-maneuver miss distance [km]")
    axes[1].set_title("Separation versus maneuver cost")
    axes[1].grid(True)

    for index, label in enumerate(labels):
        axes[0].annotate(label, (delta_v[index], probabilities[index]))
        axes[1].annotate(label, (delta_v[index], miss_distances[index]))

    figure.suptitle("Optimized RTN maneuver trade space")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
