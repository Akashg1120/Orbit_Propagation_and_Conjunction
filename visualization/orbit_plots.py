"""Three-dimensional orbit visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from astropy import units as u

from conjunction.interpolation import Ephemeris


def plot_orbits(
    primary: Ephemeris,
    secondary: Ephemeris,
    output_path: Path,
) -> None:
    primary_position = primary.positions.to_value(u.km)
    secondary_position = secondary.positions.to_value(u.km)

    figure = plt.figure(figsize=(9, 7))
    axes = figure.add_subplot(111, projection="3d")
    axes.plot(
        primary_position[:, 0],
        primary_position[:, 1],
        primary_position[:, 2],
        label="Primary",
    )
    axes.plot(
        secondary_position[:, 0],
        secondary_position[:, 1],
        secondary_position[:, 2],
        label="Secondary",
    )
    axes.scatter([0.0], [0.0], [0.0], s=60, label="Earth center")
    axes.set_xlabel("ECI x [km]")
    axes.set_ylabel("ECI y [km]")
    axes.set_zlabel("ECI z [km]")
    axes.set_title("Seven-day propagated trajectories")
    axes.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
