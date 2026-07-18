"""Relative-distance history computation and plotting."""

from __future__ import annotations

from datetime import timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.time import Time, TimeDelta

from conjunction.interpolation import Ephemeris


def distance_history(
    primary: Ephemeris,
    secondary: Ephemeris,
    start: Time,
    end: Time,
    step: u.Quantity,
) -> tuple[Time, u.Quantity]:
    step_seconds = step.to_value(u.s)
    if step_seconds <= 0.0:
        raise ValueError("Distance-history step must be positive.")
    duration_seconds = (end - start).to_value(u.s)
    offsets = np.arange(0.0, duration_seconds, step_seconds, dtype=float)
    if offsets.size == 0 or duration_seconds - offsets[-1] > 1.0e-9:
        offsets = np.append(offsets, duration_seconds)

    primary_position, _ = primary.states_at_offsets(offsets)
    secondary_position, _ = secondary.states_at_offsets(offsets)
    distances = (
        np.linalg.norm(
            (secondary_position - primary_position).to_value(u.km), axis=1
        )
        * u.km
    )
    epochs = start + TimeDelta(offsets, format="sec")
    return epochs, distances


def plot_distance_history(
    epochs: Time,
    distances: u.Quantity,
    output_path: Path,
) -> None:
    datetimes = epochs.to_datetime(timezone=timezone.utc)
    figure, axes = plt.subplots(figsize=(10, 5))
    axes.plot(datetimes, distances.to_value(u.km))
    axes.set_xlabel("UTC epoch")
    axes.set_ylabel("Relative distance [km]")
    axes.set_title("Seven-day relative-distance history")
    axes.grid(True)
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
