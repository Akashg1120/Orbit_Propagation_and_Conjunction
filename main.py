"""Run the seven-day orbit propagation and conjunction analysis.

Edit config.py and data/initial_conditions.py, then execute:

    python main.py
"""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator

from astropy import units as u

from config import (
    ANALYSIS,
    COLLISION_PROBABILITY,
    CONJUNCTION,
    MANEUVERS,
    OUTPUT,
    PROPAGATION,
)
from conjunction.closest_approach import find_closest_approaches
from conjunction.collision_metrics import estimate_collision_probability
from conjunction.interpolation import build_ephemeris
from data.initial_conditions import PRIMARY, SECONDARY
from maneuvers.evaluate import evaluate_maneuvers
from report.summary import (
    build_summary,
    print_summary,
    write_distance_history_csv,
    write_maneuver_candidates_csv,
    write_summary_json,
)
from visualization.distance_plot import distance_history, plot_distance_history
from visualization.maneuver_plot import plot_maneuver_trade_space
from visualization.orbit_plots import plot_orbits


@contextmanager
def timed_section(name: str, timings: dict[str, float]) -> Iterator[None]:
    """Measure one workflow section using a high-resolution monotonic clock."""

    print(f"[START] {name}", flush=True)
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        timings[name] = elapsed
        print(f"[DONE ] {name}: {elapsed:.3f} s", flush=True)


def print_timing_summary(timings: dict[str, float], total_seconds: float) -> None:
    """Print elapsed time for each section and for the complete workflow."""

    print("\nWorkflow timing")
    print("-" * 52)
    for name, elapsed_seconds in timings.items():
        print(f"{name:<38} {elapsed_seconds:>10.3f} s")
    print("-" * 52)
    print(f"{'Total':<38} {total_seconds:>10.3f} s")


def run() -> dict:
    workflow_start = perf_counter()
    timings: dict[str, float] = {}

    with timed_section("Initialize analysis interval", timings):
        analysis_start = ANALYSIS.start
        analysis_end = analysis_start + ANALYSIS.duration

    with timed_section("Propagate primary satellite", timings):
        primary = build_ephemeris(
            PRIMARY.to_orbit(),
            analysis_start,
            analysis_end,
            PROPAGATION,
        )

    with timed_section("Propagate secondary satellite", timings):
        secondary = build_ephemeris(
            SECONDARY.to_orbit(),
            analysis_start,
            analysis_end,
            PROPAGATION,
        )

    with timed_section("Determine conjunction search window", timings):
        if CONJUNCTION.expected_tca is None:
            search_start = analysis_start
            search_end = analysis_end
        else:
            search_start = max(
                analysis_start,
                CONJUNCTION.expected_tca - CONJUNCTION.search_half_window,
            )
            search_end = min(
                analysis_end,
                CONJUNCTION.expected_tca + CONJUNCTION.search_half_window,
            )

    with timed_section("Find closest approach", timings):
        events = find_closest_approaches(
            primary,
            secondary,
            search_start,
            search_end,
            coarse_step=CONJUNCTION.coarse_step,
            maximum_events=CONJUNCTION.maximum_events,
        )
        if not events:
            raise RuntimeError("No closest-approach event was found.")
        baseline = events[0]

    with timed_section("Estimate collision probability", timings):
        collision_probability = None
        if COLLISION_PROBABILITY.enabled:
            collision_probability = estimate_collision_probability(
                baseline.relative_position,
                baseline.relative_velocity,
                COLLISION_PROBABILITY.primary_position_covariance,
                COLLISION_PROBABILITY.secondary_position_covariance,
                COLLISION_PROBABILITY.hard_body_radius,
                COLLISION_PROBABILITY.quadrature_absolute_tolerance,
                COLLISION_PROBABILITY.quadrature_relative_tolerance,
            )

    with timed_section("Evaluate avoidance maneuvers", timings):
        candidates = evaluate_maneuvers(
            primary,
            secondary,
            baseline,
            collision_probability,
            analysis_end,
            PROPAGATION,
            MANEUVERS,
            COLLISION_PROBABILITY,
        )

    with timed_section("Generate distance history", timings):
        epochs, distances = distance_history(
            primary,
            secondary,
            analysis_start,
            analysis_end,
            OUTPUT.distance_history_step,
        )

    with timed_section("Write tabular outputs", timings):
        OUTPUT.directory.mkdir(parents=True, exist_ok=True)
        write_distance_history_csv(
            OUTPUT.directory / "distance_history.csv",
            epochs,
            distances,
        )
        write_maneuver_candidates_csv(
            OUTPUT.directory / "maneuver_candidates.csv",
            candidates,
        )

    with timed_section("Generate visualizations", timings):
        if OUTPUT.save_orbit_plot:
            plot_orbits(primary, secondary, OUTPUT.directory / "orbits.png")
        if OUTPUT.save_distance_plot:
            plot_distance_history(
                epochs,
                distances,
                OUTPUT.directory / "distance_history.png",
            )
        if OUTPUT.save_maneuver_plot:
            plot_maneuver_trade_space(
                candidates,
                OUTPUT.directory / "maneuver_trade.png",
            )

    with timed_section("Build and write summary", timings):
        summary = build_summary(
            analysis_start,
            analysis_end,
            baseline,
            candidates,
            collision_probability,
        )
        write_summary_json(OUTPUT.directory / "summary.json", summary)
        print_summary(summary)

    total_seconds = perf_counter() - workflow_start
    print_timing_summary(timings, total_seconds)

    # Retain timings in the returned object for callers using run() programmatically.
    summary["workflow_timings_seconds"] = {
        **timings,
        "Total": total_seconds,
    }
    return summary


if __name__ == "__main__":
    run()
