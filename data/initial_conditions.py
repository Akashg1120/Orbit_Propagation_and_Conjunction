"""Initial orbital elements for the two space objects."""

from __future__ import annotations

from dataclasses import dataclass

from astropy import units as u
from astropy.time import Time
from poliastro.bodies import Earth
from poliastro.twobody import Orbit


@dataclass(frozen=True)
class ClassicalElements:
    semi_major_axis: u.Quantity
    eccentricity: u.Quantity
    inclination: u.Quantity
    raan: u.Quantity
    argument_of_periapsis: u.Quantity
    true_anomaly: u.Quantity

    def validate(self) -> None:
        if self.semi_major_axis.to_value(u.km) <= 0.0:
            raise ValueError("Semi-major axis must be positive.")
        eccentricity = self.eccentricity.to_value(u.one)
        if not 0.0 <= eccentricity < 1.0:
            raise ValueError("Only elliptic orbits with 0 <= e < 1 are supported.")


@dataclass(frozen=True)
class SpaceObjectInitialCondition:
    name: str
    epoch: Time
    elements: ClassicalElements

    def to_orbit(self) -> Orbit:
        self.elements.validate()
        return Orbit.from_classical(
            Earth,
            self.elements.semi_major_axis.to(u.km),
            self.elements.eccentricity.to(u.one),
            self.elements.inclination.to(u.deg),
            self.elements.raan.to(u.deg),
            self.elements.argument_of_periapsis.to(u.deg),
            self.elements.true_anomaly.to(u.deg),
            epoch=self.epoch,
        )


PRIMARY = SpaceObjectInitialCondition(
    name="Protected satellite",
    epoch=Time("2026-07-19T00:00:00", scale="utc"),
    elements=ClassicalElements(
        semi_major_axis=7000.0 * u.km,
        eccentricity=0.0 * u.one,
        inclination=51.6 * u.deg,
        raan=20.0 * u.deg,
        argument_of_periapsis=0.0 * u.deg,
        true_anomaly=0.0 * u.deg,
    ),
)

SECONDARY = SpaceObjectInitialCondition(
    name="Conjuncting satellite",
    epoch=Time("2026-07-20T00:17:07.749565", scale="utc"),
    elements=ClassicalElements(
        semi_major_axis=7002.0 * u.km,
        eccentricity=0.00028563267637817766 * u.one,
        inclination=128.4 * u.deg,
        raan=20.0 * u.deg,
        argument_of_periapsis=0.0 * u.deg,
        true_anomaly=0.0001637 * u.deg,
    ),
)
