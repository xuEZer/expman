"""Bounded local estimates for per-Stage resource peaks.

Resource admission needs a conservative estimate, but a sparse high-dimensional
regression can turn modest uncertainty in log space into an arbitrarily large
number after exponentiation. The scheduler therefore uses nearby, finite
observations from the same Stage. A capped host or GPU sample is a lower bound
and receives one fixed bump; it is never extrapolated into an unbounded tail.

Neighborhoods are measured over the Stage's declared configuration variables,
exactly as the duration model measures them, so both models agree on what a
"nearby" configuration is.
"""

from dataclasses import dataclass, field
from math import ceil, isfinite

from expman.estimation.time_model import Encoding, variable_distance
from expman.settings import settings


@dataclass
class LocalQuantileEstimator:
    """A bounded high-quantile estimate from nearby configuration samples.

    ``encoding`` supplies one row per encoded run and ``indices`` maps a run id to
    its row. With only a few samples the Stage-wide observations are safer than a
    spurious feature split. Once enough samples exist, only the closest
    configurations participate. A sample marked as a lower bound can only
    raise the estimate from measured peaks or the cold-start default.
    """

    encoding: Encoding
    indices: dict
    default: float
    quantile: float = field(default_factory=lambda: settings.peak_quantile)
    margin: float = field(default_factory=lambda: settings.peak_bump_margin)
    include_zero: bool = False
    observations: list[tuple[int, float]] = field(default_factory=list)
    _baseline_samples: list[tuple[int, float]] = field(default_factory=list, init=False)
    floors: dict = field(default_factory=dict)

    def record(self, run_id, value, *, capped=False, lower_bound_only=False):
        """Add one finite observation, applying one bounded cap retry bump."""
        row = self.indices.get(run_id)
        if row is None or not isinstance(value, (int, float)):
            return
        value = float(value)
        if not isfinite(value) or value < 0 or (value == 0 and not self.include_zero):
            return
        adjusted = value * self.margin if capped else value
        sample = (row, adjusted)
        self.observations.append(sample)
        if not lower_bound_only:
            self._baseline_samples.append(sample)
        if capped:
            self.floors[run_id] = max(self.floors.get(run_id, 0.0), adjusted)

    def _distance(self, left: int, right: int) -> float:
        """Mean per-variable disagreement between two observed sample rows."""
        rows = self.encoding.rows
        return variable_distance(self.encoding, rows[left], rows[right])

    def _nearby_quantile(self, row, observations):
        if len(observations) >= settings.local_min_samples:
            observations = sorted(
                observations, key=lambda item: self._distance(row, item[0])
            )[: settings.local_neighbors]
        ordered = sorted(value for _, value in observations)
        # Higher order statistic: never interpolate below the selected sample.
        position = max(0, min(len(ordered) - 1, ceil(self.quantile * len(ordered)) - 1))
        return ordered[position]

    def estimate(self, run_id):
        """Return a finite conservative local estimate for ``run_id``."""
        floor = self.floors.get(run_id, 0.0)
        index = self.indices.get(run_id)
        if index is None or not self.observations:
            return max(self.default, floor)
        estimate = self._nearby_quantile(index, self.observations)
        if len(self._baseline_samples) < len(self.observations):
            # Select complete neighbors independently: repeated low cutoffs must
            # not displace a measured peak, even for identical configurations.
            baseline = (
                self._nearby_quantile(index, self._baseline_samples)
                if self._baseline_samples
                else self.default
            )
            estimate = max(estimate, baseline)
        return max(estimate, floor)


@dataclass
class PeakCeiling:
    """Largest adjusted host peak of a successful final Stage for the ETA slot forecast."""

    ceiling_kb: float = 0.0

    @classmethod
    def from_history(cls, history):
        ceiling = cls()
        for entry in history:
            ceiling.record(entry)
        return ceiling

    def record(self, entry):
        peak = entry.get("peak_kb")
        if not isinstance(peak, (int, float)) or not isfinite(peak) or peak <= 0:
            return
        adjusted = (
            float(peak) * settings.peak_bump_margin
            if entry.get("capped")
            else float(peak)
        )
        self.ceiling_kb = max(self.ceiling_kb, adjusted)
