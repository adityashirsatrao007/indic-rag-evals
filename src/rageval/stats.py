"""Bootstrap confidence intervals for comparing retrievers (standard library).

Questions about the same paragraph are not independent: if a retriever cannot
find a paragraph for one question it will probably struggle with the next one
too.  Resampling single questions would ignore that and report intervals that
are too narrow, so whole *clusters* (all questions sharing a gold document) are
resampled instead.

Comparisons are paired: both retrievers are scored on the same resampled
questions, which removes the variance that comes from some questions simply
being harder than others.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Hashable, Sequence

__all__ = ["Interval", "cluster_bootstrap", "paired_difference"]

DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 13


@dataclass(frozen=True)
class Interval:
    """A point estimate with a percentile bootstrap interval."""

    mean: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        """True when the whole interval is on one side of zero."""
        return self.low > 0.0 or self.high < 0.0


def cluster_bootstrap(
    values: Sequence[float],
    clusters: Sequence[Hashable],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Interval:
    """Mean of *values* with an interval from resampling whole *clusters*."""
    if len(values) != len(clusters):
        raise ValueError("values and clusters must align")
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    totals: dict[Hashable, list[float]] = {}
    for value, cluster in zip(values, clusters):
        entry = totals.setdefault(cluster, [0.0, 0])
        entry[0] += value
        entry[1] += 1
    groups = list(totals.values())

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        sample = rng.choices(groups, k=len(groups))
        means.append(sum(g[0] for g in sample) / sum(g[1] for g in sample))
    means.sort()
    tail = (1.0 - confidence) / 2.0
    last = len(means) - 1
    return Interval(
        mean=sum(values) / len(values),
        low=means[round(tail * last)],
        high=means[round((1.0 - tail) * last)],
    )


def paired_difference(
    candidate: Sequence[float],
    baseline: Sequence[float],
    clusters: Sequence[Hashable],
    **kwargs: float,
) -> Interval:
    """Interval for ``candidate - baseline`` scored on the same questions."""
    if len(candidate) != len(baseline):
        raise ValueError("candidate and baseline must cover the same questions")
    return cluster_bootstrap(
        [a - b for a, b in zip(candidate, baseline)], clusters, **kwargs
    )
