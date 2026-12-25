"""Read times and probabilities off a SurvivalResult.

Within a bin the event is equally likely at any time, as in SurvivalPFN's own
HistogramDistribution, so survival is linear between edges.

Answers that depend on times past `max_observed_time` are NaN. No context row was followed
that long, so the histogram there is the model's extrapolation, and a plausible number would
hide that. NaN is not infinity: the event may still happen, only the time is unknown.
"""

# Adapted from HistogramDistribution in SurvivalPFN (Apache-2.0) and rewritten in numpy;
# see THIRD_PARTY_NOTICES.md.

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from crake.api import InvalidRequestError, SurvivalResult

Floats = npt.NDArray[np.float64]


def median(result: SurvivalResult) -> Floats:
    """[rows]: when the event has happened with probability one half, or NaN."""
    return quantiles(result, [0.5])[:, 0]


def quantiles(result: SurvivalResult, levels: Sequence[float]) -> Floats:
    """[rows, len(levels)]: when the event has happened with probability `level`.

    NaN if that is after `max_observed_time` or after the last edge.
    """
    if any(not 0 < level < 1 for level in levels):
        raise InvalidRequestError("quantile levels lie strictly between 0 and 1")
    edges = result.edges.astype(np.float64)
    cdf = _cdf_at_edges(result)
    row = np.arange(len(edges))
    times = np.full((len(edges), len(levels)), np.nan)
    for i, level in enumerate(levels):
        reached = cdf[:, -1] >= level
        rows = row[reached]
        right = (cdf[reached] < level).sum(axis=1)
        start, stop = edges[rows, right - 1], edges[rows, right]
        below, above = cdf[rows, right - 1], cdf[rows, right]
        times[rows, i] = start + (level - below) / (above - below) * (stop - start)
    times[times > result.max_observed_time] = np.nan
    return times


def survival_at(result: SurvivalResult, times: Sequence[float]) -> Floats:
    """[rows, len(times)]: the probability that the event is later than each time.

    NaN for times after `max_observed_time`.
    """
    edges = result.edges.astype(np.float64)
    cdf = _cdf_at_edges(result)
    at = np.asarray(times, dtype=np.float64)
    observed = at <= result.max_observed_time
    survival = np.full((len(edges), len(at)), np.nan)
    survival[:, observed] = _survival(edges, cdf, at[observed])
    return survival


def restricted_mean(result: SurvivalResult, horizon: float) -> Floats:
    """[rows]: the expected event-free time between 0 and `horizon`.

    NaN if `horizon` is after `max_observed_time`.
    """
    if not horizon >= 0:
        raise InvalidRequestError("the horizon must be at least 0")
    if horizon > result.max_observed_time:
        return np.full(len(result.edges), np.nan)
    edges = result.edges.astype(np.float64)
    cdf = _cdf_at_edges(result)
    at_horizon = _survival(edges, cdf, np.array([horizon]))[:, 0]
    survival = np.where(edges > horizon, at_horizon[:, None], 1 - cdf)
    edges = np.minimum(edges, horizon)
    # Survival is 1 before the first edge and constant after the last one.
    before = edges[:, 0]
    after = (horizon - edges[:, -1]) * at_horizon
    return before + np.trapezoid(survival, edges, axis=1) + after


def _cdf_at_edges(result: SurvivalResult) -> Floats:
    # Whatever the bins lack to sum to 1 is the probability of an event after the last edge.
    cdf = np.cumsum(result.probabilities, axis=1, dtype=np.float64)
    return np.pad(cdf, ((0, 0), (1, 0))).clip(0, 1)


def _survival(edges: Floats, cdf: Floats, times: Floats) -> Floats:
    right = np.empty((len(edges), len(times)), dtype=np.intp)
    for i, row in enumerate(edges):
        right[i] = np.searchsorted(row, times)
    right = right.clip(1, edges.shape[1] - 1)
    start = np.take_along_axis(edges, right - 1, axis=1)
    below = np.take_along_axis(cdf, right - 1, axis=1)
    above = np.take_along_axis(cdf, right, axis=1)
    width = np.take_along_axis(edges, right, axis=1) - start
    # Bins can be empty intervals: SurvivalPFN's edges may repeat a context time.
    fraction = np.divide(
        times - start, width, out=np.zeros_like(width), where=width > 0
    )
    survival = 1 - (below + fraction.clip(0, 1) * (above - below))
    return np.where(times >= edges[:, -1:], 1 - cdf[:, -1:], survival)
