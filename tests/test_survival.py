import timeit

import numpy as np
import pytest

from crake.api import InvalidRequestError, SurvivalResult
from crake.survival import median, quantiles, restricted_mean, survival_at

LEVELS = [0.05, 0.25, 0.5, 0.75, 0.9]


def histogram(edges, probabilities, max_observed_time=1e9):
    return SurvivalResult(
        edges=np.array(edges, dtype=np.float32),
        probabilities=np.array(probabilities, dtype=np.float32),
        max_observed_time=max_observed_time,
    )


def upstream_pair(first_edge, tail_logit=0.0, rows=40, bins=30):
    """The same random histograms as SurvivalPFN's distribution and as a result."""
    torch = pytest.importorskip("torch")
    utils = pytest.importorskip("survivalpfn.models.utils")
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    widths = rng.uniform(0.05, 2, (rows, bins))
    edges = first_edge + np.pad(np.cumsum(widths, axis=1), ((0, 0), (1, 0)))
    logits = rng.normal(size=(rows, bins + 1))
    logits[:, -1] += tail_logit
    edges = torch.tensor(edges, dtype=torch.float32)
    distribution = utils.HistogramDistribution(
        bin_edges=edges,
        bin_centers=(edges[:, 1:] + edges[:, :-1]) / 2,
        logits=torch.tensor(logits, dtype=torch.float32),
    )
    return distribution, histogram(edges.numpy(), distribution.probs[:, :-1].numpy())


@pytest.mark.parametrize("first_edge", [0.0, 0.7])
def test_survival_matches_upstream(first_edge):
    torch = pytest.importorskip("torch")
    distribution, result = upstream_pair(first_edge)
    # Before the first edge, on edges, between them, and past every last edge.
    times = np.concatenate([[-1, 0, 0.3], result.edges[0], np.linspace(0, 80, 200)])
    expected = distribution.survival_function(torch.tensor(times, dtype=torch.float32))
    actual = survival_at(result, times.tolist())
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_survival_at_repeated_edges_matches_upstream():
    torch = pytest.importorskip("torch")
    utils = pytest.importorskip("survivalpfn.models.utils")
    edges = torch.tensor([[0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 3.0]])
    probabilities = torch.tensor([[0.1, 0.1, 0.2, 0.2, 0.1, 0.1, 0.2]])
    distribution = utils.HistogramDistribution(
        bin_edges=edges, bin_centers=edges[:, 1:], logits=probabilities.log()
    )
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    np.testing.assert_allclose(
        survival_at(histogram(edges.numpy(), probabilities[:, :-1].numpy()), times),
        distribution.survival_function(torch.tensor(times)),
        atol=1e-6,
    )


@pytest.mark.parametrize("tail_logit", [0.0, 3.5])
def test_median_matches_upstream(tail_logit):
    distribution, result = upstream_pair(0.7, tail_logit)
    expected = distribution.median().numpy()
    unreached = np.isinf(expected)
    assert unreached.any() == (tail_logit > 0)
    assert not unreached.all()
    expected[unreached] = np.nan
    np.testing.assert_allclose(median(result), expected, rtol=1e-5)


def test_quantiles_invert_upstream_survival():
    torch = pytest.importorskip("torch")
    distribution, result = upstream_pair(0.7, tail_logit=-3)
    times = quantiles(result, LEVELS)
    assert np.isfinite(times).all()
    for i, level in enumerate(LEVELS):
        survival = distribution.survival_at(
            torch.tensor(times[:, i], dtype=torch.float32)
        )
        # Upstream takes float32 times, which moves the survival in narrow bins.
        np.testing.assert_allclose(survival, 1 - level, atol=1e-5)


@pytest.mark.parametrize("first_edge", [0.0, 0.7])
def test_restricted_mean_to_the_last_edge_matches_upstream(first_edge):
    distribution, result = upstream_pair(first_edge)
    # Upstream integrates from the first edge, although its survival is 1 before it.
    expected = distribution.rmst().numpy() + first_edge
    for i, last_edge in enumerate(result.edges[:, -1]):
        actual = restricted_mean(result.slice(i, i + 1), float(last_edge))
        np.testing.assert_allclose(actual, expected[i], rtol=1e-5)


@pytest.mark.parametrize("horizon", [0.0, 0.4, 5.0, 20.0, 70.0])
def test_restricted_mean_integrates_upstream_survival(horizon):
    torch = pytest.importorskip("torch")
    distribution, result = upstream_pair(0.7)
    grid = np.linspace(0, horizon, 100_001)
    survival = distribution.survival_function(torch.tensor(grid, dtype=torch.float32))
    expected = np.trapezoid(survival.numpy().astype(np.float64), grid, axis=1)
    np.testing.assert_allclose(restricted_mean(result, horizon), expected, atol=2e-4)


def test_worked_example():
    # Half the mass in [1, 3], a quarter in [3, 4], a quarter after 4.
    result = histogram([[1, 3, 4]], [[0.5, 0.25]])
    assert quantiles(result, [0.25, 0.5, 0.625]).tolist() == [[2, 3, 3.5]]
    assert survival_at(result, [0.5, 2, 3.5, 6]).tolist() == [[1, 0.75, 0.375, 0.25]]
    # 1 + 2 * 0.75 + 1 * 0.375 + 2 * 0.25
    assert restricted_mean(result, 6).tolist() == [3.375]
    assert np.isnan(quantiles(result, [0.8])).all()


def test_median_is_the_first_time_that_reaches_one_half():
    # The next bin is empty, so survival stays at one half from 1 to 2.
    assert median(histogram([[0, 1, 2, 3]], [[0.5, 0, 0.5]])).tolist() == [1]
    # Reached exactly at the last edge.
    assert median(histogram([[0, 1]], [[0.5]])).tolist() == [1]


def test_a_survival_curve_does_not_rescan_the_edges_for_each_time():
    bins = 1000
    result = histogram([np.arange(bins + 1)], [np.full(bins, 1 / bins)])

    def seconds(count):
        times = np.linspace(0, bins, count).tolist()
        return min(timeit.repeat(lambda: survival_at(result, times), number=1))

    # About 10 when the edges are searched once, about 1,000 when they are rescanned.
    assert seconds(5000) < 100 * seconds(1)


def test_nothing_is_answered_past_the_longest_observed_time():
    result = histogram([[0, 2, 4], [0, 1, 4]], [[0.5, 0.5], [0.9, 0.1]], 2.0)
    assert np.isfinite(median(result)).all()
    np.testing.assert_array_equal(
        np.isnan(quantiles(result, [0.5, 0.75])), [[False, True], [False, False]]
    )
    np.testing.assert_array_equal(
        np.isnan(survival_at(result, [1, 2, 2.01, np.inf, np.nan])),
        [[False, False, True, True, True]] * 2,
    )
    assert np.isfinite(restricted_mean(result, 2)).all()
    assert np.isnan(restricted_mean(result, 2.01)).all()


def test_an_infinite_last_edge_does_not_spoil_earlier_answers():
    result = histogram([[0, 1, np.inf]], [[0.5, 0.5]], 3.0)
    assert survival_at(result, [2]).tolist() == [[0.5]]
    assert restricted_mean(result, 2).tolist() == [1.25]
    np.testing.assert_array_equal(quantiles(result, [0.25, 0.75]), [[0.5, np.nan]])


def test_shapes_put_rows_first():
    result = histogram(np.empty((0, 3)), np.empty((0, 2)))
    assert median(result).shape == restricted_mean(result, 1).shape == (0,)
    assert quantiles(result, LEVELS).shape == (0, 5)
    assert survival_at(result, []).shape == (0, 0)


@pytest.mark.parametrize("level", [0, 1, -0.1, 1.1, np.nan])
def test_levels_outside_the_unit_interval_are_rejected(level):
    with pytest.raises(InvalidRequestError):
        quantiles(histogram([[0, 1]], [[1]]), [0.5, level])


@pytest.mark.parametrize("horizon", [-1, np.nan])
def test_invalid_horizons_are_rejected(horizon):
    with pytest.raises(InvalidRequestError):
        restricted_mean(histogram([[0, 1]], [[1]]), horizon)
