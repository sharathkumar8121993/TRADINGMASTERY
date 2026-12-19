import numpy as np
import pytest

from qip.research.edge import (
    breakeven_win_rate,
    edge_report,
    expected_value,
    simulate_equity_paths,
)


# --- expected value and breakeven -------------------------------------------

def test_breakeven_symmetric_no_cost():
    assert breakeven_win_rate(1.0, 1.0, 0.0) == 0.5


def test_costs_raise_breakeven():
    assert breakeven_win_rate(1.0, 1.0, 0.1) > 0.5


def test_two_to_one_payoff_breaks_even_at_one_third():
    assert breakeven_win_rate(2.0, 1.0) == pytest.approx(1 / 3)


def test_ev_is_zero_at_breakeven():
    p = breakeven_win_rate(1.1, 0.95, 0.10)
    assert expected_value(p, 1.1, 0.95, 0.10) == pytest.approx(0.0)


def test_high_win_rate_can_lose_money():
    # Wins 80% of trades, still negative EV: small wins, large losses.
    assert expected_value(0.80, 0.5, 3.0) == pytest.approx(-0.2)


def test_rejects_invalid_probability():
    with pytest.raises(ValueError):
        expected_value(1.2, 1.0, 1.0)


# --- edge_report validation --------------------------------------------------

def test_rejects_small_samples():
    with pytest.raises(ValueError):
        edge_report([0.1] * 10)


def test_rejects_nan():
    r = [0.1, -0.1] * 20
    r[3] = float("nan")
    with pytest.raises(ValueError):
        edge_report(r)


def test_rejects_zero_variance():
    with pytest.raises(ValueError):
        edge_report([0.1] * 50)


def test_report_statistics_are_correct():
    r = np.array([1.0, -0.5] * 25)
    rep = edge_report(r)
    assert rep.n == 50
    assert rep.win_rate == 0.5
    assert rep.avg_win == 1.0
    assert rep.avg_loss == 0.5
    assert rep.expectancy == pytest.approx(0.25)
    assert rep.t_stat == pytest.approx(0.25 / (r.std(ddof=1) / np.sqrt(50)))
    assert rep.ci_low < rep.expectancy < rep.ci_high


def test_report_is_reproducible():
    r = np.random.default_rng(3).normal(0.1, 1.0, 200)
    assert edge_report(r) == edge_report(r)


# --- honesty: the gate must not invent edges ---------------------------------

def test_zero_edge_ci_contains_zero():
    r = np.random.default_rng(0).normal(0.0, 1.0, 1_000)  # seeded -> deterministic
    rep = edge_report(r)
    assert rep.ci_low < 0 < rep.ci_high
    assert not rep.ci_excludes_zero


def test_bootstrap_ci_coverage_is_about_95_percent():
    """Across many no-edge samples, the CI should contain zero ~95% of the time.

    A single seeded sample only shows the tool works on one draw. Coverage
    shows it is calibrated. With 200 trials the binomial sd is ~1.5%, so
    [0.90, 0.99] is a wide, deterministic band.
    """
    trials = 200
    hits = 0
    for seed in range(trials):
        r = np.random.default_rng(seed).normal(0.0, 1.0, 200)
        rep = edge_report(r, n_boot=2_000, seed=seed)
        hits += rep.ci_low < 0 < rep.ci_high
    assert 0.90 <= hits / trials <= 0.99


def test_real_edge_is_detected_with_enough_trades():
    r = np.random.default_rng(1).normal(0.2, 1.0, 2_000)  # t ~ 9
    rep = edge_report(r)
    assert rep.ci_excludes_zero
    assert rep.t_stat > 2


def test_trades_needed_matches_formula():
    r = np.array([1.0, -0.5] * 25)
    rep = edge_report(r)
    assert rep.trades_needed(2.0) == pytest.approx((2 * rep.std / rep.expectancy) ** 2)


def test_trades_needed_is_infinite_without_positive_ev():
    rep = edge_report(np.array([0.5, -1.0] * 25))
    assert rep.trades_needed() == float("inf")


# --- Monte Carlo -------------------------------------------------------------

def test_simulation_shape_and_reproducibility():
    a = simulate_equity_paths(0.54, 1.10, 0.95, 0.10, 100, n_paths=50)
    b = simulate_equity_paths(0.54, 1.10, 0.95, 0.10, 100, n_paths=50)
    assert a.shape == (50, 100)
    np.testing.assert_array_equal(a, b)


def test_positive_ev_paths_still_often_underwater_early():
    # Lesson 1 Stock X example: ~35% negative after 50 trades, <1% after 2000.
    paths = simulate_equity_paths(0.54, 1.10, 0.95, 0.10, 2_000)
    assert 0.28 < (paths[:, 49] < 0).mean() < 0.42
    assert (paths[:, 1_999] < 0).mean() < 0.02
