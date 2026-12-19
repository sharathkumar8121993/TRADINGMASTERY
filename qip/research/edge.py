"""Edge Gate: decide whether a strategy's trade returns show a real edge.

Every strategy, model or agent recommendation must produce an EdgeReport
before it can move from research to paper trading. The report answers
three questions:

1. What is the expected value (EV) per trade after costs?
2. How far is that EV from zero, in standard errors (t-stat)?
3. What range of EVs is consistent with the data (bootstrap 95% CI)?

Returns are per-trade *net* returns (costs already subtracted), in any
consistent unit (%, R-multiples, rupees).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_TRADES = 30


@dataclass(frozen=True)
class EdgeReport:
    """Immutable summary of a strategy's trade distribution."""

    n: int
    win_rate: float
    avg_win: float
    avg_loss: float  # reported as a positive number
    expectancy: float  # mean net return per trade
    std: float  # sample standard deviation (ddof=1)
    t_stat: float
    ci_low: float  # bootstrap 95% CI of expectancy
    ci_high: float

    @property
    def ci_excludes_zero(self) -> bool:
        """True when the whole 95% CI sits above zero."""
        return self.ci_low > 0

    def trades_needed(self, target_t: float = 2.0) -> float:
        """Trades needed to reach target_t if mean and std stay as measured.

        From t = mean * sqrt(n) / std  ->  n = (target_t * std / mean)^2.
        Returns inf when expectancy <= 0 (no sample size can prove it).
        """
        if self.expectancy <= 0:
            return float("inf")
        return (target_t * self.std / self.expectancy) ** 2


def expected_value(win_rate: float, avg_win: float, avg_loss: float, cost: float = 0.0) -> float:
    """EV = p*W - (1-p)*L - C, with avg_loss given as a positive number."""
    _check_probability(win_rate)
    return win_rate * avg_win - (1 - win_rate) * avg_loss - cost


def breakeven_win_rate(avg_win: float, avg_loss: float, cost: float = 0.0) -> float:
    """Win rate at which EV is zero: p* = (L + C) / (W + L)."""
    if avg_win + avg_loss <= 0:
        raise ValueError("avg_win + avg_loss must be positive")
    return (avg_loss + cost) / (avg_win + avg_loss)


def edge_report(net_returns, n_boot: int = 10_000, seed: int = 42) -> EdgeReport:
    """Build an EdgeReport from per-trade net returns.

    Fails loudly on inputs that would give a misleading answer: too few
    trades, NaN/inf values, or zero variance.
    """
    r = np.asarray(net_returns, dtype=float)
    if r.ndim != 1 or len(r) < MIN_TRADES:
        raise ValueError(f"need a 1-D array of at least {MIN_TRADES} trades")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns contain NaN/inf")

    # Check identical values, not std == 0: float rounding makes the std of
    # [0.1] * 50 about 1e-17, which would give a huge, meaningless t-stat.
    if np.ptp(r) == 0:
        raise ValueError("returns have zero variance; t-stat is undefined")
    mean = r.mean()
    std = r.std(ddof=1)

    wins, losses = r[r > 0], r[r <= 0]  # zero-return trades count as non-wins
    t_stat = mean / (std / np.sqrt(len(r)))

    rng = np.random.default_rng(seed)
    boot_means = rng.choice(r, size=(n_boot, len(r)), replace=True).mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return EdgeReport(
        n=len(r),
        win_rate=len(wins) / len(r),
        avg_win=float(wins.mean()) if len(wins) else 0.0,
        avg_loss=float(-losses.mean()) if len(losses) else 0.0,
        expectancy=float(mean),
        std=float(std),
        t_stat=float(t_stat),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
    )


def simulate_equity_paths(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    cost: float,
    n_trades: int,
    n_paths: int = 5_000,
    seed: int = 7,
) -> np.ndarray:
    """Monte Carlo of a binary win/loss rule.

    Returns an array of shape (n_paths, n_trades) holding cumulative net
    return per path (additive approximation, fixed position size).
    Use it to see how often a positive-EV rule is still underwater.
    """
    _check_probability(win_rate)
    if n_trades < 1 or n_paths < 1:
        raise ValueError("n_trades and n_paths must be >= 1")
    rng = np.random.default_rng(seed)
    wins = rng.random((n_paths, n_trades)) < win_rate
    outcomes = np.where(wins, avg_win, -avg_loss) - cost
    return outcomes.cumsum(axis=1)


def _check_probability(p: float) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError("win_rate must be between 0 and 1")
