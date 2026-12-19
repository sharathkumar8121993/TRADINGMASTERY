# 0001: Expected value after costs is the core research metric

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

A single trade's outcome is mostly noise: daily moves of 1–2% swamp edges
of a few hundredths of a percent. Judging a strategy by its win rate or its
last few trades leads to rewarding luck and abandoning real edges during
normal losing streaks.

## Decision

Every strategy, model or agent recommendation must pass through
`qip.research.edge.edge_report` before it moves from **research** to
**paper trading**. The gate reports:

- net expectancy per trade (costs already subtracted from returns),
- t-stat of the expectancy,
- bootstrap 95% confidence interval (no normality assumption),
- trades needed to reach t ≈ 2 at the measured mean and spread.

Minimum to pass, for now: the CI lies entirely above zero under
**pessimistic** cost assumptions.

## Consequences

- Win rate is reported but never used as a pass criterion.
- Fewer than 30 trades, NaN values or zero variance are rejected outright.
- Known gaps, to be added in later phases: multiple-testing correction
  (the t-stat is valid only for a pre-registered hypothesis), clustered or
  dependent trades (overstate effective n), out-of-sample and regime splits,
  survivorship bias in the universe.
