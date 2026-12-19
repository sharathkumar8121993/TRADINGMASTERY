# TRADINGMASTERY

Quant Intelligence Platform (`qip`): a learning-driven build of quantitative
research, risk and execution tooling.

## Modules

| Module | Purpose |
|---|---|
| `qip/research/edge.py` | Edge Gate: net EV, t-stat, bootstrap CI and Monte Carlo equity paths for a strategy's trades |

## Quick start

```bash
pip install -e ".[dev]"
pytest
```

```python
from qip.research.edge import edge_report, simulate_equity_paths

rep = edge_report(net_returns)          # per-trade returns after costs
print(rep.expectancy, rep.t_stat, rep.ci_low, rep.ci_high)
print(rep.trades_needed())              # trades to reach t ~ 2

paths = simulate_equity_paths(0.54, 1.10, 0.95, 0.10, n_trades=500)
print((paths[:, -1] < 0).mean())        # share of paths still underwater
```

Design decisions are recorded in `docs/decisions/`.
