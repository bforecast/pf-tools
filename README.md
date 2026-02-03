# Portfolio Health Monitor

A Python toolkit for monitoring portfolio structural health using **normalized entropy analysis** based on von Neumann entropy of correlation matrices.

## Overview

This project calculates a **Health Index (0-100%)** that measures the structural diversity and independence of portfolio assets. High entropy indicates healthy diversification; low entropy signals systemic risk concentration.

### Key Concepts

- **Von Neumann Entropy**: Measures information content of the correlation matrix eigenvalue distribution
- **Normalized Health Index**: Entropy divided by theoretical maximum, yielding a 0-1 score independent of portfolio size
- **Effective Dimension (N_eff)**: Accounts for weight concentration via Herfindahl-Hirschman Index

## Features

| Monitor | Description |
|---------|-------------|
| `WeightedPortfolioHealthMonitor` | Custom asset weights, two-layer normalization, weighted correlation matrices |
| `AccuratePortfolioHealthMonitor` | Equal-weight baseline implementation |

### Behavioral Fingerprints (5 Indicators)

Each asset is characterized by 5 technical indicators:
- **RSI** — Momentum
- **BBW** — Volatility (Bollinger Band Width)
- **ATR** — Risk range
- **VolOsc** — Volume activity
- **CMF** — Money flow

## Installation

```bash
pip install numpy pandas yfinance scipy matplotlib
```

## Quick Start

```python
from weighted_portfolio_health_monitor import WeightedPortfolioHealthMonitor

# Define portfolio with custom weights
assets = ['NVDA', 'IAU', 'QQQ']
weights = {'NVDA': 0.6, 'IAU': 0.25, 'QQQ': 0.15}

monitor = WeightedPortfolioHealthMonitor(tickers=assets, weights=weights)
results, prices, feats = monitor.run_analysis()

# Visualize
monitor.visualize(results, prices)
```

## Health Index Interpretation

| Range | Status | Meaning |
|-------|--------|---------|
| **>50%** | 🟢 Healthy | High entropy, good diversification |
| **30-50%** | 🟡 Attention | Correlation increasing, effectiveness weakening |
| **<30%** | 🔴 High Risk | Low entropy collapse, systemic risk |

## Output Files

- `weighted_portfolio_health_results.csv` — Daily health index data
- `weighted_portfolio_health_monitor.png` — Visualization chart

## Testing

```bash
python test_weighted_portfolio.py
```

## License

MIT
