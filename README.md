# Monte Carlo Options Pricer

Black-Scholes analytic pricing, Monte Carlo with antithetic variates, full Greeks,
and an implied-volatility solver — built to interview standard, with tests.

![results](results.png)

## Results (S=K=100, T=1y, r=5%, sigma=20%)

| | Black-Scholes | Monte Carlo (200k paths) | MC std error |
|---|---|---|---|
| Call | 10.4506 | 10.4763 | 0.0331 |
| Put | 5.5735 | 5.5842 | 0.0194 |

- Put-call parity residual: 0.00e+00
- Implied-vol solver round-trip max error across strikes 80-120 (synthetic smile): 0.00e+00
- MC convergence: std error falls 0.4447 (1k paths) -> 0.0209 (500k paths), the expected 1/sqrt(N) rate.
- Call Greeks: delta 0.6368, gamma 0.0188, vega 0.3752 per vol point, theta -0.0176/day, rho 0.5323 per rate point. Greeks are verified against finite differences in tests.

## What's inside
- `options.py` — `bs_price`, `greeks`, `mc_price` (antithetic variates), `implied_vol` (Brent root-find with no-arbitrage bounds check)
- `main.py` — regenerates `results.png` + `metrics.json` from actual runs
- `test_options.py` — 15 tests: known textbook values, parity, expiry payoff, finite-difference Greeks, MC within 4 SE of analytic, antithetic variance reduction, IV round-trip

## Run
```bash
pip install -r requirements.txt
python main.py
pytest -q
```

By Abhinav Gupta. MIT License.
