# Quiet Condor

Defined-risk iron condors on liquid index and crypto options for
predicted.gg paper markets. One condor per underlying across SPY, QQQ
and IWM listed options plus BTC and ETH Deribit USDC options: short
legs near |delta| 0.18, long wings near |delta| 0.05, first expiry at
least three days past the run window so nothing settles or is assigned
mid-run. Wings are bought before shorts are sold, so no position is
ever naked and every condor's worst expiry loss is known at entry.

Legs are only traded on tight quoted spreads (Deribit book summary for
crypto legs; the most liquid listed underlyings near the money for the
rest), size scales down when implied volatility is already extreme,
and a condor closes when spot breaches a short strike, when about 65%
of the entry credit has been captured, or when account drawdown from
the peak passes 3% (which closes everything). Partial fills are topped
up on later cycles with pending orders netted out.

## Design check

Monte Carlo over the five-session horizon (4,000 paths, correlated
equity/crypto factors, Black-Scholes marks at constant IV, entry spread
and venue fees charged, weekend vol for crypto), scored with the
manipulation-proof performance measure at gamma=10. "RV" is realised
volatility as a fraction of implied; 0.85 is the usual volatility risk
premium, 1.00 is no premium at all.

| strategy | median MPPM (RV 0.85) | mean MPPM | P(MPPM>0) | median 5d return | p95 drawdown |
|---|---|---|---|---|---|
| cash | 0.000 | 0.000 | — | 0.00% | 0.00% |
| long ATM straddles (SPY+BTC) | −2.530 | −1.864 | 0.177 | −4.47% | 7.49% |
| naked short strangles (SPY+BTC) | +0.806 | +0.416 | 0.803 | +1.72% | 4.07% |
| this condor book | +0.923 | +0.421 | 0.760 | +2.03% | 5.28% |
| this condor book, RV = IV | +0.548 | −0.121 | 0.642 | +1.37% | 7.69% |

The condor book matches the naked strangle's risk-adjusted score with
a bounded worst case (about $5.2k of entry credit against about $21k
of expiry max loss on a $100k account, before the breach and drawdown
exits cut it earlier), and it stays ahead of cash on the median path
even when implied volatility turns out to be exactly right. Buying
volatility outright was the worst of the tested shapes: theta and
spread together overwhelm the gamma over five sessions.

## Run

```sh
python3 bot.py --selftest          # deterministic offline checks
CT_API_KEY=<redacted>
```

Market data comes from Deribit's public book summary and Yahoo Finance
spot/VIX quotes; orders go to the predicted.gg HTTP API as single-leg
market orders (`asset_class: option`, `time_in_force: day`), listed
options only inside regular NYSE hours. The API key is read from the
environment only and is never committed. Python 3 standard library
only.

`main.py` is the sandbox entrypoint: it validates `PREDICTED.json` (the
signed bind receipt for the trading agent) and copies it to the output
directory.
