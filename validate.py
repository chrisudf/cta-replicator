#!/usr/bin/env python3
"""Validation for the CTA replication model.

Two checks:
1. Self-behavior: backtest the model on SPY/QQQ since 2000. A real trend model
   shows positive skew, low win rate, and profits in 2008/2020/2022 — if ours
   doesn't, the mechanics are wrong.
2. External: correlate model daily returns with DBMF and KMLM (managed-futures
   ETFs, live proxies for CTA positioning). Ours is equity-only while they are
   multi-asset, so expect moderate correlation (~0.2-0.5) — the point is a
   clearly positive r and directional agreement on big CTA-driven days, not a
   high R^2.

No look-ahead: model return on day t = position[t-1] * asset return[t].
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cta_replicator import build_positions, fetch_closes, force_utf8_io

CRISIS_YEARS = [2008, 2020, 2022]


def model_returns(ticker: str) -> pd.Series:
    close = fetch_closes(ticker)
    pos = build_positions(close)
    rets = close.pct_change()
    strat = pos["position"].shift(1) * rets
    return strat.dropna()


def stats(name: str, r: pd.Series) -> None:
    r = r[r.index >= "2000-01-01"]
    ann_ret = r.mean() * 252
    ann_vol = r.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else float("nan")
    monthly = r.resample("ME").sum()
    print(f"\n{name}  ({r.index[0].date()} → {r.index[-1].date()})")
    print(f"  ann return {ann_ret:+.1%}  ann vol {ann_vol:.1%}  "
          f"Sharpe {sharpe:.2f}")
    print(f"  daily skew {r.skew():+.2f}   monthly win rate "
          f"{(monthly > 0).mean():.0%}")
    for y in CRISIS_YEARS:
        yr = r[r.index.year == y]
        if len(yr):
            print(f"  {y}: {yr.sum():+.1%}")


def etf_check(strat: pd.Series) -> None:
    for etf in ["DBMF", "KMLM"]:
        try:
            etf_ret = fetch_closes(etf).pct_change().dropna()
        except Exception as e:  # ETF data optional; keep validation running
            print(f"  {etf}: fetch failed ({e})")
            continue
        joined = pd.concat([strat.rename("model"), etf_ret.rename("etf")],
                           axis=1).dropna()
        r = joined["model"].corr(joined["etf"])
        big = joined[joined["etf"].abs() > joined["etf"].std() * 1.5]
        agree = (np.sign(big["model"]) == np.sign(big["etf"])).mean()
        print(f"  vs {etf}: n={len(joined)}  daily corr {r:+.2f}  "
              f"sign agreement on big ETF days {agree:.0%}")


def main() -> None:
    force_utf8_io()
    spy = model_returns("SPY")
    qqq = model_returns("QQQ")
    combo = pd.concat([spy.rename("spy"), qqq.rename("qqq")], axis=1)
    combo = combo.dropna().mean(axis=1)

    stats("SPY trend model", spy)
    stats("QQQ trend model", qqq)
    stats("Combined (equal weight)", combo)

    print("\nExternal check vs managed-futures ETFs "
          "(equity-only vs multi-asset — expect moderate positive corr):")
    etf_check(combo)


if __name__ == "__main__":
    main()
