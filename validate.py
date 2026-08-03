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
    print(f"  年化收益 {ann_ret:+.1%}  年化波动 {ann_vol:.1%}  "
          f"Sharpe {sharpe:.2f}")
    print(f"  日收益偏度 {r.skew():+.2f}   月度胜率 "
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
            print(f"  {etf}: 数据获取失败({e})")
            continue
        joined = pd.concat([strat.rename("model"), etf_ret.rename("etf")],
                           axis=1).dropna()
        r = joined["model"].corr(joined["etf"])
        big = joined[joined["etf"].abs() > joined["etf"].std() * 1.5]
        agree = (np.sign(big["model"]) == np.sign(big["etf"])).mean()
        print(f"  vs {etf}: 样本 {len(joined)} 天  日相关 {r:+.2f}  "
              f"ETF大动作日方向一致率 {agree:.0%}")


def main() -> None:
    force_utf8_io()
    spy = model_returns("SPY")
    qqq = model_returns("QQQ")
    combo = pd.concat([spy.rename("spy"), qqq.rename("qqq")], axis=1)
    combo = combo.dropna().mean(axis=1)

    stats("SPY 趋势模型", spy)
    stats("QQQ 趋势模型", qqq)
    stats("组合(等权)", combo)

    print("\n怎么读:月度胜率 50-60%、危机年(2008/2020)为正 = 趋势模型行为正常;"
          "\n2022 为负属预期——该年 CTA 利润在债券/商品空头腿,本模型只复制股指腿。")
    print("\n外部验证 vs 管理期货 ETF(本模型仅股指 vs 它们多资产,预期中等正相关):")
    etf_check(combo)
    print("  参考基准:DBMF 日相关 +0.2~0.4 且方向一致率 >60% 即合格;"
          "\n  KMLM 相关≈0 是阴性对照(其指数不含股指)。")


if __name__ == "__main__":
    main()
