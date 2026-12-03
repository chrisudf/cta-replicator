#!/usr/bin/env python3
"""CTA trend-follower replication for US equity indices (SPY/QQQ as ES/NQ proxies).

Model: 4 time-series momentum signals (1/3/6/12 months) -> equal-weight composite
       -> volatility-targeted leverage -> position in [-1, +1] of max notional.

Outputs per ticker:
  - current position and the 10y percentile of its exposure (before the ±1 clip)
  - flip level (price) for each momentum signal, distance from spot
  - composite ladder: what position becomes as each flip level breaks
  - 5-day tape scenarios (flat / +-2.5% / -5% / -7.5%): projected position change
  - CTA state (selling / loaded / exhausted / neutral / unknown) from the above
    plus the VIX/VIX3M term structure — see classify_state
Writes reports/YYYY-MM-DD.md and reports/latest.json. No look-ahead: position on
day t uses only closes up to t; backtest return day t = position[t-1] * ret[t].
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday,
                                    USLaborDay, USMartinLutherKingJr, USMemorialDay,
                                    USPresidentsDay, USThanksgivingDay, nearest_workday)
from pandas.tseries.offsets import CustomBusinessDay

TICKERS = {"SPY": "ES proxy (S&P 500)", "QQQ": "NQ proxy (Nasdaq 100)"}
LOOKBACKS = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}
TARGET_VOL = 0.15          # annualized vol target
MAX_LEV = 2.0              # leverage cap before final position clip
EWMA_LAMBDA = 0.94         # RiskMetrics decay for realized vol
PCTL_WINDOW = 2520         # ~10y rolling window for position percentile
SCENARIOS = {"flat": 0.0, "up_2.5%": 0.025, "down_2.5%": -0.025,
             "down_5%": -0.05, "down_7.5%": -0.075}
SCENARIO_DAYS = 5

TICKERS_ZH = {"SPY": "ES 代理(标普500)", "QQQ": "NQ 代理(纳指100)"}
LOOKBACK_ZH = {"1m": "1个月", "3m": "3个月", "6m": "6个月", "12m": "12个月"}
SCENARIO_ZH = {"flat": "横盘", "up_2.5%": "涨2.5%", "down_2.5%": "跌2.5%",
               "down_5%": "跌5%", "down_7.5%": "跌7.5%"}

HORIZONS = {"3d": 3, "1w": 5}       # trading days for the trigger forecast
HORIZON_ZH = {"3d": "3日", "1w": "1周"}
MC_PATHS = 20000
MC_SEED = 20260803                  # fixed: same input must give the same report
BIG_FLOW = 0.25                     # |Δposition| that counts as a large flow
ALERT_P = 0.20                      # min trigger probability to surface a level
ALERT_IMPACT = 0.10                 # min |position impact| to surface a level

# Three CTA states — same definitions and lines as ibkr-portfolio's
# parser/cta_state.py, so both reports read the market the same way:
#   selling   (red)   VIX/VIX3M >= VIX_INVERTED and >= 1 of the 1/3/6m signals short.
#                     Measures MARKET PANIC, not the model's own flow (QQQ
#                     2026-11-17..27: "selling" while the model went -0.23 -> -0.24).
#   loaded    (note)  percentile >= LOADED_PCTL and the nearest 1/3/6m flip level
#                     below spot is < LOADED_FLIP_PCT away (VIX < CHEAP_HEDGE_VIX:
#                     hedges are cheap). A note, not a warning: over 2016-2026 the
#                     20 sessions after a loaded day fell >= 5% LESS often than
#                     average (QQQ 5% vs 24%, SPY 8% vs 15%).
# The percentile ranks the unclipped EXPOSURE (composite x leverage): the clipped
# position sits at +1 on ~28% (QQQ) / ~50% (SPY) of days, so its mid-rank tops out
# near 86 / 75 and loaded could never fire.
#   exhausted (green) net short (position <= EXHAUSTED_POS), EWMA vol >=
#                     VOL_DECLINE off its VOL_PEAK_SESSIONS peak, and VIX/VIX3M <
#                     VIX_INVERTED. It answers ONLY "will CTA keep selling hard?",
#                     it is NOT an entry signal. 2016-2026: the model sold another
#                     0.5 within 10 sessions after almost none of these days (QQQ
#                     0/209, SPY 1/155), another 0.25 after 21% / 18% (mostly
#                     2022); but price fell >= 5% within 20 sessions after 44% /
#                     31%, more often than average (24% / 15%). 2026-11: QQQ fired
#                     11/4 and fell 6.5% next day, fired 11/12-13 and fell 5.7% on
#                     11/20 with the model at -0.17..-0.24 -- not CTA selling.
#                     -0.5 instead fires ~5 days/yr (0 in 2026) with no better
#                     price record. Was "percentile <= 20" until 2026-12-02: the
#                     model is long ~77% of days, so a FLAT position ranked that
#                     low and 22% of those days turned to selling in 10 sessions.
# anything else is neutral; without VIX the two states that need it are unknown.
VIX, VIX3M = "^VIX", "^VIX3M"
LOADED_PCTL = 90.0                  # rule 1
LOADED_FLIP_PCT = 3.0
EXHAUSTED_POS = -0.2                # position at or below = net short
VOL_PEAK_SESSIONS = 63              # "recent peak" = highest EWMA vol in ~3 months
VOL_DECLINE = 0.05                  # off that peak by >= 5% of it
VIX_INVERTED = 1.0                  # VIX / VIX3M at or above this = inverted
CHEAP_HEDGE_VIX = 15.0              # rule 3
STATE_ZH = {"selling": "🔴 市场恐慌中", "loaded": "ℹ️ 满仓(提示)", "exhausted": "🟢 CTA 短期不会再大卖",
            "neutral": "中性", "unknown": "⚪ 未知"}
STATE_EN = {"selling": "🔴 market panic", "loaded": "ℹ️ loaded (note)",
            "exhausted": "🟢 CTA done selling for now", "neutral": "neutral",
            "unknown": "⚪ unknown"}

MARKET_TZ = "America/New_York"      # data is US close-to-close
MARKET_CLOSE_H = 16
SETTLE_BUFFER_MIN = 15              # let the closing print settle before trusting it


def _sunday_to_monday(d: pd.Timestamp) -> pd.Timestamp:
    # NYSE moves a Sunday New Year to Monday but skips a Saturday one
    return d + pd.Timedelta(days=1) if d.dayofweek == 6 else d


class NYSEHolidays(AbstractHolidayCalendar):
    """Full-day NYSE closures (rules since 2022). Ad-hoc closures are not known."""
    rules = [
        Holiday("New Year", month=1, day=1, observance=_sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01",
                observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


NYSE_DAY = CustomBusinessDay(calendar=NYSEHolidays())

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"


def force_utf8_io() -> None:
    """Make stdout and stderr UTF-8 safe for the ∞ / → / CJK in the reports.

    Windows consoles default to cp1252 and raise UnicodeEncodeError. No-op on
    macOS/Linux, which are already UTF-8. Guarded because these are not always
    real TextIOWrapper objects (pytest capture, some redirect wrappers). stderr
    matters too: the partial-bar warning is written there.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass


def drop_partial_bar(close: pd.Series) -> pd.Series:
    """Drop today's bar if the US session has not settled yet.

    Yahoo's daily endpoint serves an in-progress bar while the market is open,
    so an intraday run would treat a live quote as a close: signals, flip levels
    and the whole forecast would be built on a price that is still moving. The
    model is close-to-close only, so the partial bar is dropped and the report
    is stamped with the last completed session.
    """
    now_et = pd.Timestamp.now(tz=MARKET_TZ)
    if close.index[-1].date() == now_et.date() and not _settled(now_et):
        print(f"[warn] {close.name}: dropping in-progress bar for "
              f"{close.index[-1].date()} — US session still open "
              f"({now_et:%H:%M} ET)", file=sys.stderr)
        return close.iloc[:-1]
    return close


def _settled(now_et: pd.Timestamp) -> bool:
    """Whether today's closing print has settled (16:15 ET or later)."""
    return (now_et.hour > MARKET_CLOSE_H
            or (now_et.hour == MARKET_CLOSE_H
                and now_et.minute >= SETTLE_BUFFER_MIN))


def last_settled_session(now_et: pd.Timestamp) -> pd.Timestamp:
    """The latest NYSE session whose close has settled as of `now_et` (naive date).

    Before 16:15 ET — including pre-market — that is the previous session, not
    today: today has no close yet, so a report on yesterday's close is current.
    Weekends and NYSE holidays roll back to the last session before them.
    """
    today = now_et.tz_localize(None).normalize()
    days = pd.bdate_range(end=today, periods=2, freq=NYSE_DAY)
    session_today = days[-1] == today
    return days[-1] if not session_today or _settled(now_et) else days[-2]


def session_age(close: pd.Series) -> int:
    """Settled US sessions missing after the last bar — 0 on a normal run,
    whether it runs after the close, overnight or pre-market."""
    last = pd.Timestamp(close.index[-1].date())
    expected = last_settled_session(pd.Timestamp.now(tz=MARKET_TZ))
    return max(0, len(pd.bdate_range(last, expected, freq=NYSE_DAY)) - 1)


def fetch_closes(ticker: str, period: str = "max") -> pd.Series:
    df = yf.download(ticker, period=period, interval="1d",
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"no data returned for {ticker}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # yfinance MultiIndex columns
        close = close.iloc[:, 0]
    close = close.dropna()
    if close.empty:
        raise RuntimeError(f"no closes for {ticker}")
    close.name = ticker
    return drop_partial_bar(close)


def vix_snapshot(vix: pd.Series, vix3m: pd.Series) -> dict:
    """VIX and VIX3M on their latest COMMON close, and the ratio.

    The two are read on the same day or not at all: a VIX from today against a
    VIX3M from yesterday is not a term structure. Rounded as ibkr-portfolio's
    cta_state.py rounds them, so a ratio on a boundary lands the same side.
    """
    common = vix.index.intersection(vix3m.index)
    if common.empty:
        raise RuntimeError("VIX and VIX3M have no close on the same day")
    d = common.max()
    v, v3 = float(vix.loc[d]), float(vix3m.loc[d])
    return {"as_of": str(d.date()), "vix": round(v, 2), "vix3m": round(v3, 2),
            "ratio": round(v / v3, 3)}


def fetch_vix() -> dict | None:
    """Latest settled VIX / VIX3M, or None (with a warning) if either is missing.

    None is not "no stress": classify_state then reports the states that need
    VIX as unknown instead of ruling them out.
    """
    try:
        return vix_snapshot(fetch_closes(VIX, "3mo"), fetch_closes(VIX3M, "3mo"))
    except Exception as exc:  # network, empty frame, schema change
        print(f"[warn] VIX term structure unavailable: {exc}", file=sys.stderr)
        return None


def vol_peak(pos: pd.DataFrame) -> dict:
    """Today's EWMA vol against its highest in the last VOL_PEAK_SESSIONS."""
    recent = pos["vol"].iloc[-VOL_PEAK_SESSIONS:]
    peak_at = recent.idxmax()
    peak, vol = float(recent.loc[peak_at]), float(recent.iloc[-1])
    return {"vol_peak_pct": peak * 100, "vol_peak_date": str(peak_at.date()),
            "vol_off_peak": round(1.0 - vol / peak, 4) if peak else 0.0}


def classify_state(r: dict, vix: dict | None) -> dict:
    """{"state", "state_reason", "state_reason_en"} for one analyze() result.

    A port of ibkr-portfolio parser/cta_state.py classify(): same order (selling
    before loaded before exhausted), same lines, same rounding of the inputs
    (percentile to 0.1, flip distance to 0.01%, vol off-peak to 0.01%).
    """
    pct = r["exposure_percentile_10y"]
    pct = None if pct is None or pct != pct else round(pct, 1)
    flips = r["flip_levels"]
    dist = {n: round(fl["distance_pct"], 2) for n, fl in flips.items()}
    shorts = [n for n in ("1m", "3m", "6m") if r["signals"][n] < 0]
    below = [(n, d) for n, d in dist.items() if n != "12m" and d > 0]
    nearest = min(below, key=lambda x: x[1]) if below else None
    ratio = vix["ratio"] if vix else None
    off = r["vol_off_peak"]

    if ratio is not None and ratio >= VIX_INVERTED and shorts:
        return {"state": "selling",
                "state_reason": f"VIX/VIX3M {ratio:.2f} 倒挂且"
                                f"{'、'.join(LOOKBACK_ZH[n] for n in shorts)}信号已翻空",
                "state_reason_en": f"VIX/VIX3M {ratio:.2f} inverted; "
                                   f"{'/'.join(shorts)} signal(s) already short"}
    if pct is not None and pct >= LOADED_PCTL and nearest and nearest[1] < LOADED_FLIP_PCT:
        n, d = nearest
        cheap = vix is not None and vix["vix"] < CHEAP_HEDGE_VIX
        return {"state": "loaded",
                "state_reason": f"敞口第 {pct:.0f} 分位,离{LOOKBACK_ZH[n]}翻转位 "
                                f"{flips[n]['level']:.2f} 只有 {d:.1f}%"
                                + (f";VIX {vix['vix']:.1f},对冲便宜" if cheap else "")
                                + ";历史上之后 20 天跌 ≥5% 的概率低于平时,只作提示",
                "state_reason_en": f"exposure at percentile {pct:.0f}, {d:.1f}% above "
                                   f"the {n} flip level {flips[n]['level']:.2f}"
                                   + (f"; VIX {vix['vix']:.1f}, hedges are cheap"
                                      if cheap else "")
                                   + "; historically a calmer-than-average stretch, a note only"}
    pos = round(r["position"], 4)          # same rounding as cta_state.py
    low = pos <= EXHAUSTED_POS
    if (low and off >= VOL_DECLINE
            and ratio is not None and ratio < VIX_INVERTED):
        md = r["vol_peak_date"][5:].replace("-", "/")
        vol, peak = r["vol_annualized_pct"], r["vol_peak_pct"]
        return {"state": "exhausted",
                "state_reason": f"仓位 {pos:+.2f}(已转空),"
                                f"波动率 {vol:.0f}% 比 {md} 的峰值 "
                                f"{peak:.0f}% 回落 {off:.0%},VIX/VIX3M {ratio:.2f} 未倒挂",
                "state_reason_en": f"position {pos:+.2f} (net short), "
                                   f"vol {vol:.0f}% is "
                                   f"{off:.0%} off the {md} peak of {peak:.0f}%, "
                                   f"VIX/VIX3M {ratio:.2f} not inverted"}
    undecided = ratio is None and (shorts or low)
    if undecided:
        return {"state": "unknown",
                "state_reason": "VIX 没取到,倒挂和回落判断不了",
                "state_reason_en": "no VIX read: inversion and exhaustion undecided"}
    return {"state": "neutral", "state_reason": "", "state_reason_en": ""}


def ewma_vol(returns: pd.Series, lam: float = EWMA_LAMBDA) -> pd.Series:
    """Annualized EWMA volatility (RiskMetrics)."""
    var = returns.pow(2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var * 252)


def build_positions(close: pd.Series) -> pd.DataFrame:
    """Daily composite signal, leverage and clipped position for full history."""
    out = pd.DataFrame(index=close.index)
    sigs = []
    for name, lb in LOOKBACKS.items():
        sig = np.sign(close / close.shift(lb) - 1.0)
        out[f"sig_{name}"] = sig
        sigs.append(sig)
    out["composite"] = pd.concat(sigs, axis=1).mean(axis=1)
    rets = close.pct_change()
    out["vol"] = ewma_vol(rets)
    out["leverage"] = (TARGET_VOL / out["vol"]).clip(upper=MAX_LEV)
    out["exposure"] = out["composite"] * out["leverage"]      # unclipped, up to ±MAX_LEV
    out["position"] = out["exposure"].clip(-1.0, 1.0)
    out["close"] = close
    return out


def position_percentile(positions: pd.Series) -> float:
    window = positions.dropna().iloc[-PCTL_WINDOW:]
    if len(window) < 252:
        return float("nan")
    x = window.iloc[-1]
    # mid-rank percentile: ties count half. Pass the unclipped exposure: on the
    # clipped position, +1 ties cover 28-50% of the window and cap the rank ~75-86.
    return float(((window < x).mean() + 0.5 * (window == x).mean()) * 100)


def flip_levels(close: pd.Series) -> dict:
    """Price at which each momentum signal flips sign, as of the latest bar.

    Signal L compares today's close with the close L bars ago, so today's flip
    threshold is close[-1-L] (indexing from the end, latest bar = -1). Over the
    next few sessions the threshold rolls forward one bar per day; we report
    that drift range so the level can be treated as a zone.
    """
    spot = float(close.iloc[-1])
    levels = {}
    for name, lb in LOOKBACKS.items():
        threshold = float(close.iloc[-1 - lb])
        # day d ahead compares against close[-1-lb+d], so the next 5 sessions
        # are d = 1..SCENARIO_DAYS — today's own threshold is not part of it
        drift = close.iloc[-lb: -lb + SCENARIO_DAYS]
        levels[name] = {
            "level": threshold,
            "distance_pct": (spot / threshold - 1.0) * 100,
            "drift_next5d_min": float(drift.min()),
            "drift_next5d_max": float(drift.max()),
            "side": "long" if spot > threshold else "short",
        }
    return levels


def composite_ladder(close: pd.Series, pos: pd.DataFrame) -> list[dict]:
    """Position at each rung as flip levels break, holding vol at today's value.

    Thresholds sorted descending; in the zone below exactly i of them, i signals
    are short, so composite = (4 - 2i) / 4 regardless of where spot sits.
    """
    spot = float(close.iloc[-1])
    lev = float(pos["leverage"].iloc[-1])
    n = len(LOOKBACKS)
    thresholds = sorted(
        (float(close.iloc[-1 - lb]) for lb in LOOKBACKS.values()), reverse=True)
    ladder = []
    for i in range(n + 1):
        hi = thresholds[i - 1] if i > 0 else None
        lo = thresholds[i] if i < n else None
        comp = (n - 2 * i) / n
        in_zone = (hi is None or spot <= hi) and (lo is None or spot > lo)
        ladder.append({
            "zone_top": hi, "zone_bottom": lo,
            "signals_short": i, "composite": comp,
            "position": float(np.clip(comp * lev, -1.0, 1.0)),
            "spot_here": in_zone,
        })
    return ladder


def tape_scenarios(close: pd.Series) -> dict:
    """Recompute position after a synthetic 5-day linear price path."""
    base = build_positions(close)
    p0 = float(base["position"].iloc[-1])
    spot = float(close.iloc[-1])
    last_date = close.index[-1]
    future_idx = pd.bdate_range(last_date, periods=SCENARIO_DAYS + 1)[1:]
    out = {}
    for name, total_move in SCENARIOS.items():
        steps = spot * (1 + total_move * np.arange(1, SCENARIO_DAYS + 1)
                        / SCENARIO_DAYS)
        synth = pd.concat([close, pd.Series(steps, index=future_idx)])
        pos = build_positions(synth)
        p1 = float(pos["position"].iloc[-1])
        out[name] = {"position_after": p1, "delta": p1 - p0,
                     "end_price": float(steps[-1])}
    return out


def _simulate_closes(spot: float, vol_ann: float, days: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Driftless GBM daily closes, shape (MC_PATHS, days).

    Driftless on purpose: this forecasts mechanical trigger risk, not a view.
    Vol is today's EWMA held flat for the horizon; realized vol clustering makes
    that conservative on the downside, which is the side we are warning about.
    """
    sig_d = vol_ann / np.sqrt(252)
    shocks = rng.normal(-0.5 * sig_d ** 2, sig_d, size=(MC_PATHS, days))
    return spot * np.exp(np.cumsum(shocks, axis=1))


def flow_forecast(close: pd.Series, pos: pd.DataFrame) -> dict:
    """Probability each flip level triggers within 3d/1w, and the flow it fires.

    The threshold path is deterministic — signal L on day d ahead compares the
    (unknown) close with the (known) close[-1-L+d] — so we only simulate price
    and read the crossings off exactly, moving barrier and all. Position is
    rebuilt along each path including the EWMA vol update, so the vol-target
    feedback (selloff -> vol up -> leverage down -> more selling) is captured.
    """
    spot = float(close.iloc[-1])
    vol_ann = float(pos["vol"].iloc[-1])
    p0 = float(pos["position"].iloc[-1])
    max_h = max(HORIZONS.values())
    paths = _simulate_closes(spot, vol_ann, max_h,
                             np.random.default_rng(MC_SEED))

    thresh = {n: np.array([float(close.iloc[-1 - lb + d])
                           for d in range(1, max_h + 1)])
              for n, lb in LOOKBACKS.items()}
    today_sign = {n: float(pos[f"sig_{n}"].iloc[-1]) for n in LOOKBACKS}

    # EWMA variance forward along each path (matches ewm(alpha=1-lam))
    var = np.full(MC_PATHS, vol_ann ** 2 / 252)
    prev = np.full(MC_PATHS, spot)
    vol_path = np.empty((MC_PATHS, max_h))
    for d in range(max_h):
        r = paths[:, d] / prev - 1.0
        var = EWMA_LAMBDA * var + (1 - EWMA_LAMBDA) * r ** 2
        vol_path[:, d] = np.sqrt(var * 252)
        prev = paths[:, d]
    lev = np.clip(TARGET_VOL / vol_path, None, MAX_LEV)

    sig = {n: np.sign(paths / thresh[n] - 1.0) for n in LOOKBACKS}
    comp = np.mean([sig[n] for n in LOOKBACKS], axis=0)
    position = np.clip(comp * lev, -1.0, 1.0)

    out = {}
    for hname, h in HORIZONS.items():
        delta = position[:, h - 1] - p0
        levels = {}
        for n in LOOKBACKS:
            fired = (sig[n][:, :h] != today_sign[n]).any(axis=1)
            p_trig = float(fired.mean())
            levels[n] = {
                "direction": "break_down" if today_sign[n] > 0 else "break_up",
                "level_now": float(close.iloc[-1 - LOOKBACKS[n]]),
                "level_at_horizon": float(thresh[n][h - 1]),
                "distance_pct": (spot / float(close.iloc[-1 - LOOKBACKS[n]])
                                 - 1.0) * 100,
                "p_trigger": p_trig,
                # mean position change conditional on this level actually firing
                "impact_if_triggered": (float(delta[fired].mean())
                                        if fired.any() else 0.0),
            }
        out[hname] = {
            "days": h,
            "levels": levels,
            "expected_delta": float(delta.mean()),
            "p_big_sell": float((delta <= -BIG_FLOW).mean()),
            "p_big_buy": float((delta >= BIG_FLOW).mean()),
            "delta_q05": float(np.percentile(delta, 5)),
            "delta_q95": float(np.percentile(delta, 95)),
        }
    return out


def analyze(ticker: str, vix: dict | None = None) -> dict:
    """Everything the report prints for one ticker. `vix` is fetch_vix()'s
    result, fetched once per run; None classifies the VIX states as unknown."""
    close = fetch_closes(ticker)
    pos = build_positions(close)
    last = pos.iloc[-1]
    r = {
        "ticker": ticker,
        "label": TICKERS[ticker],
        "as_of": str(close.index[-1].date()),
        "spot": float(last["close"]),
        "signals": {n: float(last[f"sig_{n}"]) for n in LOOKBACKS},
        "composite": float(last["composite"]),
        "vol_annualized_pct": float(last["vol"] * 100),
        "leverage": float(last["leverage"]),
        "position": float(last["position"]),
        "exposure": float(last["exposure"]),
        "exposure_percentile_10y": position_percentile(pos["exposure"]),
        # old key, old meaning (clipped position) — kept for latest.json readers
        "position_percentile_10y": position_percentile(pos["position"]),
        "flip_levels": flip_levels(close),
        "ladder": composite_ladder(close, pos),
        "scenarios": tape_scenarios(close),
        "forecast": flow_forecast(close, pos),
        "sessions_stale": session_age(close),
        **vol_peak(pos),
        "vix": vix,
    }
    r.update(classify_state(r, vix))
    return r


def vix_line_en(vix: dict | None) -> str:
    if not vix:
        return ("VIX term structure: **not available** — selling / exhausted "
                "cannot be decided (shown as unknown).")
    side = "**inverted**" if vix["ratio"] >= VIX_INVERTED else "not inverted"
    return (f"VIX term structure ({vix['as_of']}): VIX {vix['vix']:.2f} / "
            f"VIX3M {vix['vix3m']:.2f} = **{vix['ratio']:.2f}**, {side}.")


def vix_line_zh(vix: dict | None) -> str:
    if not vix:
        return "VIX 期限结构:**没取到**——「市场恐慌中」「CTA 短期不会再大卖」两种状态判断不了(记为未知)。"
    side = "**倒挂**" if vix["ratio"] >= VIX_INVERTED else "未倒挂"
    return (f"VIX 期限结构({vix['as_of']}):VIX {vix['vix']:.2f} / "
            f"VIX3M {vix['vix3m']:.2f} = **{vix['ratio']:.2f}**,{side}。")


def render_summary_en(results: list[dict]) -> list[str]:
    lines = ["## Trigger watch — next 3d / 1w", "",
             vix_line_en(results[0]["vix"]), "",
             "| ticker | CTA state | 3d E[Δpos] | 1w E[Δpos] | P(big sell, 1w) | "
             "P(big buy, 1w) | 1w Δpos 5–95% |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        f3, f5 = r["forecast"]["3d"], r["forecast"]["1w"]
        lines.append(
            f"| {r['ticker']} | {STATE_EN[r['state']]} | {f3['expected_delta']:+.2f} | "
            f"{f5['expected_delta']:+.2f} | {f5['p_big_sell']:.0%} | "
            f"{f5['p_big_buy']:.0%} | {f5['delta_q05']:+.2f} ~ "
            f"{f5['delta_q95']:+.2f} |")
    rows = alert_rows(results, "1w")
    lines += ["", "**Levels to watch** (ranked by P(trigger) × |impact|):", ""]
    if not rows:
        lines.append(f"- None: every flip level is either <{ALERT_P:.0%} likely "
                     f"to trigger this week or moves position by "
                     f"<{ALERT_IMPACT:.2f}.")
    for row in rows:
        r = next(x for x in results if x["ticker"] == row["ticker"])
        p3 = r["forecast"]["3d"]["levels"][row["lookback"]]["p_trigger"]
        verb = "break down" if row["direction"] == "break_down" else "break up"
        flow = "selling" if row["impact_if_triggered"] < 0 else "buying"
        lines.append(
            f"- **{row['ticker']} {row['level_now']:.2f} ({row['lookback']} "
            f"momentum, {verb})** — {row['distance_pct']:+.1f}% from spot; "
            f"P(trigger) **{p3:.0%}** in 3d, **{row['p_trigger']:.0%}** in 1w. "
            f"Mean position impact **{row['impact_if_triggered']:+.2f}** "
            f"({flow}). Threshold rolls to {row['level_at_horizon']:.2f} "
            "in a week.")
    lines += [
        "",
        f"Method: {MC_PATHS:,} driftless GBM paths at today's EWMA vol; the "
        "threshold path is known history, so crossings are read off exactly. "
        f"\"Big\" = |Δposition| ≥ {BIG_FLOW}. Δposition is a **model position "
        "change (±1 = max), NOT a dollar amount** — flow magnitudes are not "
        "modeled.",
        "",
        f"CTA state: **market panic** (`selling`) = VIX/VIX3M ≥ {VIX_INVERTED:g} and a 1/3/6m "
        f"signal already short — panic, not necessarily CTA selling; **loaded** (a note, not a warning) = exposure "
        f"percentile ≥ {LOADED_PCTL:g} and "
        f"the nearest 1/3/6m flip level below spot < {LOADED_FLIP_PCT:g}% away; "
        f"**CTA done selling for now** (`exhausted`) = position ≤ {EXHAUSTED_POS:g}, EWMA vol ≥ "
        f"{VOL_DECLINE:.0%} off its {VOL_PEAK_SESSIONS}-session peak, VIX/VIX3M "
        f"< {VIX_INVERTED:g} — CTA is unlikely to sell much more soon; NOT an entry signal, "
        f"price often keeps falling on other selling; "
        f"otherwise neutral.",
        "",
    ]
    return lines


def render_forecast_en(r: dict) -> list[str]:
    lines = ["", "Trigger probabilities:", "",
             "| level | direction | dist | P(3d) | P(1w) | impact if hit |",
             "|---|---|---|---|---|---|"]
    for n in LOOKBACKS:
        l3 = r["forecast"]["3d"]["levels"][n]
        l5 = r["forecast"]["1w"]["levels"][n]
        verb = "break down" if l5["direction"] == "break_down" else "break up"
        lines.append(
            f"| {n} momentum {l5['level_now']:.2f} | {verb} | "
            f"{l5['distance_pct']:+.1f}% | {l3['p_trigger']:.0%} | "
            f"{l5['p_trigger']:.0%} | {l5['impact_if_triggered']:+.2f} |")
    return lines


LEGEND_EN = [
    "> **Units** — three different scales in this report, do not mix them up:",
    "> - **position / Δposition**: model scale, `±1` = max. `+0.63` is 63% of a "
    "max long — **not 0.63%, not a dollar amount**.",
    "> - **dist / drift %**: percent of the current price. `0.2%` is ~1.5 points "
    "on 747. Flip levels are ±1.5% **zones** (rule of thumb, not computed).",
    "> - **percentile**: rank of today's exposure (signal × leverage, before the "
    "±1 clip) within the last 2520 sessions "
    "— how much room is left to add or cut. The model is structurally long "
    "(~77% of days positive), so **a positive position at a low percentile is "
    "normal**.",
    "",
]


def render_md(results: list[dict]) -> str:
    lines = [f"# CTA replication report — {results[0]['as_of']} "
             "(US close, source: Yahoo Finance)", ""]
    stale = max(r["sessions_stale"] for r in results)
    if stale > 0:
        lines += [f"> ⚠️ **Data is {stale} US session(s) stale** — last close "
                  f"{results[0]['as_of']}. The feed is behind, or an unscheduled closure.",
                  ""]
    lines += LEGEND_EN
    lines += render_summary_en(results)
    for r in results:
        pct = r["exposure_percentile_10y"]
        lines += [
            f"## {r['ticker']} — {r['label']}",
            "",
            f"- Spot: **{r['spot']:.2f}**  |  20d EWMA vol: "
            f"**{r['vol_annualized_pct']:.1f}%**  |  leverage: "
            f"{r['leverage']:.2f}x (cap {MAX_LEV}x)",
            f"- Signals (1m/3m/6m/12m): "
            + " / ".join("+" if r["signals"][n] > 0 else "−" for n in LOOKBACKS),
            f"- **Position: {r['position']:+.2f}** of max  |  exposure {r['exposure']:+.2f}, 10y percentile: "
            f"**{pct:.0f}**",
            f"- **CTA state: {STATE_EN[r['state']]}**"
            + (f" — {r['state_reason_en']}" if r["state_reason_en"] else ""),
            "",
            "| flip level | price | dist from spot | 5d drift range |",
            "|---|---|---|---|",
        ]
        for name, fl in r["flip_levels"].items():
            lines.append(
                f"| {name} momentum | {fl['level']:.2f} | "
                f"{fl['distance_pct']:+.1f}% | "
                f"{fl['drift_next5d_min']:.2f}–{fl['drift_next5d_max']:.2f} |")
        lines += ["", "Ladder (position as levels break, vol held constant):", ""]
        for rung in r["ladder"]:
            top = f"{rung['zone_top']:.2f}" if rung["zone_top"] else "∞"
            bottom = f"{rung['zone_bottom']:.2f}" if rung["zone_bottom"] else "…"
            marker = "  ← spot" if rung["spot_here"] else ""
            lines.append(
                f"- {top} → {bottom}: position {rung['position']:+.2f} "
                f"({rung['signals_short']}/4 signals short){marker}")
        lines += ["", "5-day tape scenarios:", ""]
        for name, sc in r["scenarios"].items():
            lines.append(
                f"- {name}: end {sc['end_price']:.2f} → position "
                f"{sc['position_after']:+.2f} (Δ {sc['delta']:+.2f})")
        lines += render_forecast_en(r)
        lines.append("")
    lines += [
        "---",
        "Model: sign momentum 21/63/126/252d, equal weight; EWMA(0.94) vol; "
        f"{TARGET_VOL:.0%} vol target, {MAX_LEV}x leverage cap, position "
        "clipped to ±1. Flip levels are zones (±1–2%), not exact lines; "
        "dollar-flow magnitudes are NOT modeled.",
    ]
    return "\n".join(lines)


def position_desc_zh(p: float) -> str:
    if p >= 0.99:
        return "满仓多(顶格)"
    if p >= 0.6:
        return "重仓多"
    if p >= 0.2:
        return "中等偏多"
    if p > -0.2:
        return "接近中性"
    if p > -0.6:
        return "中等偏空"
    if p > -0.99:
        return "重仓空"
    return "满仓空(顶格)"


def percentile_desc_zh(pct: float) -> str:
    """敞口分位的定性描述。

    和 position_desc_zh 是两个维度:后者说仓位的绝对方向和大小,这里说敞口
    (截断前)相对自己的历史算高算低。模型长期偏多(近十年约 77% 的交易日仓位为正,中位数 +0.7~1.0),
    所以「仓位为正」和「分位高」完全不是一回事——+0.29 是净多头,却只排 28 分位。
    """
    if pct != pct:  # NaN: 历史不足一年
        return "历史样本不足"
    if pct >= 90:
        return "相对历史极高"
    if pct >= 70:
        return "相对历史偏高"
    if pct > 30:
        return "相对历史居中"
    if pct > 10:
        return "相对历史偏低"
    return "相对历史极低"


def interpret_zh(r: dict) -> list[str]:
    """把当天数字翻译成人话 + 自动核对 README 里的交易规则。"""
    out = []
    p, pct = r["position"], r["exposure_percentile_10y"]
    out.append(f"**CTA 状态:{STATE_ZH[r['state']]}**"
               + (f"——{r['state_reason']}。" if r["state_reason"] else "。"))
    out.append(f"当前仓位 {p:+.2f}({position_desc_zh(p)},{percentile_desc_zh(pct)}),"
               f"敞口 {r['exposure']:+.2f} 处于 10 年第 {pct:.0f} 分位。")
    shorts = [n for n in LOOKBACKS if r["signals"][n] < 0]
    if shorts:
        names = "、".join(LOOKBACK_ZH[n] for n in shorts)
        levels = "、".join(f"{r['flip_levels'][n]['level']:.2f}" for n in shorts)
        out.append(f"已翻空的信号:{names}(翻转位 {levels},在现价上方,收复才转多)。")
    below = {n: fl for n, fl in r["flip_levels"].items() if fl["distance_pct"] > 0}
    if below:
        n, fl = min(below.items(), key=lambda kv: kv[1]["distance_pct"])
        out.append(
            f"下一道减仓触发位:{LOOKBACK_ZH[n]}动量 {fl['level']:.2f}"
            f"(现价下方 {fl['distance_pct']:.1f}%;按 ±1.5% 区域理解,"
            f"未来一周该阈值漂移到 {fl['drift_next5d_min']:.2f}–{fl['drift_next5d_max']:.2f})。")
    flat = r["scenarios"]["flat"]
    if flat["delta"] <= -0.10:
        out.append(
            f"注意:即使未来一周横盘,阈值向前滚动也会让仓位降到 "
            f"{flat['position_after']:+.2f}(Δ{flat['delta']:+.2f})——基期价格正在快速抬高。")
    f5 = r["forecast"]["1w"]
    if f5["p_big_sell"] >= 0.33:
        out.append(
            f"⚠️ 一周内出现大幅减仓(Δ ≤ -{BIG_FLOW})的概率 {f5['p_big_sell']:.0%},"
            f"期望 Δ {f5['expected_delta']:+.2f},5% 尾部到 {f5['delta_q05']:+.2f}"
            "——机械卖压是本周主要风险。")
    elif f5["p_big_buy"] >= 0.33:
        out.append(
            f"一周内出现大幅加仓(Δ ≥ +{BIG_FLOW})的概率 {f5['p_big_buy']:.0%},"
            f"期望 Δ {f5['expected_delta']:+.2f},95% 尾部到 {f5['delta_q95']:+.2f}"
            "——追多买盘是本周主要方向。")
    d3 = r["flip_levels"]["3m"]["distance_pct"]
    if pct > 90 and 0 <= d3 < 3:
        out.append("ℹ️ 规则1条件成立:敞口>90分位且距3个月翻转位<3%——"
                   "按规则不开新裸卖put,只做spread或减半;但回测里同类的满仓日"
                   "之后20天跌≥5%的概率低于平时,只作提示。")
    if pct < 20:
        off = r["vol_off_peak"]
        md = r["vol_peak_date"][5:].replace("-", "/")
        status = (f"已从 {md} 的峰值 {r['vol_peak_pct']:.0f}% 回落 {off:.0%}"
                  if off >= VOL_DECLINE else
                  f"离 {md} 的峰值 {r['vol_peak_pct']:.0f}% 只回落 {off:.0%},还不算回落")
        out.append("规则2观察:敞口已在低分位——规则写的是EWMA波动率从峰值回落后"
                   f"进入4–8周卖put/买LEAP窗口(当前波动率{status});"
                   "但回测不支持当买点:之后20天跌≥5%的概率比平时高。")
    if pct > 95:
        vix = r["vix"]
        if vix is None:
            out.append("规则3检查:敞口>95分位——若VIX<15,"
                       "买60–90天指数put spread(VIX没取到,需人工确认)。")
        elif vix["vix"] < CHEAP_HEDGE_VIX:
            out.append(f"⚠️ 规则3触发:敞口>95分位且VIX {vix['vix']:.2f}<15——"
                       "买60–90天指数put spread。")
        else:
            out.append(f"规则3未触发:敞口>95分位,但VIX {vix['vix']:.2f}≥15,"
                       "对冲不便宜。")
    return out


def alert_rows(results: list[dict], horizon: str) -> list[dict]:
    """Levels worth watching, ranked by expected flow = P(trigger) × |impact|."""
    rows = []
    for r in results:
        for n, lv in r["forecast"][horizon]["levels"].items():
            if lv["p_trigger"] < ALERT_P:
                continue
            if abs(lv["impact_if_triggered"]) < ALERT_IMPACT:
                continue
            rows.append({"ticker": r["ticker"], "lookback": n, **lv,
                         "urgency": lv["p_trigger"]
                         * abs(lv["impact_if_triggered"])})
    return sorted(rows, key=lambda x: -x["urgency"])


def render_summary_zh(results: list[dict]) -> list[str]:
    lines = ["## 本周关注 — 触发预警", "", vix_line_zh(results[0]["vix"]), ""]
    lines += [
        "| 标的 | CTA 状态 | 3日 E[Δ仓位] | 1周 E[Δ仓位] | 1周大幅减仓概率 | 1周大幅加仓概率 |"
        " 1周仓位区间(5–95%) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        f3, f5 = r["forecast"]["3d"], r["forecast"]["1w"]
        lines.append(
            f"| {r['ticker']} | {STATE_ZH[r['state']]} | {f3['expected_delta']:+.2f} | "
            f"{f5['expected_delta']:+.2f} | {f5['p_big_sell']:.0%} | "
            f"{f5['p_big_buy']:.0%} | {f5['delta_q05']:+.2f} ~ "
            f"{f5['delta_q95']:+.2f} |")
    rows = alert_rows(results, "1w")
    lines += ["", "**优先盯的价位**(按 触发概率 × 冲击 排序):", ""]
    if not rows:
        lines.append(f"- 无。所有翻转位在一周内触发概率均 <{ALERT_P:.0%},"
                     f"或触发后仓位冲击 <{ALERT_IMPACT:.2f}——本周无迫近的机械流量。")
    for row in rows:
        r = next(x for x in results if x["ticker"] == row["ticker"])
        p3 = r["forecast"]["3d"]["levels"][row["lookback"]]["p_trigger"]
        verb = "跌破" if row["direction"] == "break_down" else "突破"
        flow = "卖出" if row["impact_if_triggered"] < 0 else "买入"
        lines.append(
            f"- **{row['ticker']} {row['level_now']:.2f}"
            f"({LOOKBACK_ZH[row['lookback']]}动量,{verb})** — "
            f"距现价 {row['distance_pct']:+.1f}%;"
            f"3日触发概率 **{p3:.0%}**,1周 **{row['p_trigger']:.0%}**。"
            f"触发后平均仓位冲击 **{row['impact_if_triggered']:+.2f}**"
            f"({flow})。一周后该阈值滚动到 {row['level_at_horizon']:.2f}。")
    lines += [
        "",
        f"口径:2 万条无漂移 GBM 路径,波动率取当前 EWMA 值;阈值路径是已知的历史"
        f"收盘价,逐日精确判定穿越。「大幅」= |Δ仓位| ≥ {BIG_FLOW}。"
        "Δ仓位是**模型仓位变化(满格 ±1),不是美元规模**——"
        "本模型不估算流量金额。",
        "",
        f"CTA 状态:**市场恐慌中** = VIX/VIX3M ≥ {VIX_INVERTED:g} 且 1/3/6 个月信号至少一个已翻空"
        f"(测的是恐慌,不一定是 CTA 在卖);"
        f"**满仓(提示,不是报警)** = 敞口分位 ≥ {LOADED_PCTL:g} 且离现价下方最近的 1/3/6 个月翻转位 "
        f"< {LOADED_FLIP_PCT:g}%;**CTA 短期不会再大卖** = 仓位 ≤ {EXHAUSTED_POS:g}、EWMA 波动率比近 "
        f"{VOL_PEAK_SESSIONS} 个交易日峰值回落 ≥ {VOL_DECLINE:.0%}、VIX/VIX3M < "
        f"{VIX_INVERTED:g}(只说明 CTA 短期不会再大量卖,不是买点:价格可能被别的卖盘继续打低,见 README);其余为中性。",
        "",
    ]
    return lines


def render_forecast_zh(r: dict) -> list[str]:
    lines = ["", "触发概率明细:", "",
             "| 翻转位 | 方向 | 距现价 | 3日概率 | 1周概率 | 触发后仓位冲击 |",
             "|---|---|---|---|---|---|"]
    for n in LOOKBACKS:
        l3 = r["forecast"]["3d"]["levels"][n]
        l5 = r["forecast"]["1w"]["levels"][n]
        verb = "跌破" if l5["direction"] == "break_down" else "突破"
        lines.append(
            f"| {LOOKBACK_ZH[n]}动量 {l5['level_now']:.2f} | {verb} | "
            f"{l5['distance_pct']:+.1f}% | {l3['p_trigger']:.0%} | "
            f"{l5['p_trigger']:.0%} | {l5['impact_if_triggered']:+.2f} |")
    return lines


LEGEND_ZH = [
    "> **口径速查**——报告里混着三种量纲,别读串:",
    "> - **仓位 / Δ仓位**:模型刻度,`±1` = 满仓。`+0.63` 是六成三个满仓,"
    "**不是 0.63%,也不是美元金额**。",
    f"> - **距现价 / 漂移 %**:相对当前价格的涨跌幅。`0.2%` 在 747 上约 1.5 点。"
    f"翻转位按 ±1.5% 的**区域**用(经验值,非计算所得)。",
    "> - **分位**:敞口(信号 × 杠杆,截到 ±1 之前)在近 10 年 2520 个交易日中的排名,衡量"
    "「还剩多少加减仓空间」。模型长期偏多(约 77% 的日子仓位为正),"
    "所以**正仓位配低分位很正常**。",
    "",
]


def staleness_zh(results: list[dict]) -> list[str]:
    stale = max(r["sessions_stale"] for r in results)
    if stale <= 0:
        return []
    return [f"> ⚠️ **数据滞后 {stale} 个美股交易日**——最后收盘 "
            f"{results[0]['as_of']},可能是数据源未更新,或日历外的临时休市。", ""]


def render_md_zh(results: list[dict]) -> str:
    lines = [f"# CTA 复制报告 — {results[0]['as_of']}"
             f"(美股收盘,数据源 Yahoo Finance)", ""]
    lines += staleness_zh(results)
    lines += LEGEND_ZH
    lines += render_summary_zh(results)
    for r in results:
        lines += [
            f"## {r['ticker']} — {TICKERS_ZH[r['ticker']]}",
            "",
            f"- 现价:**{r['spot']:.2f}**  |  年化波动率(EWMA):"
            f"**{r['vol_annualized_pct']:.1f}%**  |  杠杆:"
            f"{r['leverage']:.2f}x(上限 {MAX_LEV}x)",
            f"- 信号(1/3/6/12月):"
            + " / ".join("+" if r["signals"][n] > 0 else "−" for n in LOOKBACKS),
            f"- **仓位:{r['position']:+.2f}**(满格=±1)  |  敞口 {r['exposure']:+.2f},10年分位:"
            f"**{r['exposure_percentile_10y']:.0f}**",
            "",
            "| 翻转位 | 价格 | 距现价 | 未来5日漂移区间 |",
            "|---|---|---|---|",
        ]
        for name, fl in r["flip_levels"].items():
            lines.append(
                f"| {LOOKBACK_ZH[name]}动量 | {fl['level']:.2f} | "
                f"{fl['distance_pct']:+.1f}% | "
                f"{fl['drift_next5d_min']:.2f}–{fl['drift_next5d_max']:.2f} |")
        lines += ["", "仓位阶梯(每破一档的目标仓位,波动率按当前值固定):", ""]
        for rung in r["ladder"]:
            top = f"{rung['zone_top']:.2f}" if rung["zone_top"] else "∞"
            bottom = f"{rung['zone_bottom']:.2f}" if rung["zone_bottom"] else "…"
            marker = "  ← 现价在此区间" if rung["spot_here"] else ""
            lines.append(
                f"- {top} → {bottom}:仓位 {rung['position']:+.2f}"
                f"({rung['signals_short']}/4 信号翻空){marker}")
        lines += ["", "未来5日情景推演:", ""]
        for name, sc in r["scenarios"].items():
            lines.append(
                f"- {SCENARIO_ZH[name]}:收于 {sc['end_price']:.2f} → 仓位 "
                f"{sc['position_after']:+.2f}(Δ{sc['delta']:+.2f})")
        lines += render_forecast_zh(r)
        lines += ["", "### 自动解读", ""]
        lines += [f"- {s}" for s in interpret_zh(r)]
        lines.append("")
    lines += [
        "---",
        "模型:21/63/126/252日 sign 动量等权;EWMA(0.94) 波动率;"
        f"{TARGET_VOL:.0%} 目标波动率,{MAX_LEV}x 杠杆上限,仓位截断 ±1。"
        "翻转位是 ±1.5% 的区域不是精确线;不估算美元流量规模。",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="CTA replication daily report")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh",
                    help="report language (default zh)")
    args = ap.parse_args()
    force_utf8_io()
    REPORTS.mkdir(exist_ok=True)
    vix = fetch_vix()
    results = [analyze(t, vix) for t in TICKERS]
    md = render_md_zh(results) if args.lang == "zh" else render_md(results)
    today = results[0]["as_of"]
    (REPORTS / f"{today}.md").write_text(md, encoding="utf-8")
    (REPORTS / "latest.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(md)


if __name__ == "__main__":
    sys.exit(main())
