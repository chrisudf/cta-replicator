#!/usr/bin/env python3
"""Synthetic-data tests for the critical math in cta_replicator.py.

Run: .venv/bin/python test_model.py  (prints PASS/FAIL per check, exit 1 on any FAIL)
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from cta_replicator import (HORIZONS, LOOKBACKS, SCENARIO_DAYS,
                            build_positions, classify_state, composite_ladder,
                            flip_levels, flow_forecast, tape_scenarios,
                            vix_snapshot, vol_peak)

FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)
        # Standalone, every check runs and main() reports them all; under
        # pytest a failed check must fail its test, not just print FAIL.
        if "PYTEST_CURRENT_TEST" in os.environ:
            raise AssertionError(f"{name}: {detail}")


def mkseries(values, start="2015-01-01") -> pd.Series:
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(np.asarray(values, dtype=float), index=idx, name="TEST")


def test_flip_threshold_indexing():
    print("flip threshold indexing: level for lookback L == close L bars ago")
    close = mkseries(np.linspace(100, 200, 400))
    fl = flip_levels(close)
    for name, lb in LOOKBACKS.items():
        expected = float(close.iloc[-1 - lb])
        check(f"{name} level == close.iloc[-1-{lb}]",
              fl[name]["level"] == expected,
              f"got {fl[name]['level']}, expected {expected}")
    # signal flips exactly when today's close crosses that threshold
    for name, lb in LOOKBACKS.items():
        for bump, want in [(1.001, 1.0), (0.999, -1.0)]:
            c = close.copy()
            c.iloc[-1] = c.iloc[-1 - lb] * bump
            pos = build_positions(c)
            check(f"{name} sign with close = threshold*{bump}",
                  pos[f"sig_{name}"].iloc[-1] == want,
                  f"got {pos[f'sig_{name}'].iloc[-1]}")


def test_no_lookahead():
    print("no look-ahead: history unchanged when future bars are appended")
    rng = np.random.default_rng(7)
    close = mkseries(100 * np.cumprod(1 + rng.normal(0, 0.01, 600)))
    full = build_positions(close)
    trunc = build_positions(close.iloc[:500])
    same = np.allclose(full["position"].iloc[:500].fillna(9),
                       trunc["position"].fillna(9))
    check("position[:500] identical with/without future data", same)


def test_ladder():
    print("ladder: zone occupancy and composite when one signal already short")
    rng = np.random.default_rng(3)
    close = mkseries(100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 400)))
    # force QQQ-like state: 1m short, others long
    close.iloc[-1] = close.iloc[-22] * 0.97
    if not (close.iloc[-1] > close.iloc[-64]
            and close.iloc[-1] > close.iloc[-127]
            and close.iloc[-1] > close.iloc[-253]):
        # regenerate deterministically upward if the draw didn't cooperate
        close = mkseries(np.linspace(100, 200, 400))
        close.iloc[-1] = close.iloc[-22] * 0.97
    pos = build_positions(close)
    ladder = composite_ladder(close, pos)
    occupied = [r for r in ladder if r["spot_here"]]
    check("exactly one rung marked as containing spot", len(occupied) == 1)
    if occupied:
        r = occupied[0]
        check("spot sits in the 1-signal-short rung", r["signals_short"] == 1,
              f"got {r['signals_short']}")
        check("composite in that rung == +0.5", r["composite"] == 0.5)
    comps = [r["composite"] for r in ladder]
    check("ladder composites are (1, .5, 0, -.5, -1)",
          comps == [1.0, 0.5, 0.0, -0.5, -1.0], f"got {comps}")
    lev = float(pos["leverage"].iloc[-1])
    check("rung positions == clip(composite*leverage)",
          all(np.isclose(r["position"],
                         float(np.clip(r["composite"] * lev, -1, 1)))
              for r in ladder))


def test_scenarios():
    print("tape scenarios: flat tape with far-away thresholds keeps position")
    close = mkseries(np.r_[np.linspace(100, 180, 380),
                           np.full(20, 180.0)])  # strong old trend, flat recent
    sc = tape_scenarios(close)
    p0 = float(build_positions(close)["position"].iloc[-1])
    check("flat scenario ~ unchanged position",
          abs(sc["flat"]["position_after"] - p0) < 0.15,
          f"p0={p0:.2f} after={sc['flat']['position_after']:.2f}")
    check("down 7.5% cuts position vs flat",
          sc["down_7.5%"]["position_after"] <= sc["flat"]["position_after"])
    check("scenario end price arithmetic",
          np.isclose(sc["down_5%"]["end_price"], 180.0 * 0.95))


def test_drift_window():
    print("flip drift window covers days 1..5 ahead, not today")
    close = mkseries(np.linspace(100, 200, 400))
    fl = flip_levels(close)
    for name, lb in LOOKBACKS.items():
        want = close.iloc[-lb: -lb + SCENARIO_DAYS]
        check(f"{name} drift min == close[-{lb}:][:5].min()",
              np.isclose(fl[name]["drift_next5d_min"], float(want.min())))
        check(f"{name} drift max == close[-{lb}:][:5].max()",
              np.isclose(fl[name]["drift_next5d_max"], float(want.max())))
        # today's threshold must be excluded (series is strictly increasing)
        check(f"{name} drift excludes today's threshold",
              fl[name]["drift_next5d_min"] > fl[name]["level"])


def test_forecast():
    print("flow forecast: trigger probabilities behave sanely")
    rng = np.random.default_rng(11)
    close = mkseries(100 * np.cumprod(1 + rng.normal(0.0008, 0.01, 800)))
    pos = build_positions(close)
    fc = flow_forecast(close, pos)

    check("both horizons present", set(fc) == set(HORIZONS))
    probs3 = {n: fc["3d"]["levels"][n]["p_trigger"] for n in LOOKBACKS}
    probs5 = {n: fc["1w"]["levels"][n]["p_trigger"] for n in LOOKBACKS}
    check("probabilities in [0,1]",
          all(0.0 <= p <= 1.0 for p in list(probs3.values()) + list(probs5.values())))
    check("1w trigger prob >= 3d for every level",
          all(probs5[n] >= probs3[n] - 1e-12 for n in LOOKBACKS),
          f"3d={probs3} 5d={probs5}")

    # the furthest-away level must be no more likely to fire than the nearest
    dist = {n: abs(fc["1w"]["levels"][n]["distance_pct"]) for n in LOOKBACKS}
    near, far = min(dist, key=dist.get), max(dist, key=dist.get)
    check("nearest level triggers more often than furthest",
          probs5[near] >= probs5[far], f"near={probs5[near]} far={probs5[far]}")

    check("expected delta within +-2 (position is clipped to +-1)",
          all(abs(fc[h]["expected_delta"]) <= 2.0 for h in HORIZONS))
    check("q05 <= q95", all(fc[h]["delta_q05"] <= fc[h]["delta_q95"]
                            for h in HORIZONS))

    again = flow_forecast(close, pos)
    check("deterministic across runs (fixed seed)",
          all(again["1w"]["levels"][n]["p_trigger"] == probs5[n]
              for n in LOOKBACKS))


def test_forecast_far_barrier():
    print("flow forecast: unreachable barrier => ~zero trigger probability")
    # flat tape at very low vol, thresholds far below spot
    close = mkseries(np.r_[np.linspace(100, 300, 380), np.full(20, 300.0)])
    pos = build_positions(close)
    fc = flow_forecast(close, pos)
    p12 = fc["1w"]["levels"]["12m"]["p_trigger"]
    check("12m level 60%+ below spot almost never fires in a week", p12 < 0.02,
          f"got {p12:.3f}")


def test_partial_bar_guard():
    print("partial-bar guard: intraday bar dropped, settled bar kept")
    from unittest import mock
    import cta_replicator as c
    idx = pd.bdate_range("2026-06-01", periods=40)
    s = pd.Series(np.arange(40, dtype=float) + 100, index=idx, name="TEST")
    last = idx[-1].date()
    cases = [("11:30", True), ("16:05", True), ("16:20", False), ("20:00", False)]
    for hhmm, should_drop in cases:
        fake = pd.Timestamp(f"{last} {hhmm}", tz="America/New_York")
        with mock.patch.object(pd.Timestamp, "now", staticmethod(lambda tz=None: fake)):
            out = c.drop_partial_bar(s.copy())
        dropped = out.index[-1].date() != last
        check(f"{hhmm} ET -> {'drop' if should_drop else 'keep'}",
              dropped == should_drop, f"dropped={dropped}")
    # a bar from a previous session is never dropped, whatever the clock says
    fake = pd.Timestamp(f"{idx[-1].date()} 11:30", tz="America/New_York")
    older = s.iloc[:-1]
    with mock.patch.object(pd.Timestamp, "now", staticmethod(lambda tz=None: fake)):
        out = c.drop_partial_bar(older.copy())
    check("yesterday's bar kept during today's session", len(out) == len(older))


def test_session_age():
    print("staleness: only settled sessions count; pre-market is not stale")
    from unittest import mock
    import cta_replicator as c

    def age(last_bar: str, now: str) -> int:
        s = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2026-11-20", last_bar]))
        fake = pd.Timestamp(now, tz="America/New_York")
        with mock.patch.object(pd.Timestamp, "now", staticmethod(lambda tz=None: fake)):
            return c.session_age(s)

    # 2026-11-27 Fri, 11-30 Mon, 12-01 Tue, 12-02 Wed
    cases = [
        ("2026-12-01", "2026-12-02 05:40", 0, "Tue close, Wed pre-market"),
        ("2026-12-01", "2026-12-02 11:00", 0, "Tue close, Wed mid-session"),
        ("2026-12-01", "2026-12-02 16:05", 0, "Tue close, Wed 16:05 (not settled)"),
        ("2026-12-01", "2026-12-02 16:20", 1, "Tue close, Wed settled"),
        ("2026-12-01", "2026-12-01 20:00", 0, "Tue close, Tue evening"),
        ("2026-11-30", "2026-12-02 05:40", 1, "Mon close, Wed pre-market"),
        ("2026-11-27", "2026-11-29 12:00", 0, "Fri close, Sunday"),
        ("2026-11-27", "2026-11-30 08:00", 0, "Fri close, Mon pre-market"),
        ("2026-11-27", "2026-11-30 17:00", 1, "Fri close, Mon settled"),
        # NYSE holidays: 11-26 Thanksgiving, 12-25 Christmas (Fri), 2027-01-01 (Fri)
        ("2026-11-25", "2026-11-26 18:00", 0, "Wed close, Thanksgiving evening"),
        ("2026-11-25", "2026-11-27 08:00", 0, "Wed close, Fri pre-market after Thanksgiving"),
        ("2026-12-24", "2026-12-25 18:00", 0, "Thu close, Christmas evening"),
        ("2026-12-24", "2026-12-28 08:00", 0, "Thu close, Mon pre-market after Christmas"),
        ("2026-12-24", "2026-12-28 16:20", 1, "Thu close, Mon settled"),
        ("2026-12-31", "2027-01-02 12:00", 0, "Thu close, Saturday after New Year"),
        ("2026-04-02", "2026-04-03 18:00", 0, "Thu close, Good Friday evening"),
    ]
    for last_bar, now, want, label in cases:
        got = age(last_bar, now)
        check(f"{label} -> {want}", got == want, f"got {got}")
    from cta_replicator import NYSEHolidays
    got = [d.strftime("%m-%d") for d in NYSEHolidays().holidays("2027-01-01", "2027-12-31")]
    want = ["01-01", "01-18", "02-15", "03-26", "05-31", "06-18", "07-05",
            "09-06", "11-25", "12-24"]  # NYSE's published 2027 closures
    check("NYSE 2027 holidays", got == want, f"got {got}")
    # Saturday New Year is not moved to Friday when that Friday ends the year:
    # NYSE traded on 2021-12-31 and will on 2027-12-31
    got = [str(d.date()) for d in NYSEHolidays().holidays("2021-12-30", "2022-01-03")
           .union(NYSEHolidays().holidays("2027-12-30", "2028-01-03"))
           if d.dayofweek < 5]  # the Saturday itself may be listed; it is no session anyway
    check("Saturday New Year: no Friday closure", got == [], f"got {got}")
    check("Fri close, Saturday New Year -> 0 on Mon pre-market",
          age("2027-12-31", "2028-01-03 08:00") == 0)


def test_percentile():
    print("mid-rank percentile on a hand-checkable series")
    from cta_replicator import position_percentile
    vals = pd.Series([0.0] * 100 + [1.0] * 150 + [0.5] * 2 + [1.0] * 100)
    # current = 1.0; below: 102 of 352; ties: 250 -> (102 + 125)/352 = 64.49%
    got = position_percentile(vals)
    check("mid-rank formula", np.isclose(got, (102 + 0.5 * 250) / 352 * 100),
          f"got {got:.2f}")


def test_exposure_unclipped():
    print("exposure = composite x leverage before the clip; percentile ranks it")
    from cta_replicator import build_positions, position_percentile
    idx = pd.bdate_range("2015-01-01", periods=600)
    up = pd.Series(100 * 1.001 ** np.arange(600), index=idx)
    pos = build_positions(up)
    check("steady uptrend: exposure at the 2x leverage cap",
          np.isclose(pos["exposure"].iloc[-1], 2.0), f"{pos['exposure'].iloc[-1]:.3f}")
    check("position is the exposure clipped to +1", pos["position"].iloc[-1] == 1.0)
    # Half the window pinned at +1: the clipped rank tops out near 75, so loaded
    # (>= 90) could never fire; the exposure's rank separates "just full" from "2x".
    clipped = pd.Series([0.0] * 1260 + [1.0] * 1260)
    raw = pd.Series([0.0] * 1260 + [1.0 + i / 1260 for i in range(1260)])
    check("clipped rank stays below 90", position_percentile(clipped) < 90)
    check("exposure rank reaches the top", position_percentile(raw) > 99)


def state_input(pct=50.0, dist=None, off_peak=0.10, pos=0.5) -> dict:
    """A hand-built analyze() result with only what classify_state reads.

    dist: % of spot above each flip level (negative = level above spot, which
    means that signal is already short). Default: every level 10% below spot.
    """
    dist = {"1m": 10.0, "3m": 10.0, "6m": 10.0, "12m": 10.0, **(dist or {})}
    return {
        "exposure_percentile_10y": pct,
        "position": pos,
        "signals": {n: 1.0 if d > 0 else -1.0 for n, d in dist.items()},
        "flip_levels": {n: {"level": 100.0, "distance_pct": d}
                        for n, d in dist.items()},
        "vol_annualized_pct": 19.0, "vol_peak_pct": 20.0,
        "vol_peak_date": "2026-11-20", "vol_off_peak": off_peak,
    }


def vix_at(ratio, level=20.0):
    return {"as_of": "2026-11-30", "vix": level, "vix3m": level / ratio,
            "ratio": ratio}


def test_state_selling():
    print("CTA state: selling needs inversion (ratio >= 1) AND a 1/3/6m short")
    short_1m = state_input(dist={"1m": -1.0})
    check("ratio exactly 1.0 + 1m short -> selling",
          classify_state(short_1m, vix_at(1.0))["state"] == "selling")
    check("ratio 0.999 + 1m short -> not selling",
          classify_state(short_1m, vix_at(0.999))["state"] != "selling")
    only_12m = state_input(dist={"12m": -1.0})
    check("ratio 1.2 but only 12m short -> not selling",
          classify_state(only_12m, vix_at(1.2))["state"] == "neutral")
    # selling outranks exhausted even at a low percentile
    low = state_input(pct=10.0, dist={"3m": -2.0}, pos=-0.6)
    check("selling checked before exhausted",
          classify_state(low, vix_at(1.05))["state"] == "selling")


def test_state_loaded():
    print("CTA state: loaded at percentile >= 90 within 3% of a 1/3/6m flip")
    near = {"3m": 2.9}
    check("pct 90.0, 3m 2.9% away -> loaded",
          classify_state(state_input(90.0, near), vix_at(0.9))["state"] == "loaded")
    check("pct 89.9 -> neutral",
          classify_state(state_input(89.9, near), vix_at(0.9))["state"] == "neutral")
    check("pct 89.96 rounds to 90.0 -> loaded (same rounding as cta_state.py)",
          classify_state(state_input(89.96, near), vix_at(0.9))["state"] == "loaded")
    check("exactly 3.0% away -> not loaded",
          classify_state(state_input(95.0, {"3m": 3.0}), vix_at(0.9))["state"]
          == "neutral")
    check("12m flip 1% away does not make it loaded",
          classify_state(state_input(95.0, {"12m": 1.0}), vix_at(0.9))["state"]
          == "neutral")
    cheap = classify_state(state_input(95.0, near), vix_at(0.9, level=14.9))
    check("VIX 14.9 -> reason says hedges are cheap",
          "对冲便宜" in cheap["state_reason"] and "cheap" in cheap["state_reason_en"])
    dear = classify_state(state_input(95.0, near), vix_at(0.9, level=15.0))
    check("VIX 15.0 -> no cheap-hedge note", "对冲便宜" not in dear["state_reason"])
    check("loaded needs no VIX",
          classify_state(state_input(95.0, near), None)["state"] == "loaded")


def test_state_exhausted():
    print("CTA state: exhausted at position <= -0.2, vol 5% off peak, no inversion")
    ex = classify_state(state_input(20.0, off_peak=0.05, pos=-0.2), vix_at(0.97))
    check("position -0.20, off 5%, ratio 0.97 -> exhausted",
          ex["state"] == "exhausted" and "仓位 -0.20(已转空)" in ex["state_reason"])
    check("position -0.1999 -> neutral",
          classify_state(state_input(5.0, off_peak=0.05, pos=-0.1999), vix_at(0.97))["state"]
          == "neutral")
    check("flat position at a low percentile is not exhausted (SPY 2026-03-11)",
          classify_state(state_input(5.0, off_peak=0.10, pos=0.0), vix_at(0.97))["state"]
          == "neutral")
    check("vol off peak 4.99% -> neutral",
          classify_state(state_input(15.0, off_peak=0.0499, pos=-0.6), vix_at(0.97))["state"]
          == "neutral")
    check("ratio exactly 1.0 (inverted) -> not exhausted",
          classify_state(state_input(15.0, pos=-0.6), vix_at(1.0))["state"] == "neutral")


def test_state_unknown_without_vix():
    print("CTA state: a missing VIX is unknown, never read as calm")
    check("no VIX, position -0.6 -> unknown",
          classify_state(state_input(15.0, pos=-0.6), None)["state"] == "unknown")
    check("no VIX, 1m short -> unknown",
          classify_state(state_input(dist={"1m": -1.0}), None)["state"] == "unknown")
    check("no VIX, pct 50 and all long -> neutral (no VIX state was possible)",
          classify_state(state_input(50.0), None)["state"] == "neutral")
    check("NaN percentile, no shorts, no VIX -> neutral",
          classify_state(state_input(float("nan")), None)["state"] == "neutral")


def test_vix_snapshot_common_day():
    print("VIX snapshot: VIX and VIX3M read on their latest common close")
    days = pd.bdate_range("2026-11-24", periods=5)          # 24..28
    vix = pd.Series([18.0, 19.0, 20.0, 21.0, 25.0], index=days)
    vix3m = pd.Series([20.0, 20.0, 21.0, 22.0], index=days[:4])
    snap = vix_snapshot(vix, vix3m)
    check("uses the last day both have", snap["as_of"] == str(days[3].date()),
          f"got {snap['as_of']}")
    check("ratio rounded to 3", snap["ratio"] == round(21.0 / 22.0, 3))
    try:
        vix_snapshot(vix.iloc[:1], vix3m.iloc[1:])
        raised = False
    except RuntimeError:
        raised = True
    check("no common day raises", raised)


def test_vol_peak():
    print("vol peak: off-peak measured against the last 63 sessions only")
    idx = pd.bdate_range("2026-01-01", periods=100)
    vol = pd.Series(0.20, index=idx)
    vol.iloc[10] = 0.80          # older than 63 sessions: ignored
    vol.iloc[60] = 0.25
    vp = vol_peak(pd.DataFrame({"vol": vol}))
    check("peak is the in-window high", np.isclose(vp["vol_peak_pct"], 25.0),
          f"got {vp['vol_peak_pct']}")
    check("off peak = 1 - 0.20/0.25", vp["vol_off_peak"] == 0.2)
    check("peak date", vp["vol_peak_date"] == str(idx[60].date()))


def test_golden():
    print("golden: testdata/cta_golden.json still matches this model (shared with "
          "watchlist-scanner / ibkr-portfolio)")
    import json
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
    from make_cta_golden import model_at
    g = json.loads((Path(__file__).resolve().parent / "testdata" / "cta_golden.json")
                   .read_text(encoding="utf-8"))
    close = pd.Series(g["closes"], index=pd.DatetimeIndex(g["dates"]))
    bad = []
    for want in g["checks"]:
        got = model_at(close.iloc[:want["n"]], want["vix"])
        same = got["state"] == want["state"] and all(
            np.isclose(got[k], want[k], rtol=0, atol=1e-9)
            for k in ("position", "exposure", "percentile", "vol", "vol_off_peak"))
        same = same and set(got["flips"]) == set(want["flips"]) and all(
            got["flips"][n]["signal"] == f["signal"]
            and np.isclose(got["flips"][n]["level"], f["level"], rtol=0, atol=1e-9)
            and np.isclose(got["flips"][n]["distance_pct"], f["distance_pct"], rtol=0, atol=1e-9)
            for n, f in want["flips"].items())
        if not same:
            bad.append(want["date"])
    check(f"{len(g['checks'])} check days match "
          "(on purpose? run tools/make_cta_golden.py and copy the file to the other repos)",
          not bad, f"differ on {bad[:5]}")


def main() -> int:
    for fn in [test_flip_threshold_indexing, test_no_lookahead, test_ladder,
               test_scenarios, test_drift_window, test_forecast,
               test_forecast_far_barrier, test_partial_bar_guard,
               test_session_age, test_percentile, test_exposure_unclipped,
               test_state_selling, test_state_loaded,
               test_state_exhausted, test_state_unknown_without_vix,
               test_vix_snapshot_common_day, test_vol_peak, test_golden]:
        fn()
        print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S): {FAILURES}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
