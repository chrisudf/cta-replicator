#!/usr/bin/env python3
"""Synthetic-data tests for the critical math in cta_replicator.py.

Run: .venv/bin/python test_model.py  (prints PASS/FAIL per check, exit 1 on any FAIL)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from cta_replicator import (HORIZONS, LOOKBACKS, SCENARIO_DAYS,
                            build_positions, composite_ladder, flip_levels,
                            flow_forecast, tape_scenarios)

FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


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


def test_percentile():
    print("mid-rank percentile on a hand-checkable series")
    from cta_replicator import position_percentile
    vals = pd.Series([0.0] * 100 + [1.0] * 150 + [0.5] * 2 + [1.0] * 100)
    # current = 1.0; below: 102 of 352; ties: 250 -> (102 + 125)/352 = 64.49%
    got = position_percentile(vals)
    check("mid-rank formula", np.isclose(got, (102 + 0.5 * 250) / 352 * 100),
          f"got {got:.2f}")


def main() -> int:
    for fn in [test_flip_threshold_indexing, test_no_lookahead, test_ladder,
               test_scenarios, test_drift_window, test_forecast,
               test_forecast_far_barrier, test_partial_bar_guard,
               test_percentile]:
        fn()
        print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S): {FAILURES}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
