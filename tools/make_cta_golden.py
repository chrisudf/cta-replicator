#!/usr/bin/env python3
"""生成 testdata/cta_golden.json —— 三个仓库共用的 CTA 模型标准答案。

同一套 CTA 模型有三份代码: 本仓库 (pandas, 以它为准)、watchlist-scanner 的
cta_state.py、ibkr-portfolio 的 parser/cta_state.py。三份各自跑同一份价格,
和这里算出的结果逐项对 —— 哪份改漏了, 它的测试直接失败, 不用再手工逐日重放。

价格是合成的 (固定种子, 存进文件): 牛市 → 急跌 → 震荡 → 熊市 → 反弹 → 慢牛,
让五种状态都出现。VIX 也是按规则合成的, 不代表真实行情。

改了模型或阈值 (有意的) 之后:
    python tools/make_cta_golden.py
然后把 testdata/cta_golden.json **原样**复制到另外两个仓库, 它们的测试会失败,
直到代码跟上。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cta_replicator as c  # noqa: E402

OUT = ROOT / "testdata" / "cta_golden.json"
N_DAYS = 3200
CHECKS_FROM = 2850          # 前面留够 252 回看 + 2520 分位窗口
CHECK_EVERY = 3


def synth_prices() -> pd.Series:
    """分段漂移 / 波动的几何随机游走, 收盘价取 4 位小数 (存文件的就是这些数)。"""
    rng = np.random.default_rng(20261203)
    #       (天数, 日漂移, 日波动)
    legs = [(2850, 0.0005, 0.010),   # 长牛: 撑满分位窗口
            (40, 0.0012, 0.006),     # 平稳上涨 -> 满仓
            (25, -0.0090, 0.028),    # 急跌 -> 信号翻空, 配倒挂 VIX = 恐慌
            (45, 0.0000, 0.014),     # 震荡
            (60, -0.0030, 0.018),    # 熊市 -> 转空
            (60, 0.0000, 0.008),     # 波动回落 -> 短期不会再大卖
            (120, 0.0015, 0.009)]    # 反弹慢牛
    rets = np.concatenate([rng.normal(mu, sd, n) for n, mu, sd in legs])
    px = np.round(100 * np.cumprod(1 + rets), 4)
    idx = pd.bdate_range(end="2026-11-30", periods=len(px))
    return pd.Series(px, index=idx, name="GOLD")


def synth_vix(close: pd.Series) -> dict | None:
    """按近 21 天涨跌造一个 VIX 读数; 每第 11 个检查日故意给 None (取不到)。"""
    r21 = close.iloc[-1] / close.iloc[-22] - 1
    ratio = 1.06 if r21 < -0.06 else 0.995 if r21 < -0.03 else 0.88
    vix = 13.0 if ratio < 0.9 else 24.0
    return {"as_of": str(close.index[-1].date()), "vix": vix,
            "vix3m": round(vix / ratio, 2), "ratio": round(ratio, 3)}


def model_at(close: pd.Series, vix: dict | None) -> dict:
    """analyze() 里和状态有关的那部分, 不取数、不做预测。"""
    pos = c.build_positions(close)
    last = pos.iloc[-1]
    r = {
        "signals": {n: float(last[f"sig_{n}"]) for n in c.LOOKBACKS},
        "position": float(last["position"]),
        "exposure": float(last["exposure"]),
        "exposure_percentile_10y": c.position_percentile(pos["exposure"]),
        "flip_levels": c.flip_levels(close),
        "vol_annualized_pct": float(last["vol"] * 100),
        **c.vol_peak(pos),
    }
    st = c.classify_state(r, vix)["state"]
    return {
        "n": len(close),
        "date": str(close.index[-1].date()),
        "vix": vix,
        "position": r["position"],
        "exposure": r["exposure"],
        "percentile": r["exposure_percentile_10y"],
        "vol": float(last["vol"]),
        "vol_off_peak": r["vol_off_peak"],
        "flips": {n: {"level": fl["level"], "distance_pct": fl["distance_pct"],
                      "signal": r["signals"][n]}
                  for n, fl in r["flip_levels"].items()},
        "state": st,
    }


def main() -> None:
    close = synth_prices()
    assert len(close) == N_DAYS
    checks = []
    for k, n in enumerate(range(CHECKS_FROM, N_DAYS + 1, CHECK_EVERY)):
        part = close.iloc[:n]
        vix = None if k % 11 == 10 else synth_vix(part)
        checks.append(model_at(part, vix))
    states = pd.Series([ch["state"] for ch in checks]).value_counts().to_dict()
    missing = {"selling", "loaded", "exhausted", "neutral", "unknown"} - set(states)
    if missing:
        raise SystemExit(f"合成数据没覆盖到这些状态: {missing} ({states})")
    OUT.parent.mkdir(exist_ok=True)
    head = {
        "about": "CTA 模型标准答案, 由 cta-replicator tools/make_cta_golden.py 生成; "
                 "合成价格, 不是行情。三个仓库放同一份, 不要手改。",
        "thresholds": {"LOADED_PCTL": c.LOADED_PCTL, "LOADED_FLIP_PCT": c.LOADED_FLIP_PCT,
                       "EXHAUSTED_POS": c.EXHAUSTED_POS, "VOL_DECLINE": c.VOL_DECLINE,
                       "VIX_INVERTED": c.VIX_INVERTED},
        "dates": [str(d.date()) for d in close.index],
        "closes": [float(x) for x in close],
    }
    dump = lambda x: json.dumps(x, ensure_ascii=False)          # noqa: E731
    # 每个键 / 每个检查日一行: diff 看得清改了哪天, 文件也不会上万行
    body = [f" {dump(k)}: {dump(v)}," for k, v in head.items()]
    body += [' "checks": [', ",\n".join("  " + dump(ch) for ch in checks), " ]"]
    OUT.write_text("{\n" + "\n".join(body) + "\n}\n", encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(checks)} 个检查日, 状态 {states}")


if __name__ == "__main__":
    main()
