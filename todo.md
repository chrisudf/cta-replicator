# todo.md — 未决项

记**还没验完**的东西，以及每项"怎么才算可以关掉"。已经踩过并定论的坑去 [lesson.md](lesson.md)。

---

## 1. 用 Yahoo 复权数据重跑回测

**状态**：2026-12-03 的回测（状态门槛、尾盘 ALERT）都是在 Yahoo 429 的机器上用 Nasdaq 近 10 年
**未复权**数据跑的，第一年还要拿来热身，实际只有 9 年。分红会让翻转位差 0.1–1.3%。

- [ ] `python validate.py`：和 DBMF / KMLM 的相关性、2008 / 2020 / 2022 的表现还在预期范围。
- [ ] watchlist-scanner `research/cta_close_alert_backtest.py`（不带 `--nasdaq`）：QQQ 单日 Δ ≤ −0.50 的 53%（n=15）
      是否还明显高于"只看当天跌 ≥1.5%"的 34%。
- [ ] README / 注释里写死的回测数字（"QQQ 5% 对 24%""44% / 31%"等）用复权数据核对一遍。

关闭条件：三项跑完，结论不变或已按新数字改文档。

---

## 2. 半日市丢掉已收盘的 bar

`drop_partial_bar` 按 16:15 ET 判断收盘是否结算。半日市（11/27、12/24 这类 13:00 收盘）在 13:00–16:15
之间跑，会把已经收完的当天 bar 当成未收盘丢掉，报告晚一天。

- [ ] 照 watchlist-scanner `market_is_live` 的做法识别半日市（那边有 NYSE 半日表），或者在 #4 的 `NYSEHolidays`
      旁边加一张半日表。

关闭条件：半日市 13:30 ET 跑一次，报告日期是当天。影响一年 2–3 天，不急。

---

## 3. 每日报告还要不要定时跑

尾盘提醒已经放进 watchlist-scanner（按现价收盘推算 + QQQ 大幅减仓 ALERT）。本仓库的每日报告和它
一大半重叠，阈值、措辞稍有出入时两边会互相打架。

- [ ] 决定：停掉 `schedule_macos.sh` / `schedule_windows.ps1` 的定时任务，本仓库只当研究和回测工具
      （一周触发概率、每跌一档的仓位、`validate.py`、标准答案生成器）；或者保留，但明确以哪边为准。

---

## 4. 改模型时三个仓库的同步流程

不是待验证项，是每次都要做的步骤，记在这里免得忘：

1. 本仓库改模型 / 阈值 → `python tools/make_cta_golden.py` → `python test_model.py`
2. `testdata/cta_golden.json` 原样复制到 watchlist-scanner `testdata/`、ibkr-portfolio `tests/fixtures/`
3. 那两边的测试会失败，改到通过为止；三个 PR 一起开、一起合
