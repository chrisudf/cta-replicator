# cta-replicator

简化 CTA 趋势跟踪复制模型,估算 CTA 在美股股指(ES/NQ,用 SPY/QQQ 复权日线代理)上的仓位方向、10 年分位数和 flip levels,并预测未来 3 日 / 1 周内触发机械买卖的概率。用于交易环境判断,**不预测美元流量规模**。

跨平台:Windows 和 macOS/Linux 都可运行,含各自的定时任务脚本。

## 模型

- 信号:4 个时序动量 sign(close / close[N days ago] − 1),N = 21/63/126/252
- 合成:等权平均 → composite ∈ {−1, −0.5, 0, +0.5, +1}
- 杠杆:15% 目标波动率 ÷ EWMA(λ=0.94) 已实现波动率,上限 2x
- 仓位 = composite × 杠杆,截断到 [−1, +1]
- 分位数:敞口(信号 × 杠杆,截到 ±1 之前)在过去 10 年(2520 交易日)中的 mid-rank 百分位。不用截断后的仓位排:仓位有 28%(QQQ)/ 50%(SPY)的日子顶在 +1,并列算一半后最高只到 86 / 75 分位,`loaded` 永远触发不了
- 触发预测:2 万条无漂移 GBM 路径,逐日判定是否穿越翻转阈值(阈值路径是已知历史收盘价,精确处理其逐日漂移);路径上同步更新 EWMA 波动率再重算杠杆,因此包含"下跌 → 波动率升 → 杠杆降 → 追加卖出"的反馈

## 安装

依赖只有 3 个:`numpy`、`pandas`、`yfinance`。

**Windows(PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## 运行

**Windows**

```powershell
.venv\Scripts\python.exe cta_replicator.py            # 日报(中文)
.venv\Scripts\python.exe cta_replicator.py --lang en  # 英文
.venv\Scripts\python.exe validate.py                  # 回测 + ETF 相关性验证
.venv\Scripts\python.exe test_model.py                # 回归测试
```

**macOS / Linux**

```bash
.venv/bin/python cta_replicator.py
.venv/bin/python cta_replicator.py --lang en
.venv/bin/python validate.py
.venv/bin/python test_model.py
```

输出:`reports/YYYY-MM-DD.md` + `reports/latest.json`(含全部原始数值,便于程序消费)。

## 数据来源与运行时点

- **来源**:Yahoo Finance(`yfinance`),日线复权收盘价,免费无 key
- **盘中不可信**:Yahoo 的日线接口在美股开盘期间返回**未收盘的实时 bar**。代码已内置防护——美东 16:15 前若最后一根 bar 是当天的,自动丢弃并向 stderr 告警,报告退回上一个完整交易日
- **数据新鲜度**:报告顶部会标注,滞后超过 1 个交易日显示 ⚠️(美股假日或数据源卡住)
- **建议时点**:美股收盘是布里斯班时间 **06:00**(美夏令时)/ **07:00**(美冬令时),默认调度设在 **08:15 AEST**,两种情况都有充足缓冲。避免在布里斯班 23:30–06:00 手动运行(正值美股盘中)

**分红复权的坑**:`auto_adjust=True` 意味着历史价做了复权,所以报告里的长周期翻转位(如 12 个月的 627.51)**不等于当时 K 线上的实际收盘价**(实际约高 1.2%)。但作为**今天的触发价它是准确的**——最新 bar 复权因子为 1,可直接挂单。副作用:真实 CTA 交易的 ES 期货是价格回报不含分红,12 个月窗口上约有 1.2% 的系统性偏差,会让长周期信号略偏多。

## 每日自动运行

**Windows(Task Scheduler)**

```powershell
.\schedule_windows.ps1                # 每天 08:15
.\schedule_windows.ps1 -At 09:00      # 换时间
.\schedule_windows.ps1 -Remove        # 取消
```

以当前用户身份运行,无需管理员权限。机器在预定时间处于睡眠时会在唤醒后补跑(`StartWhenAvailable`)。日志:`reports/scheduled.log`。

**macOS(launchd)**

```bash
chmod +x schedule_macos.sh
./schedule_macos.sh                   # 每天 08:15
./schedule_macos.sh 9 0               # 换时间(HH MM)
./schedule_macos.sh --remove          # 取消
```

plist 按脚本实际所在路径生成,repo 移动后重跑即可。日志:`reports/scheduled.log`。

> 仓库里的 `com.zoez.cta-replicator.plist` 是最初手写的版本,`/Users/zoez/...` 写死在里面。用上面的脚本代替它。

## 读报告的方法

报告里混着**三种量纲**,顶部有口径速查,别读串:

| 量纲 | 含义 | 易错点 |
|---|---|---|
| 仓位 / Δ仓位 | 模型刻度,±1 = 满仓 | `+0.63` 是六成三个满仓,**不是 0.63%**,更不是美元 |
| 距现价 / 漂移 % | 相对当前价格的涨跌幅 | `0.2%` 在 747 上约 1.5 点 |
| 分位 | 敞口(截断前)在近 10 年 2520 天中的排名;`latest.json` 里是 `exposure_percentile_10y`,旧键 `position_percentile_10y` 保留为截断后仓位的分位 | 模型长期偏多(约 77% 的日子仓位为正,SPY 中位数 +0.99),**正仓位配低分位很正常** |

各段落:

- **本周关注(顶部)**:3 日 / 1 周的期望仓位变化、大幅增减仓概率、以及按 `触发概率 × 冲击` 排序的优先盯盘价位。这是全篇最可操作的部分
- **position + 10y percentile**:>90 分位 = 买盘燃料耗尽,只剩下跌方向有 flow(但回测里之后 20 天反而比平时平静,见 `loaded`);<20 分位 ≠ 机械卖压已释放:模型长期偏多,仓位回到 0 就进最低 20%,离满空还有一整格;"还剩多少可卖"看仓位到 −1 的距离
- **flip levels**:当 ±1.5% 的**区域**用,不是精确线(该 ±1.5% 是经验值,非计算所得)。5d drift range 给出该阈值未来一周的漂移范围
- **ladder**:价格每跌破一档,composite 掉一档,对应新的目标仓位
- **tape scenarios**:5 天合成路径(含 flat)后模型仓位的变化——flat tape 也可能触发减仓(阈值向前滚动)
- **触发概率明细**:每道翻转位的 3 日 / 1 周触发概率 + 触发后的平均仓位冲击。注意低概率高冲击的组合(尾部风险来源)
- **自动解读**:CTA 状态(见下文「CTA 三种状态」)+ 白话总结 + 自动核对下面的交易规则 1/2/3

## 交易规则(和扫描器输出对应)

1. 防守:percentile(敞口)> 90 且 spot 距中期(3m)flip level < 3% → 不开新裸卖 put,只做 spread 或减半
2. 进攻:percentile 从 >80 跌到 <20 后企稳 + EWMA vol 从峰值回落 → 之后 4–8 周是卖 put / 买 LEAP 窗口
3. 保护:percentile > 95 且 VIX < 15 → 买 60–90 天指数 put spread
4. LEAP 入场遇 flip level 邻近时:不作一票否决,改为半仓入 + 破位/收复后补(见 2026-08-01 讨论)

回测备注(2016–2026,详见下文「CTA 三种状态」):和规则 1 几乎相同的 `loaded` 之后 20 天跌 ≥5% 的概率反而低于平时;规则 2 之后 20 天跌 ≥5% 的概率高于平时,不支持当买点。报告里规则 1 因此标 ℹ️ 提示,规则 2 附回测提醒。

规则 1–3 已在报告的「自动解读」里自动核对并提示;规则 3 的 VIX 条件现在自动判断(VIX 取不到时才提示人工确认)。

## CTA 三种状态

报告的摘要表、每个标的的「自动解读」和 `latest.json`(`state` / `state_reason` / `vix`)里给出一个状态。定义和阈值与 ibkr-portfolio 的 `parser/cta_state.py`(`/api/risk/alerts` 的 market 段)完全相同,两边读出来的结论一致:

| 状态 | 条件 | 含义 |
|---|---|---|
| 🔴 `selling` 市场恐慌中 | VIX/VIX3M ≥ 1(倒挂,恰好 1.0 也算),且 1/3/6 个月信号至少一个已翻空 | 测的是市场恐慌,不一定是 CTA 在卖(QQQ 2026-11-17–27 一直是这个状态,模型仓位只从 −0.23 到 −0.24):不加仓,按止损执行。put 这时已经贵了 |
| ℹ️ `loaded` 满仓(提示) | 敞口 10 年分位 ≥ 90,且离现价下方最近的 1/3/6 个月翻转位 < 3%(12 个月不算) | 只作提示,不是报警:真破位时机械卖盘最大,VIX < 15 时加注「对冲便宜」;但 2016–2026 回测里满仓日之后 20 天跌 ≥5% 的概率低于平时(QQQ 5% 对 24%,SPY 8% 对 15%) |
| 🟢 `exhausted` CTA 短期不会再大卖 | 仓位 ≤ −0.2(已转空),EWMA 波动率比近 63 个交易日的峰值回落 ≥ 5%,且 VIX/VIX3M < 1 | CTA 短期不会再大量卖(10 天内再卖 ≥0.5 几乎为 0)。**不是买点**:之后 20 天跌 ≥5% 的概率 QQQ 44%、SPY 31%,比平时还高,见下 |
| `neutral` 中性 | 其余 | — |
| ⚪ `unknown` 未知 | VIX 取不到,而且本来可能是 selling 或 exhausted | 不能当成没事 |

按 selling → loaded → exhausted 的顺序判断,先命中的为准。

**只回答"CTA 还会不会大量卖",不是买点。** 2016–2026 回测:之后 10 天 CTA 再卖 ≥0.5 的几乎没有(QQQ 0/209、SPY 1/155 天),再卖 ≥0.25 的 QQQ 17%、SPY 18%(按模型输出的四位小数仓位算:一次信号翻转让仓位降约 0.245–0.25，先四舍五入到两位再比会把 QQQ 算成 21%),集中在 2022 年熊市;但之后 20 天价格跌 ≥5% 的概率 QQQ 44%、SPY 31%,比平时(24% / 15%)还高。2026-11 是反例:QQQ 11/4 触发,第二天跌 6.5%;11/12–13 触发,11/20 又跌 5.7% —— 这期间模型仓位一直在 −0.17 到 −0.24,下跌的驱动力不是 CTA。

门槛取 −0.2 而不是 −0.5:−0.5 之后 CTA 再卖 ≥0.25 的概率是 0%,但一年只触发约 5 天、2026 年 0 天,而价格之后 20 天跌 ≥5% 的概率(28–29%)并没有更低 —— 门槛再严也变不成买点,只会让提示几乎不出现。

`exhausted` 2026-12-02 之前是"分位 ≤ 20":模型长期偏多,仓位回到 0 就排进最低 20%,离满空还有一整格,22% 的这种日子 10 天内转成 `selling`(如 SPY 2026-03-11 仓位 0.00,到 3/25 降到 −0.57)。规则 2("分位从 >80 跌到 <20 后企稳")原样保留,但回测不支持它当买点:那之后 20 天跌 ≥5% 的概率比平时高。

- **VIX 数据**:yfinance 的 `^VIX` 和 `^VIX3M`,取两者**同一天**的最近收盘,未收盘的 bar 同样丢弃。比值四舍五入到 3 位小数,分位到 0.1、翻转位距离到 0.01%、波动率回落到 0.01%,和 `cta_state.py` 的取整一致,边界上的值两边落在同一侧
- **和规则的关系**:`loaded` ≈ 规则 1(规则 1 只看 3 个月翻转位,状态看 1/3/6 个月中最近的那个);`exhausted` ≈ 规则 2 的自动版;「对冲便宜」= 规则 3 的 VIX 条件。规则 1/2/3 原样保留在「自动解读」里

## 三个仓库对同一份标准答案

同一套模型还在 watchlist-scanner (`cta_state.py`) 和 ibkr-portfolio (`parser/cta_state.py`) 里各有一份。
`testdata/cta_golden.json` 是本仓库算出的标准答案(合成价格 + 117 个检查日的仓位、敞口、分位、翻转位、状态),
三个仓库放同一份文件,各自的测试逐项对照。有意改模型或阈值时:

1. `python tools/make_cta_golden.py` 重新生成
2. 把 `testdata/cta_golden.json` 原样复制到另外两个仓库(scanner: `testdata/`,ibkr-portfolio: `tests/fixtures/`)
3. 它们的测试会失败,直到代码跟上 —— 这就是想要的效果

## 已知局限

- 只复制股指腿。2022 年式的 CTA 利润(债券/商品空头)不在模型内,validate.py 里 2022 为负是预期行为
- 各投行模型互相之间也差 ~20 分位;本模型和它们的吻合度在方向和分位数层面,美元流量估算不做
- KMLM 相关性 ≈ 0 是阴性对照(该指数不含股指)
- 触发预测是**风险度量不是方向预测**:GBM 无漂移、波动率取当前 EWMA 值并在整个预测期保持,回答的是"什么都不知道的前提下本周撞线的概率"
- Δ仓位是模型仓位变化,**不是美元规模**——本模型不估算流量金额

## 开发

`test_model.py` 是无网络的合成数据回归测试(15 组,含三种状态的分类边界),不需要 pytest,直接跑即可;也兼容 `pytest test_model.py`(pytest 下任一项检查失败,该测试即失败)。

行尾由 `.gitattributes` 锁定为 LF。`core.autocrlf` 在 Windows 上默认会把工作区转成 CRLF,导致两个平台生成的 patch 互相打不上——这条规则消除了该问题。
