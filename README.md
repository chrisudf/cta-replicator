# cta-replicator

简化 CTA 趋势跟踪复制模型,估算 CTA 在美股股指(ES/NQ,用 SPY/QQQ 复权日线代理)上的仓位方向、10 年分位数和 flip levels。用于交易环境判断,不用于预测美元流量规模。

## 模型

- 信号:4 个时序动量 sign(close / close[N days ago] − 1),N = 21/63/126/252
- 合成:等权平均 → composite ∈ {−1, −0.5, 0, +0.5, +1}
- 杠杆:15% 目标波动率 ÷ EWMA(λ=0.94) 已实现波动率,上限 2x
- 仓位 = composite × 杠杆,截断到 [−1, +1]
- 分位数:仓位在过去 10 年(2520 交易日)中的 mid-rank 百分位

## 运行

```bash
.venv/bin/python cta_replicator.py    # 日报 → reports/YYYY-MM-DD.md + latest.json
.venv/bin/python validate.py          # 回测统计 + DBMF/KMLM 相关性验证
```

## 每日自动运行(launchd)

北京时间不适用——布里斯班时间每天 08:15(美股收盘后)运行:

```bash
cp com.zoez.cta-replicator.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.zoez.cta-replicator.plist
```

## 读报告的方法

- **position + 10y percentile**:>90 分位 = 买盘燃料耗尽,只剩下跌方向有 flow;<20 分位 = 机械卖压已释放
- **flip levels**:当 ±1.5% 的区域用,不是精确线。5d drift range 给出该阈值未来一周的漂移范围
- **ladder**:价格每跌破一档,composite 掉一档,对应新的目标仓位
- **tape scenarios**:5 天合成路径(含 flat)后模型仓位的变化——flat tape 也可能触发减仓(阈值向前滚动)

## 交易规则(和扫描器输出对应)

1. 防守:percentile > 90 且 spot 距中期(3m)flip level < 3% → 不开新裸卖 put,只做 spread 或减半
2. 进攻:percentile 从 >80 跌到 <20 后企稳 + EWMA vol 从峰值回落 → 之后 4–8 周是卖 put / 买 LEAP 窗口
3. 保护:percentile > 95 且 VIX < 15 → 买 60–90 天指数 put spread
4. LEAP 入场遇 flip level 邻近时:不作一票否决,改为半仓入 + 破位/收复后补(见 2026-08-01 讨论)

## 已知局限

- 只复制股指腿。2022 年式的 CTA 利润(债券/商品空头)不在模型内,validate.py 里 2022 为负是预期行为
- 各投行模型互相之间也差 ~20 分位;本模型和它们的吻合度在方向和分位数层面,美元流量估算不做
- KMLM 相关性 ≈ 0 是阴性对照(该指数不含股指)
