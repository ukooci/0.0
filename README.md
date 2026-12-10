# polymarket-alpha-engine · 规则型市场分析模块

对按规则结算的 Polymarket 市场：把规则写成 YAML → 追踪触发距离 → 联合蒙特卡洛算 `p_model` →
和可成交价对比，只在**所有**解释 × 压力档位下都有足够优势时写入**纸面**交易日志。
不下单、不接触私钥。实现规格见上级目录的《Polymarket 规则型市场分析模块 · 实现规格.md》。

## 安装与运行

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

```bash
.venv/bin/python -m rule_markets.run_daily                 # 依次跑模块 1→4，全部写入 data/rule_markets.db
.venv/bin/python -m pytest -q                              # 29 个测试
```

| 命令 | 作用 |
| --- | --- |
| `python -m rule_markets.rules_fetch --probe rules/<x>.yaml` | 打印 Gamma 原始 JSON（探测字段） |
| `python -m rule_markets.rules_fetch --print-hash rules/<x>.yaml` | 打印规则原文、两个哈希、token、手续费 |
| `python -m rule_markets.triggers rules/<x>.yaml --asof 2026-11-05` | 触发距离表（可回算任意日期） |
| `python -m rule_markets.model rules/<x>.yaml` | 6 个场景的敏感性表 |
| `python -m rule_markets.run_daily --offline --skip-book` | 不联网（行情用缓存，不校验规则，不出信号） |
| `python -m rule_markets.run_daily --human-note "..."` | 出信号时把人工判断写进 `paper_signals.human_note` |
| `python -m rule_markets.evaluate` | 已结算信号的命中率、盈亏，模型 vs 市场 Brier |

定时：`deploy/com.rule-markets.run-daily.plist`（**未安装**，安装命令写在文件注释里）。

## 目录

```
rule_markets/
  rules_fetch.py   模块 1：拉规则原文、校验 sha256 / conditionId、落库
  triggers.py      模块 2：ATH、回撤、距离、触发价、触发日期；人工事件 CSV
  model.py         模块 3：联合块自助 + 波动缩放 + 滑动窗口判定（解释 A/B）
  signal.py        模块 4：吃单均价、手续费、6 场景最不利 edge、闸门
  run_daily.py     入口
  evaluate.py      结算后补全 resolved_outcome / pnl，Brier 对比
  calendar.py      NYSE 交易日历
  store.py         SQLite（data/rule_markets.db）
  sources/prices.py      PriceSource 接口：yfinance → 本地缓存兜底
  sources/polymarket.py  Gamma / CLOB 只读客户端
rules/ai-bubble-burst-in-2026.yaml   规则 YAML（reviewed: false，待人工审核）
data/manual_events.csv               E3/E4/E5 人工录入
data/siliconData_h100_rental.csv     E5 指数手动录入（date,price）
```

## 实现中做出的决定（需要你知道的）

1. **两个规则哈希**。market 级 `description`（结算以它为准）**没有**「单个 90 天窗口、且窗口不晚于截止日」的澄清段，
   这段只在 event 级 `description` 里。两段都校验，任一变化即停止出信号。
2. **行情备用源**。Stooq 现在有 JS 浏览器验证（反爬），不能用；备用改为本地数据库里上次成功拉取的行情，
   超过 `max_price_age_h` 即不出信号。新数据源只需实现 `PriceSource.history()`。
3. **手续费**按官方文档：每股 taker fee = `rate × p × (1−p)`（`feeSchedule.exponent` 作用在价格项上），从市场信息读取。
4. **解释 A 下 E6（多标的取或）**：任一标的各自穿越即算发生。
5. **“90 天窗口”**：三个事件日期落在连续 90 个日历日内（最晚 − 最早 ≤ 89 天）。已写入 YAML 的 `ambiguities`。
6. **规则不确定闸门**：同一压力档下 A/B 概率差 > 10pp 时记为“规则不确定”、不出信号（规格「开放问题」一节）。
   `--allow-rule-uncertain` 可关闭。
7. **YAML 未审核闸门**：`reviewed: false` 时不出信号。逐条核对 `source_quote` 后改为 `true`。
8. **解释 A 的阈值 0% 测试**：阈值 0 时条件永远满足、从不“穿越”，所以 A 下 p=0（不是 1）。规格里 “p 应为 1” 的检查对解释 B 成立，测试按此编写。

## 验收状态

| 步骤 | 状态 |
| --- | --- |
| 1 规则 YAML + 探测脚本 | ✅ YAML 每条都带 `source_quote`；**待人工审核** |
| 2 触发距离 | ✅ 2026-11-05 回算 SOXX 39.6%。NVDA 当日 24.1%，报道的 ~22% 对应 11-06 收盘（22.0%）：是报道日期不同，不是价格口径问题。拆股、假期、缺失数据都有单元测试 |
| 3 概率模型 | ✅ 阈值 0/99%、k 单调、联合 vs 独立、种子可复现、20,000 路径 6 场景约 1.4 秒 |
| 4 盘口与信号 | ✅ 固定订单簿 `fill_price` 与手算一致（0.113208），手续费与文档表格一致 |
| 5 存储与定时 | ⏳ 全部写库已实现；launchd 配置已生成未安装；“连续 5 个交易日无报错”需要实际运行验证 |

## 当前市场的读数（2026-11-23 收盘）

- 已发生：**E2**（SOXX 11-20 收盘回撤 43.5%，随后反弹到 36%）；**E6** 状态上满足（SMCI 自 2024 年回撤超 79%）。
- 解释 B 下窗口内已有 2 个事件，NVDA 再跌到 $119.62（−29%）即判 Yes；解释 A 下还需要 E6 的新穿越（例如 AVGO 跌到 $240.79）。
- **p_model 对 20 日波动缩放极其敏感**：近 20 日波动是 3 年样本的 2–2.6 倍（包含 11-20 暴跌、11-23 反弹 +33%）。
  开启缩放时，vol_scale=1.0 下 A 为 16.6%、B 为 27.1%；关闭后分别只有 0.5%、1.5%。盘口 Yes 约 9.6%。
  所以眼下的“edge”完全取决于波动率假设，不是稳健结论。
