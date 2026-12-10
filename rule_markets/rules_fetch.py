"""模块 1：规则提取与校验。

用法：
  python -m rule_markets.rules_fetch --probe rules/ai-bubble-burst-in-2026.yaml      # 打印 Gamma 原始 JSON
  python -m rule_markets.rules_fetch --print-hash rules/ai-bubble-burst-in-2026.yaml # 打印当前原文与哈希
  python -m rule_markets.rules_fetch rules/ai-bubble-burst-in-2026.yaml              # 拉取、比对、落库

之后所有计算只读 YAML；每次运行重新拉规则原文比对 sha256，不一致就报警并停止出信号。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

from . import store
from .sources import polymarket

KNOWN_KINDS = {"drawdown_from_ath", "discrete_manual", "streak_below"}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_rules(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        rules = yaml.safe_load(f)
    validate_rules(rules)
    return rules


def validate_rules(rules: dict) -> None:
    for key in ("market_slug", "resolution_deadline", "rule_text_sha256", "combinator", "events", "ambiguities"):
        if key not in rules:
            raise ValueError(f"规则 YAML 缺少字段 {key}")
    if not rules["ambiguities"]:
        raise ValueError("ambiguities 必填")
    comb = rules["combinator"]
    if comb.get("type") != "k_of_n" or int(comb["k"]) < 1 or int(comb["window_days"]) < 1:
        raise ValueError(f"不支持的 combinator: {comb}")
    ids = set()
    for ev in rules["events"]:
        if ev["kind"] not in KNOWN_KINDS:
            raise ValueError(f"未知事件类型 {ev['kind']}")
        if ev["id"] in ids:
            raise ValueError(f"事件 id 重复 {ev['id']}")
        ids.add(ev["id"])
        if ev["kind"] == "drawdown_from_ath" and not (0 <= float(ev["threshold"]) < 1):
            raise ValueError(f"{ev['id']} threshold 应在 [0,1)")
    if isinstance(rules["resolution_deadline"], str):
        rules["resolution_deadline"] = date.fromisoformat(rules["resolution_deadline"])
    if isinstance(rules.get("observation_start"), str):
        rules["observation_start"] = date.fromisoformat(rules["observation_start"])


@dataclass
class RuleCheck:
    ok: bool
    market: polymarket.MarketInfo
    sha_market: str
    sha_event: str
    messages: list[str]


def check_rules(rules: dict, persist: bool = True) -> RuleCheck:
    pm = rules["polymarket"]
    market = polymarket.load_market(pm["event_slug"], pm["gamma_market_slug"])
    sha_m, sha_e = sha256(market.rule_text), sha256(market.event_rule_text)
    msgs: list[str] = []
    ok = True
    if sha_m != rules["rule_text_sha256"]:
        ok = False
        msgs.append(f"⚠ 规则原文哈希变化！YAML={rules['rule_text_sha256'][:12]}… 现在={sha_m[:12]}… —— 停止出信号，请人工复核")
    exp_e = rules.get("event_text_sha256")
    if exp_e and sha_e != exp_e:
        ok = False
        msgs.append(f"⚠ event 级说明哈希变化！YAML={exp_e[:12]}… 现在={sha_e[:12]}… —— 停止出信号，请人工复核")
    elif not exp_e:
        msgs.append(f"提示：YAML 未设置 event_text_sha256（当前 {sha_e}），建议填入")
    if pm.get("condition_id") and market.condition_id != pm["condition_id"]:
        ok = False
        msgs.append(f"⚠ conditionId 不一致：YAML={pm['condition_id']} 现在={market.condition_id}")
    if not rules.get("reviewed", False):
        msgs.append("提示：YAML 标记为 reviewed: false（尚未人工审核），信号仅供参考")
    if persist:
        with store.connect() as con:
            store.insert(con, "rule_snapshots", {
                "market_slug": rules["market_slug"], "fetched_at": store.utcnow(),
                "rule_text": market.rule_text, "sha256": sha_m,
                "event_rule_text": market.event_rule_text, "event_sha256": sha_e,
                "matches_yaml": int(ok),
            })
    return RuleCheck(ok, market, sha_m, sha_e, msgs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yaml_path")
    ap.add_argument("--probe", action="store_true", help="打印 Gamma 原始 JSON（探测字段名）")
    ap.add_argument("--print-hash", action="store_true", help="打印规则原文与哈希")
    a = ap.parse_args(argv)
    with open(a.yaml_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    pm = raw["polymarket"]
    if a.probe:
        ev = polymarket.fetch_event(pm["event_slug"])
        print(json.dumps(ev, ensure_ascii=False, indent=2))
        return 0
    if a.print_hash:
        m = polymarket.load_market(pm["event_slug"], pm["gamma_market_slug"])
        print("=== market.description ===\n" + m.rule_text)
        print(f"\nrule_text_sha256:  {sha256(m.rule_text)}")
        print(f"event_text_sha256: {sha256(m.event_rule_text)}")
        print(f"conditionId: {m.condition_id}\nendDate: {m.end_date}\ntokens: {m.token_ids}\nfeeSchedule: {m.fee_schedule}")
        return 0
    rules = load_rules(a.yaml_path)
    chk = check_rules(rules)
    for msg in chk.messages:
        print(msg)
    print("规则校验通过" if chk.ok else "规则校验失败")
    return 0 if chk.ok else 2


if __name__ == "__main__":
    sys.exit(main())
