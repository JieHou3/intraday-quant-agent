"""Offline triage only. No network, model training, trading or deployment."""
import argparse
import hashlib
import json
import math
import sqlite3
from datetime import date
from pathlib import Path

POLICY = json.loads(Path(__file__).with_name("policy.json").read_text(encoding="utf-8"))
TASKS = {
    "INCIDENT": ("暂停新增风险，转人工核查", "导出脱敏回报，逐笔核对持仓、保护单与风险预算，故障回放通过后人工解锁"),
    "INTEGRITY": ("隔离结果，修复因果或数据错误", "修复最小反例，同一版本重复回放，校验数据与账本守恒"),
    "SEALED": ("交独立评审，禁止自动调参", "仅登记封存编号，锁定结果和已用区间，禁止把明细送入训练"),
    "SIP_REPLAY": ("复现开发实验，校验历史 SIP", "按 05 核对旧证据，完成 D01 至 S07 后执行八组对照"),
    "FEED_CHECK": ("核对跨源差异", "冻结参数，用同一 SIP 执行参考对照 SIP 和 IEX 信号，不得自动切源"),
    "EXECUTION": ("复核执行磨损", "冻结信号，对比分时段决策价、送单价和实际成交价，重放漏单与延迟"),
    "COLLECT": ("积累可比样本", "版本和阈值不变，继续顺序采集，不按日强制增加交易"),
    "TAIL": ("定位回撤来源", "按日和入场状态分解最差路径，单独回放初始止损有效性"),
    "COST": ("检验交易成本敏感性", "固定方向和退出，仅对比预估毛优势覆盖压力成本的入场过滤"),
    "DRIFT": ("新建影子挑战者", "先排除行情和执行漂移，再以相同特征比较滚动训练与冻结版本"),
    "CALIBRATE": ("重校准概率", "保持候选和退出不变，仅在过去的折外预测上拟合校准器"),
    "CONCENTRATION": ("检查收益集中度", "保留极端日，比较移除最佳日、按周留一与不同市场状态"),
    "EDGE": ("检查交易机会质量", "按 05 拆分时段和结构，对本策略选择一项有证据的变化做配对回放"),
    "DAILY": ("检查日级稳定性", "分解亏损日、空仓日和盈利日的状态，冻结日历分母，检验一个状态过滤器"),
    "UNCERTAIN": ("增量证据不足", "冻结策略继续收样，禁止重复窥探保留集"),
    "REVIEW": ("提交独立人工复核", "仅提交证据包，逐项执行 02 和 03 的完整门槛，不自动升级"),
    "PARK": ("停止重复试验", "保留负结果，人工确认新机制或新增独立证据后再立项")
}


def require(ok, field):
    if not ok:
        raise ValueError(f"missing or invalid: {field}")


def classify(r):
    require(type(r) is dict, "input")
    for field in ("run_id", "revision", "source"):
        require(isinstance(r.get(field), str) and r[field].strip(), field)
    require(r.get("symbol") in POLICY["universe"], "symbol")
    mode = r.get("mode")
    require(mode in ("development", "sealed", "shadow", "paper", "live"), "mode")
    if mode == "sealed":
        require(set(r) == {"run_id", "revision", "source", "symbol", "mode"}, "sealed metadata only")
        return "SEALED"
    require(date.fromisoformat(r["start"]) <= date.fromisoformat(r["end"]), "period")
    c = r.get("checks", {})
    require(type(c) is dict, "checks")
    if c.get("risk_ok") is False or c.get("reconciled") is False:
        return "INCIDENT"
    if c.get("integrity_ok") is False:
        return "INTEGRITY"
    historical, realtime = POLICY["historical_feed"], POLICY["realtime_feed"]
    development = mode == "development"
    require(r.get("feed") in ((historical, realtime) if development else (realtime,)), "feed")
    if r.get("archived") is True:
        require(development and r["feed"] == historical, "archived")
        return "SIP_REPLAY"
    for name in ("risk_ok", "reconciled", "integrity_ok", "cost_gap", "drift", "calibration_bad"):
        require(type(c.get(name)) is bool, name)
    if c["cost_gap"]:
        return "EXECUTION"
    if development:
        for field in ("primary_bps", "stress_bps"):
            require(r.get(field) == POLICY["costs"][field], field)
    m = r["metrics"]
    require(type(m) is dict, "metrics")
    for k in ("days", "trades", "green_days"):
        require(type(m.get(k)) is int and m[k] >= 0, k)
    days = m["days"]
    require(m["green_days"] <= days <= (date.fromisoformat(r["end"]) - date.fromisoformat(r["start"])).days + 1, "days")
    p = POLICY["research"]
    minimum = POLICY["paper"] if mode in ("paper", "live") else p
    if days < minimum["min_days"] or m["trades"] < minimum["min_trades"]:
        return "COLLECT"
    for k in ("net", "pf", "payoff", "max_dd_fraction", "ex_best_day", "stress_net", "delayed_net", "paired_lower"):
        require(type(m.get(k)) in (int, float) and math.isfinite(m[k]), k)
    require(min(m["pf"], m["payoff"], m["max_dd_fraction"]) >= 0, "ratios")
    require((m["pf"] > 1) == (m["net"] > 0) and (m["pf"] < 1) == (m["net"] < 0), "pf vs net")
    if m["max_dd_fraction"] > p["max_drawdown_fraction"]:
        return "TAIL"
    if development:
        require(type(m.get("joint_net")) in (int, float) and math.isfinite(m["joint_net"]), "joint_net")
    if m["net"] > 0 and min(m["stress_net"], m["delayed_net"], m["joint_net"] if development else m["net"]) <= 0:
        return "COST"
    if c["drift"]:
        return "DRIFT"
    if c["calibration_bad"]:
        return "CALIBRATE"
    if m["net"] > 0 and m["ex_best_day"] <= 0:
        return "CONCENTRATION"
    if m["pf"] < p["min_pf"] or m["payoff"] < p["min_payoff"]:
        return "EDGE"
    if m["green_days"] / days < p["min_green_day_fraction"]:
        return "DAILY"
    if m["paired_lower"] <= 0:
        return "UNCERTAIN"
    if development and r["feed"] == historical and c.get("paired_feed_ok") is not True:
        return "FEED_CHECK"
    return "REVIEW"


def plan(record, db=None):
    code = classify(record)
    run = record["run_id"]
    digest = hashlib.sha256(json.dumps([POLICY, record], sort_keys=True, allow_nan=False).encode()).hexdigest()
    if db is not None:
        db.execute("CREATE TABLE IF NOT EXISTS reviews (run TEXT PRIMARY KEY, digest TEXT, symbol TEXT, mode TEXT, revision TEXT, diagnosis TEXT, result TEXT)")
        existing = db.execute("SELECT digest, result FROM reviews WHERE run=?", (run,)).fetchone()
        if existing:
            require(existing[0] == digest, "run_id reused with different evidence or policy")
            return json.loads(existing[1])
    action = code
    if db is not None and record["mode"] == "development" and code in {
        "TAIL", "COST", "DRIFT", "CALIBRATE", "CONCENTRATION", "EDGE", "DAILY"
    }:
        rows = db.execute("SELECT DISTINCT revision FROM reviews WHERE symbol=? AND mode=? AND diagnosis=?",
                          (record["symbol"], record["mode"], code))
        versions = {row[0] for row in rows} | {record["revision"]}
        if len(versions) >= POLICY["research"]["max_attempts_per_diagnosis"]:
            action = "PARK"
    goal, acceptance = TASKS[action]
    result = dict(run_id=run, symbol=record["symbol"], mode=record["mode"], policy=POLICY["version"],
                  evidence_hash=digest, diagnosis=code, action=action, goal=goal,
                  next_check=acceptance, order_authorized=False, deployment_authorized=False)
    if db is not None:
        db.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?)",
                   (run, digest, record["symbol"], record["mode"], record["revision"], code, json.dumps(result)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--ledger", type=Path, help="optional local SQLite review journal")
    args = parser.parse_args()
    db = None
    try:
        record = json.loads(args.record.read_text(encoding="utf-8-sig"))
        if args.ledger:
            db = sqlite3.connect(args.ledger)
            db.execute("BEGIN IMMEDIATE")
        result = plan(record, db)
        if db:
            db.commit()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, TypeError, OverflowError, sqlite3.Error) as exc:
        parser.error(f"BLOCKED: {exc}")
    finally:
        if db:
            db.close()


if __name__ == "__main__":
    main()
