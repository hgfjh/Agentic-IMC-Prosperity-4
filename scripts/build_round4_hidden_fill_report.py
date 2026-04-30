import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IDS = ("488054", "488635", "493158", "493874", "494489", "498230")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer Round 4 VEV_4000/VEV_4500 hidden-pair fill calibration.")
    parser.add_argument("--logs-root", type=Path, default=ROOT / "PERFORMANCE_LOGS" / "ROUND_4_TEST")
    parser.add_argument("--ids", nargs="+", default=list(DEFAULT_IDS))
    parser.add_argument("--output", type=Path, default=ROOT / "tasks" / "generated" / "round4_hidden_fill_report.json")
    return parser.parse_args()


def load_payload(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text())
    log_path = path.with_suffix(".log")
    if log_path.exists():
        log_payload = json.loads(log_path.read_text())
        for key in ("tradeHistory", "logs"):
            if not payload.get(key) and log_payload.get(key):
                payload[key] = log_payload[key]
    return payload


def fill_side(trade: Dict[str, Any]) -> str:
    if trade.get("buyer") == "SUBMISSION":
        return "buy"
    if trade.get("seller") == "SUBMISSION":
        return "sell"
    return ""


def counterparty(trade: Dict[str, Any], side: str) -> str:
    return str(trade.get("seller") if side == "buy" else trade.get("buyer"))


def relation(side: str, price: float, row: Dict[str, str]) -> str:
    bid = float(row["bid_price_1"]) if row.get("bid_price_1") not in ("", None) else None
    ask = float(row["ask_price_1"]) if row.get("ask_price_1") not in ("", None) else None
    if side == "buy":
        if ask is not None and price >= ask:
            return "marketable"
        if bid is not None and price == bid:
            return "touch"
        if bid is not None and ask is not None and bid < price < ask:
            return "inside"
        return "away"
    if bid is not None and price <= bid:
        return "marketable"
    if ask is not None and price == ask:
        return "touch"
    if bid is not None and ask is not None and bid < price < ask:
        return "inside"
    return "away"


def activities_rows(payload: Dict[str, Any]) -> Dict[Tuple[str, int], Dict[str, str]]:
    rows: Dict[Tuple[str, int], Dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO(str(payload.get("activitiesLog") or "")), delimiter=";"):
        if row.get("product") and row.get("timestamp"):
            rows[(row["product"], int(float(row["timestamp"])))] = row
    return rows


def empty_stats() -> Dict[str, Any]:
    return {
        "source_4000_event_count": 0,
        "target_4500_event_count": 0,
        "paired_event_count": 0,
        "source_4000_qty": 0,
        "target_4500_qty": 0,
        "same_side_matched_qty": 0,
        "target_without_source_events": [],
        "source_without_target_events": [],
        "target_relation_counts": {},
        "public_same_timestamp_mark38_count": 0,
    }


def summarize_payload(run_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    rows = activities_rows(payload)
    deep_by_key: Dict[Tuple[int, str], Dict[str, int]] = defaultdict(lambda: {"VEV_4000": 0, "VEV_4500": 0})
    target_relation_counts: Dict[str, int] = defaultdict(int)
    public_mark38_same_ts = set()
    target_ts_side = set()
    for trade in payload.get("tradeHistory") or []:
        timestamp = int(float(trade.get("timestamp") or 0))
        product = str(trade.get("symbol") or "")
        if trade.get("buyer") != "SUBMISSION" and trade.get("seller") != "SUBMISSION":
            if product in ("VEV_4000", "VEV_4500") and "Mark 38" in (trade.get("buyer"), trade.get("seller")):
                public_mark38_same_ts.add((timestamp, product))
            continue
        side = fill_side(trade)
        if not side or product not in ("VEV_4000", "VEV_4500") or counterparty(trade, side) != "Mark 38":
            continue
        qty = int(abs(float(trade.get("quantity") or 0)))
        deep_by_key[(timestamp, side)][product] += qty
        if product == "VEV_4500":
            target_ts_side.add((timestamp, side))
            row = rows.get((product, timestamp))
            if row is not None:
                target_relation_counts[relation(side, float(trade.get("price") or 0.0), row)] += qty

    stats = empty_stats()
    stats["target_relation_counts"] = dict(sorted(target_relation_counts.items()))
    for (timestamp, side), qtys in sorted(deep_by_key.items()):
        q4000 = qtys["VEV_4000"]
        q4500 = qtys["VEV_4500"]
        if q4000 > 0:
            stats["source_4000_event_count"] += 1
            stats["source_4000_qty"] += q4000
        if q4500 > 0:
            stats["target_4500_event_count"] += 1
            stats["target_4500_qty"] += q4500
        if q4000 > 0 and q4500 > 0:
            stats["paired_event_count"] += 1
            stats["same_side_matched_qty"] += min(q4000, q4500)
        elif q4000 > 0:
            stats["source_without_target_events"].append({"timestamp": timestamp, "side": side, "vev_4000_qty": q4000})
        elif q4500 > 0:
            stats["target_without_source_events"].append({"timestamp": timestamp, "side": side, "vev_4500_qty": q4500})
    stats["public_same_timestamp_mark38_count"] = sum(1 for timestamp, _side in target_ts_side if (timestamp, "VEV_4500") in public_mark38_same_ts)
    stats["target_given_source_event_probability"] = (
        stats["paired_event_count"] / stats["source_4000_event_count"] if stats["source_4000_event_count"] else 0.0
    )
    stats["target_qty_per_source_qty"] = stats["target_4500_qty"] / stats["source_4000_qty"] if stats["source_4000_qty"] else 0.0
    return {"id": run_id, **stats}


def combine(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = empty_stats()
    for run in runs:
        for key in ("source_4000_event_count", "target_4500_event_count", "paired_event_count", "source_4000_qty", "target_4500_qty", "same_side_matched_qty", "public_same_timestamp_mark38_count"):
            total[key] += int(run.get(key, 0))
        total["target_without_source_events"].extend({"id": run["id"], **item} for item in run.get("target_without_source_events", []))
        total["source_without_target_events"].extend({"id": run["id"], **item} for item in run.get("source_without_target_events", []))
        for relation_key, count in run.get("target_relation_counts", {}).items():
            total["target_relation_counts"][relation_key] = total["target_relation_counts"].get(relation_key, 0) + int(count)
    total["target_relation_counts"] = dict(sorted(total["target_relation_counts"].items()))
    total["target_given_source_event_probability"] = total["paired_event_count"] / total["source_4000_event_count"] if total["source_4000_event_count"] else 0.0
    total["target_qty_per_source_qty"] = total["target_4500_qty"] / total["source_4000_qty"] if total["source_4000_qty"] else 0.0
    total["target_precision_same_timestamp_side"] = 1.0 if not total["target_without_source_events"] and total["target_4500_event_count"] else 0.0
    return total


def build_report(logs_root: Path, ids: List[str]) -> Dict[str, Any]:
    runs = [summarize_payload(run_id, load_payload(logs_root / f"{run_id}.json")) for run_id in ids]
    aggregate = combine(runs)
    return {
        "metadata": {"logs_root": str(logs_root), "ids": ids},
        "runs": runs,
        "aggregate": aggregate,
        "recommended_proxy": {
            "rule": "If Mark38 fills our VEV_4000 inside quote, same-timestamp same-side VEV_4500 inside quote is eligible for hidden/replacement fill.",
            "fill_probability": aggregate["target_given_source_event_probability"],
            "qty_ratio": aggregate["target_qty_per_source_qty"],
            "precision_note": "Observed VEV_4500 Mark38 fills had same-timestamp same-side VEV_4000 Mark38 source in selected logs.",
            "uncertainty": "Submitted-order logs are incomplete; source/target eligibility cannot be proven for quotes that did not rest at the target price.",
        },
        "unknowns": [
            "exact exchange hidden/replacement matching rule",
            "queue priority and cancellation interaction for hidden replacement",
            "whether fills require simultaneously resting VEV_4000 and VEV_4500 quotes or only price-compatible order intent",
        ],
    }


def main() -> None:
    args = parse_args()
    report = build_report(args.logs_root, list(args.ids))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report["recommended_proxy"], sort_keys=True))


if __name__ == "__main__":
    main()
