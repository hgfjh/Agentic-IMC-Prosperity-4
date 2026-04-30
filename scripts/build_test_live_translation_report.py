import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from statistics import mean, median
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
PERF = ROOT / "PERFORMANCE_LOGS"
PRODUCTS = ["INTARIAN_PEPPER_ROOT", "ASH_COATED_OSMIUM"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ROUND_1/ROUND_2 test-to-live translation report.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "test_live_translation_report.json",
    )
    return parser.parse_args()


def q1_like(values: List[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[max(0, min(len(ordered) - 1, len(ordered) // 4))]


def normalized_code(path: Path, round_name: str) -> str:
    text = path.read_text()
    if round_name == "ROUND_2":
        text = re.sub(r"ROUND_2_MARKET_ACCESS_BID\s*=\s*[-]?\d+", "ROUND_2_MARKET_ACCESS_BID = BID", text)
    return text.replace("\r\n", "\n").strip() + "\n"


def code_hash(path: Path, round_name: str) -> str:
    return hashlib.sha256(normalized_code(path, round_name).encode("utf-8")).hexdigest()


def present(value: str) -> bool:
    return value not in ("", None)


def spread_bucket(spread: float) -> str:
    if spread <= 8.0:
        return "tight"
    if spread <= 14.0:
        return "normal"
    return "wide"


def parse_log_json(path: Path) -> Dict:
    payload = json.loads(path.read_text())
    rows = list(csv.DictReader(io.StringIO(payload["activitiesLog"]), delimiter=";"))

    by_product: Dict[str, Dict] = {}
    total_curve: List[Tuple[int, float]] = []
    timestamp_totals: Dict[int, Dict[str, float]] = {}

    for product in PRODUCTS:
        product_rows = [row for row in rows if row["product"] == product]
        pnl_curve = [float(row["profit_and_loss"]) for row in product_rows]
        timestamps = [int(row["timestamp"]) for row in product_rows]
        mids = [float(row["mid_price"]) for row in product_rows]
        one_sided = 0
        spread_sum = 0.0
        bucket_counts = {"tight": 0, "normal": 0, "wide": 0}

        for row in product_rows:
            bid = row.get("bid_price_1")
            ask = row.get("ask_price_1")
            if present(bid) and present(ask):
                spread = float(ask) - float(bid)
                bucket_counts[spread_bucket(spread)] += 1
                spread_sum += spread
            else:
                one_sided += 1
                bucket_counts["tight"] += 1

        max_dd = 0.0
        peak = float("-inf")
        for value in pnl_curve:
            peak = max(peak, value)
            max_dd = max(max_dd, peak - value)

        by_product[product] = {
            "rows": len(product_rows),
            "first_timestamp": min(timestamps) if timestamps else 0,
            "last_timestamp": max(timestamps) if timestamps else 0,
            "final_pnl": pnl_curve[-1] if pnl_curve else 0.0,
            "max_drawdown": max_dd,
            "mid_start": mids[0] if mids else 0.0,
            "mid_end": mids[-1] if mids else 0.0,
            "mid_change": (mids[-1] - mids[0]) if mids else 0.0,
            "one_sided_rate": one_sided / len(product_rows) if product_rows else 0.0,
            "mean_spread_when_two_sided": spread_sum / max(1, len(product_rows) - one_sided),
            "spread_bucket_rates": {
                bucket: count / len(product_rows) if product_rows else 0.0
                for bucket, count in bucket_counts.items()
            },
        }

        for row in product_rows:
            ts = int(row["timestamp"])
            timestamp_totals.setdefault(ts, {})[product] = float(row["profit_and_loss"])

    for ts in sorted(timestamp_totals):
        total_curve.append((ts, sum(timestamp_totals[ts].get(product, 0.0) for product in PRODUCTS)))

    total_peak = float("-inf")
    total_dd = 0.0
    for _, value in total_curve:
        total_peak = max(total_peak, value)
        total_dd = max(total_dd, total_peak - value)

    block_pnls: List[float] = []
    prior_value = 0.0
    if total_curve:
        last_timestamp = total_curve[-1][0]
        block_end = 100000
        curve_index = 0
        while block_end <= last_timestamp + 100:
            while curve_index + 1 < len(total_curve) and total_curve[curve_index + 1][0] <= block_end:
                curve_index += 1
            current_value = total_curve[curve_index][1]
            block_pnls.append(current_value - prior_value)
            prior_value = current_value
            block_end += 100000

    final_total = total_curve[-1][1] if total_curve else 0.0
    first_block = block_pnls[0] if block_pnls else 0.0
    later_blocks = block_pnls[1:] if len(block_pnls) > 1 else []
    total_units = max(1.0, len(block_pnls))

    return {
        "file": str(path),
        "profit": float(payload["profit"]),
        "status": payload.get("status"),
        "positions": payload.get("positions", []),
        "product_summary": by_product,
        "total_summary": {
            "final_pnl": final_total,
            "max_drawdown": total_dd,
            "block_count": len(block_pnls),
            "block_pnls": block_pnls,
            "first_100k_pnl": first_block,
            "later_block_mean_pnl": mean(later_blocks) if later_blocks else 0.0,
            "per_100k_pnl": final_total / total_units,
            "drawdown_to_profit_ratio": total_dd / max(1.0, abs(final_total)),
        },
    }


def matched_test_family(round_name: str, live_py: Path, test_root: Path) -> List[Path]:
    live_hash = code_hash(live_py, round_name)
    return sorted(path for path in test_root.glob("*.py") if code_hash(path, round_name) == live_hash)


def family_summary(results: List[Dict]) -> Dict:
    profits = [result["profit"] for result in results]
    total_dd = [result["total_summary"]["max_drawdown"] for result in results]
    per_100k = [result["total_summary"]["per_100k_pnl"] for result in results]
    first_100k = [result["total_summary"]["first_100k_pnl"] for result in results]

    summary = {
        "count": len(results),
        "mean_profit": mean(profits) if profits else 0.0,
        "median_profit": median(profits) if profits else 0.0,
        "q1_profit": q1_like(profits),
        "min_profit": min(profits) if profits else 0.0,
        "mean_total_drawdown": mean(total_dd) if total_dd else 0.0,
        "mean_per_100k_pnl": mean(per_100k) if per_100k else 0.0,
        "median_per_100k_pnl": median(per_100k) if per_100k else 0.0,
        "mean_first_100k_pnl": mean(first_100k) if first_100k else 0.0,
        "product_summary": {},
    }
    for product in PRODUCTS:
        pnls = [result["product_summary"][product]["final_pnl"] for result in results]
        dds = [result["product_summary"][product]["max_drawdown"] for result in results]
        one_sided = [result["product_summary"][product]["one_sided_rate"] for result in results]
        mid_change = [result["product_summary"][product]["mid_change"] for result in results]
        spread = [result["product_summary"][product]["mean_spread_when_two_sided"] for result in results]
        summary["product_summary"][product] = {
            "mean_pnl": mean(pnls) if pnls else 0.0,
            "median_pnl": median(pnls) if pnls else 0.0,
            "mean_drawdown": mean(dds) if dds else 0.0,
            "mean_one_sided_rate": mean(one_sided) if one_sided else 0.0,
            "mean_mid_change": mean(mid_change) if mid_change else 0.0,
            "mean_two_sided_spread": mean(spread) if spread else 0.0,
        }
    return summary


def compare_live_to_family(live: Dict, family: Dict) -> Dict:
    compare = {
        "profit_delta_vs_family_mean": live["profit"] - family["mean_profit"],
        "profit_delta_vs_family_q1": live["profit"] - family["q1_profit"],
        "per_100k_delta_vs_family_mean": live["total_summary"]["per_100k_pnl"] - family["mean_per_100k_pnl"],
        "first_100k_delta_vs_family_mean": live["total_summary"]["first_100k_pnl"] - family["mean_first_100k_pnl"],
        "drawdown_delta_vs_family_mean": live["total_summary"]["max_drawdown"] - family["mean_total_drawdown"],
        "product_deltas": {},
    }
    for product in PRODUCTS:
        live_prod = live["product_summary"][product]
        family_prod = family["product_summary"][product]
        compare["product_deltas"][product] = {
            "pnl_delta_vs_mean": live_prod["final_pnl"] - family_prod["mean_pnl"],
            "drawdown_delta_vs_mean": live_prod["max_drawdown"] - family_prod["mean_drawdown"],
            "one_sided_rate_delta": live_prod["one_sided_rate"] - family_prod["mean_one_sided_rate"],
            "mid_change_delta": live_prod["mid_change"] - family_prod["mean_mid_change"],
            "spread_delta": live_prod["mean_spread_when_two_sided"] - family_prod["mean_two_sided_spread"],
        }
    return compare


def build_round_report(round_name: str, live_id: str) -> Dict:
    live_json = PERF / f"{round_name}_LIVE" / f"{live_id}.json"
    live_py = PERF / f"{round_name}_LIVE" / f"{live_id}.py"
    test_root = PERF / f"{round_name}_TEST"

    family_files = matched_test_family(round_name, live_py, test_root)
    family_jsons = [path.with_suffix(".json") for path in family_files if path.with_suffix(".json").exists()]
    family_results = [parse_log_json(path) for path in family_jsons]
    live_result = parse_log_json(live_json)

    return {
        "round": round_name,
        "live_id": live_id,
        "live_code_hash": code_hash(live_py, round_name),
        "matched_test_family_ids": [path.stem for path in family_files],
        "matched_test_family_count": len(family_files),
        "live_result": live_result,
        "test_family_summary": family_summary(family_results),
        "translation_vs_test_family": compare_live_to_family(live_result, family_summary(family_results)),
    }


def main() -> None:
    args = parse_args()
    round1 = build_round_report("ROUND_1", "271245")
    round2 = build_round_report("ROUND_2", "361678")

    output = {
        "metadata": {
            "rounds": ["ROUND_1", "ROUND_2"],
        },
        "round_reports": {
            "ROUND_1": round1,
            "ROUND_2": round2,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote test-live translation report to {args.output}")


if __name__ == "__main__":
    main()
