import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ASH_COATED_OSMIUM = "ASH_COATED_OSMIUM"
INTARIAN_PEPPER_ROOT = "INTARIAN_PEPPER_ROOT"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Score a batch of official ROUND_2_TEST rerun artifacts.")
    parser.add_argument(
        "--logs-root",
        type=Path,
        default=root / "PERFORMANCE_LOGS" / "ROUND_2_TEST",
    )
    parser.add_argument("--ids", nargs="+", required=True, help="Run ids to score, e.g. 281138 293524 ...")
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "tasks" / "generated" / "official_batch_score.json",
    )
    return parser.parse_args()


def q1_like(values: List[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, len(ordered) // 4))]


def median(values: List[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


HASH_KEYS = {
    "candidate_code_hash",
    "expected_candidate_code_hash",
    "submitted_code_hash",
    "code_hash",
    "path_sha256",
    "sha256",
}
PATH_KEYS = {
    "candidate_path",
    "submitted_code_path",
    "code_path",
    "source_path",
    "path",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_final_newline_sha256(path: Path) -> str:
    raw = path.read_bytes()
    normalized = raw.rstrip(b"\r\n") + b"\n"
    return hashlib.sha256(normalized).hexdigest()


def canonical_python_source_sha256(path: Path) -> str:
    source = path.read_text(encoding="utf-8-sig")
    return hashlib.sha256("\n".join(source.splitlines()).encode("utf-8")).hexdigest()


def find_identity_fields(value: Any, prefix: str = "") -> Dict[str, str]:
    found: Dict[str, str] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            if lowered in HASH_KEYS and isinstance(item, str) and re.fullmatch(r"[0-9a-fA-F]{32,64}", item.strip()):
                found.setdefault("candidate_code_hash", item.strip().lower())
                found.setdefault("source_field", child_prefix)
            elif lowered in PATH_KEYS and isinstance(item, str) and item.strip().endswith(".py"):
                found.setdefault("candidate_path", item.strip())
                found.setdefault("source_field", child_prefix)
            nested = find_identity_fields(item, child_prefix)
            found.update({key: val for key, val in nested.items() if key not in found})
    elif isinstance(value, list):
        for index, item in enumerate(value[:2000]):
            nested = find_identity_fields(item, f"{prefix}[{index}]")
            found.update({key: val for key, val in nested.items() if key not in found})
    return found


def parse_identity_from_text(text: str) -> Dict[str, str]:
    found: Dict[str, str] = {}
    hash_match = re.search(
        r"(?i)(candidate_code_hash|submitted_code_hash|code_hash|path_sha256|sha256)\s*[:=]\s*([0-9a-f]{32,64})",
        text,
    )
    if hash_match:
        found["candidate_code_hash"] = hash_match.group(2).lower()
        found["source_field"] = hash_match.group(1)
    path_match = re.search(
        r"(?i)(candidate_path|submitted_code_path|code_path|source_path)\s*[:=]\s*([^\s,;]+\.py)",
        text,
    )
    if path_match:
        found["candidate_path"] = path_match.group(2)
        found.setdefault("source_field", path_match.group(1))
    return found


def infer_run_identity(path: Path, data: Dict[str, Any]) -> Dict[str, Any]:
    identity = find_identity_fields(data)
    log_path = path.with_suffix(".log")
    if log_path.exists():
        try:
            log_data = json.loads(log_path.read_text())
            log_identity = find_identity_fields(log_data)
            identity.update({key: val for key, val in log_identity.items() if key not in identity})
            if not identity.get("candidate_code_hash") or not identity.get("candidate_path"):
                for row in log_data.get("logs", [])[:2000] if isinstance(log_data.get("logs"), list) else []:
                    text_identity = parse_identity_from_text(
                        f"{row.get('sandboxLog', '')}\n{row.get('lambdaLog', '')}" if isinstance(row, dict) else str(row)
                    )
                    identity.update({key: val for key, val in text_identity.items() if key not in identity})
                    if identity.get("candidate_code_hash") and identity.get("candidate_path"):
                        break
        except json.JSONDecodeError:
            try:
                text_identity = parse_identity_from_text(log_path.read_text(errors="ignore"))
            except OSError:
                text_identity = {}
            identity.update({key: val for key, val in text_identity.items() if key not in identity})
        except OSError:
            pass
    sidecar_py = path.with_suffix(".py")
    if sidecar_py.exists():
        identity.setdefault("sidecar_code_hash", sha256_file(sidecar_py))
        identity.setdefault("sidecar_normalized_final_newline_sha256", normalized_final_newline_sha256(sidecar_py))
        try:
            identity.setdefault("sidecar_canonical_source_sha256", canonical_python_source_sha256(sidecar_py))
        except (OSError, UnicodeDecodeError):
            pass
        identity.setdefault("sidecar_code_path", str(sidecar_py))
        identity.setdefault("candidate_code_hash", identity["sidecar_code_hash"])
        identity.setdefault("candidate_path", str(sidecar_py))
        identity.setdefault("source_field", "sidecar_py")
    if identity.get("candidate_code_hash") or identity.get("candidate_path"):
        identity["identity_source"] = identity.get("source_field", "official_artifact")
    return identity


def present(value: object) -> bool:
    return value not in ("", None)


def time_bucket(timestamp: int) -> str:
    progress = timestamp / 100000.0
    if progress < 0.33:
        return "early"
    if progress < 0.75:
        return "mid"
    return "late"


def row_map_from_activities(text: str) -> Dict[Tuple[str, int], Dict[str, str]]:
    rows: Dict[Tuple[str, int], Dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO(text), delimiter=";"):
        if row.get("product") and row.get("timestamp"):
            rows[(row["product"], int(row["timestamp"]))] = row
    return rows


def best_bid_ask(row: Dict[str, str]) -> Tuple[Optional[float], Optional[float]]:
    bid = float(row["bid_price_1"]) if present(row.get("bid_price_1")) else None
    ask = float(row["ask_price_1"]) if present(row.get("ask_price_1")) else None
    return bid, ask


def fill_relation(side: str, price: float, row: Optional[Dict[str, str]]) -> str:
    if row is None:
        return "unknown_snapshot"
    bid, ask = best_bid_ask(row)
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


def official_fill_reconciliation(data: Dict[str, Any]) -> Dict[str, Any]:
    row_map = row_map_from_activities(str(data.get("activitiesLog") or ""))
    by_key: Dict[str, Dict[str, float]] = {}
    by_product: Dict[str, Dict[str, float]] = {}
    actual_qty = 0
    actual_count = 0
    hidden_4000_qty = 0
    paired_4500_qty = 0
    for trade in data.get("tradeHistory") or []:
        buyer = trade.get("buyer")
        seller = trade.get("seller")
        if buyer != "SUBMISSION" and seller != "SUBMISSION":
            continue
        product = str(trade.get("symbol") or "")
        timestamp = int(float(trade.get("timestamp") or 0))
        price = float(trade.get("price") or 0.0)
        qty = int(abs(float(trade.get("quantity") or 0)))
        side = "buy" if buyer == "SUBMISSION" else "sell"
        counterparty = str(seller if side == "buy" else buyer)
        relation = fill_relation(side, price, row_map.get((product, timestamp)))
        key = "|".join((product, side, relation, counterparty.replace(" ", ""), time_bucket(timestamp)))
        bucket = by_key.setdefault(key, {"fills": 0, "filled_qty": 0.0})
        bucket["fills"] += 1
        bucket["filled_qty"] += qty
        product_bucket = by_product.setdefault(product, {"fills": 0, "filled_qty": 0.0})
        product_bucket["fills"] += 1
        product_bucket["filled_qty"] += qty
        actual_count += 1
        actual_qty += qty
        if product == "VEV_4000" and counterparty == "Mark 38":
            hidden_4000_qty += qty
        if product == "VEV_4500" and counterparty == "Mark 38":
            paired_4500_qty += qty
    submitted_available = bool(data.get("logs"))
    return {
        "actual_fill_count": actual_count,
        "actual_fill_qty": actual_qty,
        "actual_by_product": by_product,
        "actual_by_product_side_relation_counterparty_time": dict(sorted(by_key.items())),
        "hidden_4500_common_qty_ratio": (paired_4500_qty / hidden_4000_qty) if hidden_4000_qty else 0.0,
        "submitted_order_source": "logs" if submitted_available else "unavailable_in_official_payload",
        "submitted_order_reconciliation": {
            "status": "needs_lambda_order_log" if not submitted_available else "source_present_unparsed",
            "actual_fill_qty_unmatched_without_submitted_orders": 0 if submitted_available else actual_qty,
        },
    }


def load_scoring_payload(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text())
    log_path = path.with_suffix(".log")
    if log_path.exists():
        try:
            log_data = json.loads(log_path.read_text())
        except json.JSONDecodeError:
            log_data = {}
        for key in ("tradeHistory", "logs"):
            if not data.get(key) and log_data.get(key):
                data[key] = log_data[key]
    return data


def score_run(path: Path) -> Dict:
    data = load_scoring_payload(path)
    profit = float(data["profit"])

    graph_rows = list(csv.DictReader(io.StringIO(data["graphLog"]), delimiter=";"))
    pnl_path = [float(row["value"]) for row in graph_rows]
    peak = pnl_path[0] if pnl_path else 0.0
    max_drawdown = 0.0
    max_drawdown_end_index = 0
    for index, value in enumerate(pnl_path):
        peak = max(peak, value)
        drawdown = peak - value
        if drawdown > max_drawdown:
            max_drawdown = drawdown
            max_drawdown_end_index = index

    product_pnl: Dict[str, float] = {}
    product_paths: Dict[str, List[float]] = {}
    for row in csv.DictReader(io.StringIO(data["activitiesLog"]), delimiter=";"):
        product = row["product"]
        value = float(row["profit_and_loss"])
        product_pnl[product] = value
        product_paths.setdefault(product, []).append(value)

    product_drawdown: Dict[str, float] = {}
    product_dd_end_value: Dict[str, float] = {}
    for product, values in product_paths.items():
        product_peak = values[0] if values else 0.0
        product_dd = 0.0
        for value in values:
            product_peak = max(product_peak, value)
            product_dd = max(product_dd, product_peak - value)
        product_drawdown[product] = product_dd
        if values:
            product_dd_end_value[product] = values[min(max_drawdown_end_index, len(values) - 1)]

    end_positions = {
        row["symbol"]: int(row["quantity"])
        for row in data.get("positions", [])
        if row["symbol"] != "XIRECS"
    }

    return {
        "id": path.stem,
        "profit": profit,
        "max_drawdown": max_drawdown,
        "pepper_pnl": product_pnl.get(INTARIAN_PEPPER_ROOT, 0.0),
        "osmium_pnl": product_pnl.get(ASH_COATED_OSMIUM, 0.0),
        "pepper_pos": end_positions.get(INTARIAN_PEPPER_ROOT, 0),
        "osmium_pos": end_positions.get(ASH_COATED_OSMIUM, 0),
        "product_pnl": product_pnl,
        "product_max_drawdown": product_drawdown,
        "product_pnl_at_total_max_drawdown": product_dd_end_value,
        "official_fill_reconciliation": official_fill_reconciliation(data),
        "candidate_identity": infer_run_identity(path, data),
    }


def main() -> None:
    args = parse_args()
    runs = [score_run(args.logs_root / f"{run_id}.json") for run_id in args.ids]

    profits = [run["profit"] for run in runs]
    drawdowns = [run["max_drawdown"] for run in runs]
    pepper = [run["pepper_pnl"] for run in runs]
    osmium = [run["osmium_pnl"] for run in runs]
    products = sorted({product for run in runs for product in run.get("product_pnl", {})})

    output = {
        "metadata": {
            "logs_root": str(args.logs_root),
            "ids": args.ids,
        },
        "runs": runs,
        "summary": {
            "median_profit": median(profits),
            "mean_profit": mean(profits),
            "q1_like_profit": q1_like(profits),
            "min_profit": min(profits),
            "median_max_drawdown": median(drawdowns),
            "mean_max_drawdown": mean(drawdowns),
            "mean_pepper_pnl": mean(pepper),
            "mean_osmium_pnl": mean(osmium),
            "negative_pepper_end_position_count": sum(run["pepper_pos"] < 0 for run in runs),
            "max_abs_osmium_end_position": max(abs(run["osmium_pos"]) for run in runs),
            "mean_product_pnl": {
                product: mean([run.get("product_pnl", {}).get(product, 0.0) for run in runs])
                for product in products
            },
            "max_product_drawdown": {
                product: max([run.get("product_max_drawdown", {}).get(product, 0.0) for run in runs], default=0.0)
                for product in products
            },
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote official batch score to {args.output}")


if __name__ == "__main__":
    main()
