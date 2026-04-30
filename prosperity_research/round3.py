from __future__ import annotations

import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


ROUND3_PRODUCTS = (
    "HYDROGEL_PACK",
    "VELVETFRUIT_EXTRACT",
    "VEV_4000",
    "VEV_4500",
    "VEV_5000",
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
    "VEV_6000",
    "VEV_6500",
)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _csv_rows(blob: str) -> List[Dict[str, str]]:
    if not blob:
        return []
    return list(csv.DictReader(io.StringIO(blob), delimiter=";"))


def _graph_points(blob: str) -> List[Dict[str, float]]:
    rows = _csv_rows(blob)
    points: List[Dict[str, float]] = []
    for row in rows:
        if "timestamp" not in row or "value" not in row:
            continue
        points.append({"timestamp": _as_int(row["timestamp"]), "value": _as_float(row["value"])})
    return points


def summarize_graph(points: List[Dict[str, float]]) -> Dict[str, Any]:
    if not points:
        return {
            "final_value": 0.0,
            "max_drawdown": 0.0,
            "drawdown_peak_timestamp": None,
            "drawdown_trough_timestamp": None,
            "sharpe_proxy": 0.0,
            "sortino_proxy": 0.0,
        }
    peak = float(points[0]["value"])
    peak_timestamp = int(points[0]["timestamp"])
    max_drawdown = 0.0
    drawdown_peak_timestamp = peak_timestamp
    drawdown_trough_timestamp = peak_timestamp
    values = [float(point["value"]) for point in points]
    for point in points:
        value = float(point["value"])
        timestamp = int(point["timestamp"])
        if value > peak:
            peak = value
            peak_timestamp = timestamp
        drawdown = peak - value
        if drawdown > max_drawdown:
            max_drawdown = drawdown
            drawdown_peak_timestamp = peak_timestamp
            drawdown_trough_timestamp = timestamp

    returns = [values[index] - values[index - 1] for index in range(1, len(values))]
    if returns:
        mean_return = sum(returns) / len(returns)
        variance = sum((value - mean_return) ** 2 for value in returns) / max(1, len(returns) - 1)
        downside_values = [value for value in returns if value < 0.0]
        downside = math.sqrt(sum(value * value for value in downside_values) / len(downside_values)) if downside_values else 0.0
        stdev = math.sqrt(variance)
    else:
        mean_return = stdev = downside = 0.0

    return {
        "final_value": values[-1],
        "max_drawdown": max_drawdown,
        "drawdown_peak_timestamp": drawdown_peak_timestamp,
        "drawdown_trough_timestamp": drawdown_trough_timestamp,
        "sharpe_proxy": mean_return / stdev if stdev > 0.0 else 0.0,
        "sortino_proxy": mean_return / downside if downside > 0.0 else 0.0,
    }


def _activity_by_timestamp(rows: Iterable[Dict[str, str]]) -> Dict[int, Dict[str, Dict[str, str]]]:
    grouped: Dict[int, Dict[str, Dict[str, str]]] = defaultdict(dict)
    for row in rows:
        grouped[_as_int(row.get("timestamp"))][str(row.get("product") or "")] = row
    return dict(grouped)


def _product_pnl_at(grouped: Dict[int, Dict[str, Dict[str, str]]], timestamp: Optional[int]) -> Dict[str, float]:
    if timestamp is None or timestamp not in grouped:
        return {}
    return {
        product: _as_float(row.get("profit_and_loss"))
        for product, row in grouped[timestamp].items()
        if product
    }


def _own_fills(log_payload: Dict[str, Any]) -> Dict[str, Any]:
    fills: List[Dict[str, Any]] = []
    position: Dict[str, int] = defaultdict(int)
    by_product: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"fill_count": 0, "buy_qty": 0, "sell_qty": 0, "net_qty": 0})
    for trade in log_payload.get("tradeHistory") or []:
        buyer = str(trade.get("buyer") or "")
        seller = str(trade.get("seller") or "")
        if buyer != "SUBMISSION" and seller != "SUBMISSION":
            continue
        symbol = str(trade.get("symbol") or "")
        quantity = abs(_as_int(trade.get("quantity")))
        price = _as_float(trade.get("price"))
        side = "BUY" if buyer == "SUBMISSION" else "SELL"
        if side == "BUY":
            position[symbol] += quantity
            by_product[symbol]["buy_qty"] += quantity
            by_product[symbol]["net_qty"] += quantity
        else:
            position[symbol] -= quantity
            by_product[symbol]["sell_qty"] += quantity
            by_product[symbol]["net_qty"] -= quantity
        by_product[symbol]["fill_count"] += 1
        fills.append(
            {
                "timestamp": _as_int(trade.get("timestamp")),
                "symbol": symbol,
                "side": side,
                "price": price,
                "quantity": quantity,
                "position_after": dict(position),
            }
        )
    return {
        "fills": fills,
        "fill_count": len(fills),
        "by_product": dict(sorted(by_product.items())),
        "final_position_from_fills": dict(sorted(position.items())),
    }


def summarize_round3_official_run(logs_root: Path, run_id: str) -> Dict[str, Any]:
    public_path = logs_root / f"{run_id}.json"
    log_path = logs_root / f"{run_id}.log"
    sidecar_path = logs_root / f"{run_id}.py"
    if not public_path.exists():
        raise FileNotFoundError(f"Missing Round 3 official json: {public_path}")
    public_payload = json.loads(public_path.read_text())
    log_payload = json.loads(log_path.read_text()) if log_path.exists() else {}

    activity_rows = _csv_rows(str(public_payload.get("activitiesLog") or log_payload.get("activitiesLog") or ""))
    activity = _activity_by_timestamp(activity_rows)
    graph = _graph_points(str(public_payload.get("graphLog") or ""))
    graph_summary = summarize_graph(graph)
    peak_ts = graph_summary.get("drawdown_peak_timestamp")
    trough_ts = graph_summary.get("drawdown_trough_timestamp")
    peak_product_pnl = _product_pnl_at(activity, int(peak_ts) if peak_ts is not None else None)
    trough_product_pnl = _product_pnl_at(activity, int(trough_ts) if trough_ts is not None else None)
    final_ts = max(activity) if activity else None
    final_product_pnl = _product_pnl_at(activity, final_ts)
    cliff_attribution = {
        product: trough_product_pnl.get(product, 0.0) - peak_product_pnl.get(product, 0.0)
        for product in sorted(set(peak_product_pnl) | set(trough_product_pnl))
    }
    fill_summary = _own_fills(log_payload)
    return {
        "run_id": str(run_id),
        "status": public_payload.get("status"),
        "profit": _as_float(public_payload.get("profit")),
        "graph": graph_summary,
        "final_timestamp": final_ts,
        "final_product_pnl": final_product_pnl,
        "cliff_attribution": dict(sorted(cliff_attribution.items(), key=lambda item: abs(item[1]), reverse=True)),
        "own_fills": fill_summary,
        "positions": public_payload.get("positions", []),
        "paths": {
            "json": str(public_path),
            "log": str(log_path) if log_path.exists() else None,
            "sidecar": str(sidecar_path) if sidecar_path.exists() else None,
        },
    }


def list_round3_run_ids(logs_root: Path) -> List[str]:
    return sorted(path.stem for path in logs_root.glob("*.json") if path.stem.isdigit())


def summarize_round3_official_logs(logs_root: Path, run_ids: Optional[List[str]] = None, latest: Optional[int] = None) -> Dict[str, Any]:
    ids = list(run_ids or [])
    if not ids:
        ids = list_round3_run_ids(logs_root)
        if latest is not None:
            ids = ids[-max(1, int(latest)) :]
    runs = [summarize_round3_official_run(logs_root, run_id) for run_id in ids]
    best_profit = max((run["profit"] for run in runs), default=0.0)
    best_drawdown = min((run["graph"]["max_drawdown"] for run in runs), default=0.0)
    latest_run = runs[-1] if runs else None
    return {
        "logs_root": str(logs_root),
        "run_count": len(runs),
        "run_ids": ids,
        "latest_run_id": latest_run.get("run_id") if latest_run else None,
        "best_profit": best_profit,
        "best_max_drawdown": best_drawdown,
        "runs": runs,
    }


def summarize_round3_data(round_root: Path) -> Dict[str, Any]:
    price_files = sorted(round_root.glob("prices_round_3_day_*.csv"))
    trade_files = sorted(round_root.glob("trades_round_3_day_*.csv"))
    days: List[Dict[str, Any]] = []
    product_ranges: Dict[str, Dict[str, Any]] = {}
    for price_path in price_files:
        rows = []
        with price_path.open() as handle:
            rows = list(csv.DictReader(handle, delimiter=";"))
        by_product: Dict[str, List[float]] = defaultdict(list)
        timestamps = set()
        for row in rows:
            product = str(row.get("product") or "")
            timestamps.add(_as_int(row.get("timestamp")))
            by_product[product].append(_as_float(row.get("mid_price")))
        day_products = {}
        for product, mids in sorted(by_product.items()):
            if not mids:
                continue
            day_products[product] = {
                "start_mid": mids[0],
                "end_mid": mids[-1],
                "min_mid": min(mids),
                "max_mid": max(mids),
                "range": max(mids) - min(mids),
                "close_to_open": mids[-1] - mids[0],
            }
            entry = product_ranges.setdefault(product, {"min_mid": mids[0], "max_mid": mids[0], "max_abs_day_move": 0.0})
            entry["min_mid"] = min(entry["min_mid"], min(mids))
            entry["max_mid"] = max(entry["max_mid"], max(mids))
            entry["max_abs_day_move"] = max(entry["max_abs_day_move"], abs(mids[-1] - mids[0]))
        days.append(
            {
                "file": str(price_path),
                "day": price_path.stem.rsplit("_", 1)[-1],
                "row_count": len(rows),
                "timestamp_count": len(timestamps),
                "products": day_products,
            }
        )

    trade_summaries = []
    for trade_path in trade_files:
        with trade_path.open() as handle:
            rows = list(csv.DictReader(handle, delimiter=";"))
        counts: Dict[str, int] = defaultdict(int)
        qty: Dict[str, int] = defaultdict(int)
        for row in rows:
            symbol = str(row.get("symbol") or "")
            counts[symbol] += 1
            qty[symbol] += abs(_as_int(row.get("quantity")))
        trade_summaries.append(
            {
                "file": str(trade_path),
                "day": trade_path.stem.rsplit("_", 1)[-1],
                "trade_count": len(rows),
                "by_product": {
                    product: {"trade_count": counts[product], "quantity": qty[product]}
                    for product in sorted(counts)
                },
            }
        )

    return {
        "round_root": str(round_root),
        "price_file_count": len(price_files),
        "trade_file_count": len(trade_files),
        "days": days,
        "trade_summaries": trade_summaries,
        "product_ranges": dict(sorted(product_ranges.items())),
    }


def catalog_round3_replay_artifacts(generated_root: Path, limit: int = 30) -> Dict[str, Any]:
    paths = sorted(
        [path for path in generated_root.glob("*round3*.json") if path.is_file()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[: max(1, int(limit))]
    artifacts: List[Dict[str, Any]] = []
    for path in paths:
        try:
            payload = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        aggregate = payload.get("aggregate") if isinstance(payload, dict) else None
        if not isinstance(aggregate, dict):
            continue
        artifacts.append(
            {
                "name": path.name,
                "path": str(path),
                "candidate": payload.get("candidate"),
                "variant": payload.get("variant"),
                "passive": payload.get("passive"),
                "queue_share": payload.get("queue_share"),
                "days": payload.get("days"),
                "aggregate": aggregate,
            }
        )
    return {"generated_root": str(generated_root), "artifact_count": len(artifacts), "artifacts": artifacts}


def round3_context(round_root: Path, logs_root: Path, generated_root: Path, latest: int = 5) -> Dict[str, Any]:
    official = summarize_round3_official_logs(logs_root, latest=latest)
    data = summarize_round3_data(round_root)
    replays = catalog_round3_replay_artifacts(generated_root, limit=latest * 4)
    latest_run = official["runs"][-1] if official["runs"] else {}
    max_drawdown = latest_run.get("graph", {}).get("max_drawdown", 0.0) if latest_run else 0.0
    recommendations = []
    if max_drawdown > 60.0:
        recommendations.append("Kill deep-call inventory before cliff; drawdown still above robust threshold.")
    elif max_drawdown > 40.0:
        recommendations.append("Drawdown controlled; prioritize profit recovery without increasing deep-call cliff exposure.")
    if latest_run:
        cliff = latest_run.get("cliff_attribution", {})
        worst = next(iter(cliff.items()), None) if isinstance(cliff, dict) else None
        if worst:
            recommendations.append(f"Worst latest cliff leg: {worst[0]} {worst[1]:.3f}; validate any idea against this path.")
    recommendations.append("Use q10/q25/q50 passive replay plus latest-official projection; local passive fills remain optimistic.")
    return {
        "round": "ROUND_3",
        "data": data,
        "official": official,
        "replay_artifacts": replays,
        "recommendations": recommendations,
    }
