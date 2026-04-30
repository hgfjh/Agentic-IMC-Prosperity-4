import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import Observation, OrderDepth, TradingState
from replay_utils import (
    ASH_COATED_OSMIUM,
    INTARIAN_PEPPER_ROOT,
    PRODUCTS,
    apply_fills,
    apply_fills_to_lots_with_fragments,
    build_timeline,
    copy_depth,
    liquidate_positions,
    load_trader_class,
    simulate_immediate_fills,
    simulate_passive_fills,
    summarize_values,
)

OFFICIAL_PRODUCT_SCALE = {
    INTARIAN_PEPPER_ROOT: 3274.16875,
    ASH_COATED_OSMIUM: 1225.013671875,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare baseline vs challenger with masked-book proxy replay.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "293705.py",
    )
    parser.add_argument(
        "--challenger",
        type=Path,
        default=ROOT / "algorithm.py",
    )
    parser.add_argument("--prices-root", type=Path, default=ROOT / "ROUND_2")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "proxy_replay_compare.json",
    )
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--queue-share", type=float, default=0.50)
    parser.add_argument("--path-profile", type=str, default="iid")
    return parser.parse_args()


def record_fragment_stats(
    fill_stats: Dict[str, float],
    edge_stats: Dict[str, float],
    product: str,
    liquidity: str,
    fragments: List[Dict[str, object]],
    next_mid: float,
) -> None:
    for fragment in fragments:
        phase = str(fragment.get("fragment_type", "open"))
        signed_qty = int(fragment["signed_qty"])
        qty = abs(signed_qty)
        if qty <= 0:
            continue

        price = float(fragment["price"])
        entry_price = float(fragment.get("entry_price", price))
        markout_pnl = signed_qty * (next_mid - price)

        fill_stats[f"{product}_{phase}_{liquidity}_qty"] += qty
        fill_stats[f"{product}_{phase}_qty"] += qty
        edge_stats[f"{product}_{phase}_{liquidity}_markout_pnl"] += markout_pnl
        edge_stats[f"{product}_{phase}_markout_pnl"] += markout_pnl
        edge_stats[f"{product}_{liquidity}_markout_pnl"] += markout_pnl

        if phase == "close":
            realized_pnl = -signed_qty * (price - entry_price)
            edge_stats[f"{product}_{phase}_{liquidity}_realized_pnl"] += realized_pnl
            edge_stats[f"{product}_{phase}_realized_pnl"] += realized_pnl


def run_proxy_replay(
    trader_cls,
    timeline: List[Dict],
    queue_share: float,
) -> Dict:
    trader = trader_cls()
    trader_data = ""
    positions = {product: 0 for product in PRODUCTS}
    cash = {product: 0.0 for product in PRODUCTS}
    own_trades = {product: [] for product in PRODUCTS}
    pnl_path: List[float] = []
    fill_stats: Dict[str, float] = defaultdict(float)
    edge_stats: Dict[str, float] = defaultdict(float)
    lots_by_product = {product: [] for product in PRODUCTS}
    previous_item = None

    for index, current in enumerate(timeline):
        if current["reset"] and previous_item is not None:
            liquidation = liquidate_positions(positions, cash, previous_item["order_depths"], previous_item["mids"])
            for product in PRODUCTS:
                fill_stats[f"{product}_forced_exit_qty"] += liquidation.get(f"{product}_forced_exit_qty", 0.0)
                edge_stats[f"{product}_forced_exit_pnl"] += liquidation.get(f"{product}_forced_exit_pnl", 0.0)
                edge_stats[f"{product}_forced_exit_realized_pnl"] += liquidation.get(f"{product}_forced_exit_pnl", 0.0)
            lots_by_product = {product: [] for product in PRODUCTS}
            pnl_path.append(sum(cash.values()))
        if current["reset"]:
            trader_data = ""
            positions = {product: 0 for product in PRODUCTS}
            own_trades = {product: [] for product in PRODUCTS}
        timestamp = current["timestamp"]
        next_item = timeline[index + 1] if index + 1 < len(timeline) else None
        state = TradingState(
            traderData=trader_data,
            timestamp=timestamp,
            listings={},
            order_depths=current["order_depths"],
            own_trades=own_trades,
            market_trades=current["market_trades"],
            position=dict(positions),
            observations=Observation({}, {}),
        )
        orders_by_product, _, trader_data = trader.run(state)

        next_own_trades = {product: [] for product in PRODUCTS}
        origin_bucket_by_product = {}
        for product in PRODUCTS:
            depth = copy_depth(current["order_depths"].get(product, OrderDepth()))
            orders = orders_by_product.get(product, [])
            origin_bucket_by_product[product] = product
            fills, resting, taker_qty, passive_rest_qty = simulate_immediate_fills(product, orders, depth, timestamp)
            next_depth = next_item["order_depths"].get(product) if next_item else None
            next_trades = next_item["market_trades"].get(product, []) if next_item else []
            passive_fills, passive_fill_qty = simulate_passive_fills(
                product,
                resting,
                next_depth,
                next_trades,
                timestamp,
                next_item["timestamp"] if next_item else timestamp,
                queue_share,
            )
            all_fills = fills + passive_fills
            next_mid = (next_item["mids"].get(product) if next_item else current["mids"].get(product, 0.0)) or 0.0
            current_mid = current["mids"].get(product, 0.0)
            apply_fills(positions, cash, all_fills)
            taker_fragments = apply_fills_to_lots_with_fragments(lots_by_product, fills, origin_bucket_by_product)
            passive_fragments = apply_fills_to_lots_with_fragments(
                lots_by_product, passive_fills, origin_bucket_by_product
            )
            record_fragment_stats(fill_stats, edge_stats, product, "taker", taker_fragments, next_mid)
            record_fragment_stats(fill_stats, edge_stats, product, "passive", passive_fragments, next_mid)
            next_own_trades[product] = all_fills
            fill_stats[f"{product}_taker_qty"] += taker_qty
            fill_stats[f"{product}_passive_rest_qty"] += passive_rest_qty
            fill_stats[f"{product}_passive_fill_qty"] += passive_fill_qty
            fill_stats[f"{product}_fill_count"] += len(all_fills)
            edge_stats[f"{product}_inventory_carry_pnl"] += positions[product] * (next_mid - current_mid)

        own_trades = next_own_trades
        mark_item = next_item if next_item is not None else current
        total_pnl = sum(cash.values())
        for product in PRODUCTS:
            total_pnl += positions[product] * mark_item["mids"].get(product, 0.0)
        pnl_path.append(total_pnl)
        previous_item = current

    if previous_item is not None:
        liquidation = liquidate_positions(positions, cash, previous_item["order_depths"], previous_item["mids"])
        for product in PRODUCTS:
            fill_stats[f"{product}_forced_exit_qty"] += liquidation.get(f"{product}_forced_exit_qty", 0.0)
            edge_stats[f"{product}_forced_exit_pnl"] += liquidation.get(f"{product}_forced_exit_pnl", 0.0)
            edge_stats[f"{product}_forced_exit_realized_pnl"] += liquidation.get(f"{product}_forced_exit_pnl", 0.0)
        if pnl_path:
            pnl_path[-1] = sum(cash.values())
        else:
            pnl_path.append(sum(cash.values()))

    peak = pnl_path[0] if pnl_path else 0.0
    max_dd = 0.0
    for value in pnl_path:
        peak = max(peak, value)
        max_dd = max(max_dd, peak - value)

    final_product_pnl = {}
    last_mids = timeline[-1]["mids"] if timeline else {product: 0.0 for product in PRODUCTS}
    for product in PRODUCTS:
        final_product_pnl[product] = cash[product] + positions[product] * last_mids.get(product, 0.0)

    return {
        "final_total_pnl": pnl_path[-1] if pnl_path else 0.0,
        "max_drawdown": max_dd,
        "final_product_pnl": final_product_pnl,
        "end_positions": dict(positions),
        "fill_stats": dict(fill_stats),
        "edge_stats": dict(edge_stats),
    }


def calibrated_proxy_delta(product: str, delta: float) -> float:
    scale = OFFICIAL_PRODUCT_SCALE.get(product, 0.0)
    if scale <= 0.0 or delta == 0.0:
        return delta
    sign = 1.0 if delta > 0.0 else -1.0
    return sign * scale * math.log1p(abs(delta) / scale)


def main() -> None:
    args = parse_args()
    baseline_cls = load_trader_class(args.baseline, "baseline_proxy_mod")
    challenger_cls = load_trader_class(args.challenger, "challenger_proxy_mod")

    baseline_runs: List[Dict] = []
    challenger_runs: List[Dict] = []
    deltas: Dict[str, List[float]] = defaultdict(list)

    for seed in range(args.seeds):
        timeline = build_timeline(args.prices_root, args.mask_prob, seed, args.path_profile)
        baseline_result = run_proxy_replay(baseline_cls, timeline, args.queue_share)
        challenger_result = run_proxy_replay(challenger_cls, timeline, args.queue_share)
        baseline_runs.append({"seed": seed, **baseline_result})
        challenger_runs.append({"seed": seed, **challenger_result})

        deltas["total_pnl"].append(challenger_result["final_total_pnl"] - baseline_result["final_total_pnl"])
        deltas["max_drawdown"].append(challenger_result["max_drawdown"] - baseline_result["max_drawdown"])
        for product in PRODUCTS:
            deltas[f"{product}_pnl"].append(
                challenger_result["final_product_pnl"][product] - baseline_result["final_product_pnl"][product]
            )
            deltas[f"{product}_position"].append(
                challenger_result["end_positions"][product] - baseline_result["end_positions"][product]
            )
            deltas[f"{product}_passive_fill_qty"].append(
                challenger_result["fill_stats"].get(f"{product}_passive_fill_qty", 0.0)
                - baseline_result["fill_stats"].get(f"{product}_passive_fill_qty", 0.0)
            )
            deltas[f"{product}_taker_qty"].append(
                challenger_result["fill_stats"].get(f"{product}_taker_qty", 0.0)
                - baseline_result["fill_stats"].get(f"{product}_taker_qty", 0.0)
            )
            deltas[f"{product}_forced_exit_qty"].append(
                challenger_result["fill_stats"].get(f"{product}_forced_exit_qty", 0.0)
                - baseline_result["fill_stats"].get(f"{product}_forced_exit_qty", 0.0)
            )
            deltas[f"{product}_taker_markout_pnl"].append(
                challenger_result["edge_stats"].get(f"{product}_taker_markout_pnl", 0.0)
                - baseline_result["edge_stats"].get(f"{product}_taker_markout_pnl", 0.0)
            )
            deltas[f"{product}_passive_markout_pnl"].append(
                challenger_result["edge_stats"].get(f"{product}_passive_markout_pnl", 0.0)
                - baseline_result["edge_stats"].get(f"{product}_passive_markout_pnl", 0.0)
            )
            deltas[f"{product}_inventory_carry_pnl"].append(
                challenger_result["edge_stats"].get(f"{product}_inventory_carry_pnl", 0.0)
                - baseline_result["edge_stats"].get(f"{product}_inventory_carry_pnl", 0.0)
            )
            deltas[f"{product}_forced_exit_pnl"].append(
                challenger_result["edge_stats"].get(f"{product}_forced_exit_pnl", 0.0)
                - baseline_result["edge_stats"].get(f"{product}_forced_exit_pnl", 0.0)
            )
            for phase in ["open", "close"]:
                deltas[f"{product}_{phase}_qty"].append(
                    challenger_result["fill_stats"].get(f"{product}_{phase}_qty", 0.0)
                    - baseline_result["fill_stats"].get(f"{product}_{phase}_qty", 0.0)
                )
                deltas[f"{product}_{phase}_markout_pnl"].append(
                    challenger_result["edge_stats"].get(f"{product}_{phase}_markout_pnl", 0.0)
                    - baseline_result["edge_stats"].get(f"{product}_{phase}_markout_pnl", 0.0)
                )
                deltas[f"{product}_{phase}_realized_pnl"].append(
                    challenger_result["edge_stats"].get(f"{product}_{phase}_realized_pnl", 0.0)
                    - baseline_result["edge_stats"].get(f"{product}_{phase}_realized_pnl", 0.0)
                )
                for liquidity in ["taker", "passive"]:
                    deltas[f"{product}_{phase}_{liquidity}_qty"].append(
                        challenger_result["fill_stats"].get(f"{product}_{phase}_{liquidity}_qty", 0.0)
                        - baseline_result["fill_stats"].get(f"{product}_{phase}_{liquidity}_qty", 0.0)
                    )
                    deltas[f"{product}_{phase}_{liquidity}_markout_pnl"].append(
                        challenger_result["edge_stats"].get(f"{product}_{phase}_{liquidity}_markout_pnl", 0.0)
                        - baseline_result["edge_stats"].get(f"{product}_{phase}_{liquidity}_markout_pnl", 0.0)
                    )
                    deltas[f"{product}_{phase}_{liquidity}_realized_pnl"].append(
                        challenger_result["edge_stats"].get(f"{product}_{phase}_{liquidity}_realized_pnl", 0.0)
                        - baseline_result["edge_stats"].get(f"{product}_{phase}_{liquidity}_realized_pnl", 0.0)
                    )
            deltas[f"{product}_forced_exit_realized_pnl"].append(
                challenger_result["edge_stats"].get(f"{product}_forced_exit_realized_pnl", 0.0)
                - baseline_result["edge_stats"].get(f"{product}_forced_exit_realized_pnl", 0.0)
            )

    delta_summary = {key: summarize_values(values) for key, values in sorted(deltas.items())}
    gates = {
        "median_total_pnl_delta": delta_summary["total_pnl"]["median"],
        "q1_total_pnl_delta": delta_summary["total_pnl"]["q1_like"],
        "median_max_drawdown_delta": delta_summary["max_drawdown"]["median"],
        "median_pepper_pnl_delta": delta_summary[f"{INTARIAN_PEPPER_ROOT}_pnl"]["median"],
        "median_osmium_pnl_delta": delta_summary[f"{ASH_COATED_OSMIUM}_pnl"]["median"],
        "mean_pepper_passive_fill_delta": delta_summary[f"{INTARIAN_PEPPER_ROOT}_passive_fill_qty"]["mean"],
        "mean_pepper_taker_qty_delta": delta_summary[f"{INTARIAN_PEPPER_ROOT}_taker_qty"]["mean"],
        "mean_pepper_forced_exit_qty_delta": delta_summary[f"{INTARIAN_PEPPER_ROOT}_forced_exit_qty"]["mean"],
        "mean_osmium_passive_fill_delta": delta_summary[f"{ASH_COATED_OSMIUM}_passive_fill_qty"]["mean"],
        "mean_osmium_taker_qty_delta": delta_summary[f"{ASH_COATED_OSMIUM}_taker_qty"]["mean"],
        "mean_osmium_forced_exit_qty_delta": delta_summary[f"{ASH_COATED_OSMIUM}_forced_exit_qty"]["mean"],
    }
    gates["material_fill_change_pass"] = any(
        abs(gates[key]) > 0.0
        for key in [
            "mean_pepper_passive_fill_delta",
            "mean_pepper_taker_qty_delta",
            "mean_pepper_forced_exit_qty_delta",
            "mean_osmium_passive_fill_delta",
            "mean_osmium_taker_qty_delta",
            "mean_osmium_forced_exit_qty_delta",
        ]
    )
    gates["incremental_value_gate_pass"] = (
        gates["median_total_pnl_delta"] > 0
        and gates["q1_total_pnl_delta"] >= 0
        and gates["median_max_drawdown_delta"] <= 0
        and gates["material_fill_change_pass"]
    )
    gates["osmium_without_pepper_damage_pass"] = (
        gates["median_osmium_pnl_delta"] > 0 and gates["median_pepper_pnl_delta"] >= 0
    )
    for product in PRODUCTS:
        short = "pepper" if product == INTARIAN_PEPPER_ROOT else "osmium"
        median_delta = delta_summary[f"{product}_pnl"]["median"]
        q1_delta = delta_summary[f"{product}_pnl"]["q1_like"]
        scale = OFFICIAL_PRODUCT_SCALE[product]
        gates[f"calibrated_median_{short}_pnl_delta"] = calibrated_proxy_delta(product, median_delta)
        gates[f"calibrated_q1_{short}_pnl_delta"] = calibrated_proxy_delta(product, q1_delta)
        gates[f"{short}_official_scale_multiple"] = median_delta / scale if scale else 0.0
        markout_delta = (
            delta_summary[f"{product}_taker_markout_pnl"]["median"]
            + delta_summary[f"{product}_passive_markout_pnl"]["median"]
        )
        carry_delta = delta_summary[f"{product}_inventory_carry_pnl"]["median"]
        forced_exit_delta = delta_summary[f"{product}_forced_exit_pnl"]["median"]
        total_edge_delta = markout_delta + carry_delta + forced_exit_delta
        gates[f"median_{short}_markout_delta"] = markout_delta
        gates[f"median_{short}_carry_delta"] = carry_delta
        gates[f"median_{short}_forced_exit_delta"] = forced_exit_delta
        gates[f"median_{short}_open_markout_delta"] = delta_summary[f"{product}_open_markout_pnl"]["median"]
        gates[f"median_{short}_close_markout_delta"] = delta_summary[f"{product}_close_markout_pnl"]["median"]
        gates[f"median_{short}_close_realized_delta"] = delta_summary[f"{product}_close_realized_pnl"]["median"]
        gates[f"median_{short}_open_qty_delta"] = delta_summary[f"{product}_open_qty"]["median"]
        gates[f"median_{short}_close_qty_delta"] = delta_summary[f"{product}_close_qty"]["median"]
        gates[f"{short}_carry_share"] = abs(carry_delta) / max(abs(total_edge_delta), 1.0)
        gates[f"{short}_forced_exit_share"] = abs(forced_exit_delta) / max(abs(total_edge_delta), 1.0)

    output = {
        "metadata": {
            "baseline": str(args.baseline),
            "challenger": str(args.challenger),
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "queue_share": args.queue_share,
            "path_profile": args.path_profile,
        },
        "baseline_summary": {
            "total_pnl": summarize_values([run["final_total_pnl"] for run in baseline_runs]),
            "max_drawdown": summarize_values([run["max_drawdown"] for run in baseline_runs]),
            "pepper_pnl": summarize_values([run["final_product_pnl"][INTARIAN_PEPPER_ROOT] for run in baseline_runs]),
            "osmium_pnl": summarize_values([run["final_product_pnl"][ASH_COATED_OSMIUM] for run in baseline_runs]),
        },
        "challenger_summary": {
            "total_pnl": summarize_values([run["final_total_pnl"] for run in challenger_runs]),
            "max_drawdown": summarize_values([run["max_drawdown"] for run in challenger_runs]),
            "pepper_pnl": summarize_values([run["final_product_pnl"][INTARIAN_PEPPER_ROOT] for run in challenger_runs]),
            "osmium_pnl": summarize_values([run["final_product_pnl"][ASH_COATED_OSMIUM] for run in challenger_runs]),
        },
        "delta_summary": delta_summary,
        "gates": gates,
        "baseline_runs": baseline_runs,
        "challenger_runs": challenger_runs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote proxy replay comparison to {args.output}")


if __name__ == "__main__":
    main()
