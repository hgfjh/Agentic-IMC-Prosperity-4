import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm import ASH_COATED_OSMIUM, Trader as BaseTrader
from proxy_replay_compare import run_proxy_replay
from replay_utils import build_timeline, load_trader_class


@dataclass(frozen=True)
class Variant:
    family: str
    bucket: str
    params: Tuple[Tuple[str, float | int | str | bool], ...]

    @property
    def label(self) -> str:
        parts = [self.family]
        for key, value in self.params:
            parts.append(f"{key}={value}")
        return "|".join(parts)

    def as_dict(self) -> Dict[str, float | int | str | bool]:
        return dict(self.params)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search many trusted-state Osmium variants with realistic local paths.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "293705.py",
    )
    parser.add_argument("--rounds", nargs="+", default=["ROUND_1", "ROUND_2"])
    parser.add_argument("--profiles", nargs="+", default=["iid", "sticky"])
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--queue-share", type=float, default=0.50)
    parser.add_argument("--budget-seconds", type=float, default=480.0)
    parser.add_argument("--max-variants", type=int, default=128)
    parser.add_argument("--skip-variants", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "osmium_trusted_state_search.json",
    )
    return parser.parse_args()


ROUND_ROOTS = {
    "ROUND_1": ROOT / "ROUND_1",
    "ROUND_2": ROOT / "ROUND_2",
}


def summarize(values: List[float]) -> Dict[str, float]:
    ordered = sorted(values)
    q1_index = max(0, min(len(ordered) - 1, len(ordered) // 4))
    return {
        "mean": sum(values) / len(values),
        "median": ordered[len(ordered) // 2],
        "min": ordered[0],
        "max": ordered[-1],
        "q1_like": ordered[q1_index],
    }


def trusted_variants() -> List[Variant]:
    variants: List[Variant] = []

    for wide_bias_threshold, normal_threshold_bump, wide_take_scale, conflict_target_scale, conflict_take_scale in product(
        [0.25, 0.45],
        [0.00, 0.03],
        [1.00, 0.85],
        [0.78, 0.84, 0.90],
        [0.76, 0.88],
    ):
        variants.append(
            Variant(
                family="trusted_combo",
                bucket="ASH_COATED_OSMIUM|one=0|spread=wide",
                params=(
                    ("wide_bias_threshold", wide_bias_threshold),
                    ("normal_threshold_bump", normal_threshold_bump),
                    ("wide_take_scale", wide_take_scale),
                    ("conflict_target_scale", conflict_target_scale),
                    ("conflict_take_scale", conflict_take_scale),
                ),
            )
        )

    for wide_bias_threshold, edge_scale, passive_bonus, normal_threshold_bump in product(
        [0.25, 0.45, 0.65],
        [0.08, 0.10],
        [1, 2],
        [0.00, 0.03],
    ):
        variants.append(
            Variant(
                family="wide_bias_only",
                bucket="ASH_COATED_OSMIUM|one=0|spread=wide",
                params=(
                    ("wide_bias_threshold", wide_bias_threshold),
                    ("edge_scale", edge_scale),
                    ("passive_bonus", passive_bonus),
                    ("normal_threshold_bump", normal_threshold_bump),
                ),
            )
        )

    for min_signal, edge_scale, passive_bonus, spread_scope in product(
        [0.25, 0.45],
        [0.05, 0.10],
        [1, 2],
        ["normal_only", "tight_and_normal"],
    ):
        variants.append(
            Variant(
                family="align_passive",
                bucket="ASH_COATED_OSMIUM|one=0|spread=normal/tight",
                params=(
                    ("min_signal", min_signal),
                    ("edge_scale", edge_scale),
                    ("passive_bonus", passive_bonus),
                    ("spread_scope", spread_scope),
                ),
            )
        )

    for target_scale, take_scale, clear_bump, late_only in product(
        [0.92, 0.96],
        [0.80, 0.90],
        [0.04, 0.08],
        [False, True],
    ):
        variants.append(
            Variant(
                family="one_sided_light",
                bucket="ASH_COATED_OSMIUM|one=±1|spread=tight",
                params=(
                    ("target_scale", target_scale),
                    ("take_scale", take_scale),
                    ("clear_bump", clear_bump),
                    ("late_only", late_only),
                ),
            )
        )

    for min_signal, edge_scale, passive_bonus, take_scale in product(
        [0.35, 0.55],
        [0.05, 0.10],
        [1, 2],
        [0.85, 1.00],
    ):
        variants.append(
            Variant(
                family="disagreement_passive",
                bucket="ASH_COATED_OSMIUM|one=0|spread=normal/tight disagreement",
                params=(
                    ("min_signal", min_signal),
                    ("edge_scale", edge_scale),
                    ("passive_bonus", passive_bonus),
                    ("take_scale", take_scale),
                ),
            )
        )

    variants.append(
        Variant(
            family="reference_current",
            bucket="ASH_COATED_OSMIUM|one=0|spread=wide",
            params=tuple(),
        )
    )
    return variants


def interleave_variants(variants: List[Variant], max_variants: int) -> List[Variant]:
    by_family: Dict[str, List[Variant]] = {}
    reference: List[Variant] = []
    for variant in variants:
        if variant.family == "reference_current":
            reference.append(variant)
            continue
        by_family.setdefault(variant.family, []).append(variant)

    ordered: List[Variant] = reference[:1]
    families = sorted(by_family)
    cursor = 0
    while len(ordered) < max_variants:
        progressed = False
        for family in families:
            family_variants = by_family[family]
            if cursor < len(family_variants):
                ordered.append(family_variants[cursor])
                progressed = True
                if len(ordered) >= max_variants:
                    break
        if not progressed:
            break
        cursor += 1
    return ordered


def build_variant_trader(variant: Variant):
    params = variant.as_dict()

    class Trader(BaseTrader):
        def model_osmium(self, timestamp, snapshot, position, trader_state):
            model = super().model_osmium(timestamp, snapshot, position, trader_state)
            if variant.family == "reference_current":
                _, _, _, volatility, _, _, _, imbalance_ema, _, _ = self.get_online_stats(
                    ASH_COATED_OSMIUM, trader_state
                )
                micro_signal = snapshot.microprice - snapshot.mid
                wall_offset = snapshot.wall_mid - snapshot.mid
                pressure_signal = 0.60 * imbalance_ema + 0.40 * snapshot.residual_imbalance
                if snapshot.one_sided == 0:
                    spread_bucket = self.spread_bucket(snapshot.spread)
                    bias = self.clamp(model.quote_bias, -1.0, 1.0)
                    if spread_bucket == "wide" and abs(bias) >= 0.25:
                        edge_skew = 0.10 * abs(bias)
                        bid_edge = model.bid_edge
                        ask_edge = model.ask_edge
                        if bias > 0.0:
                            bid_edge = max(1.0, bid_edge - edge_skew)
                            ask_edge += edge_skew
                        else:
                            ask_edge = max(1.0, ask_edge - edge_skew)
                            bid_edge += edge_skew
                        model = model.__class__(
                            **{
                                **model.__dict__,
                                "bid_edge": bid_edge,
                                "ask_edge": ask_edge,
                                "passive_size": min(20, model.passive_size + 1),
                            }
                        )
                    elif spread_bucket == "normal" and abs(bias) >= 0.60:
                        model = model.__class__(
                            **{
                                **model.__dict__,
                                "buy_threshold": model.buy_threshold + 0.03,
                                "sell_threshold": model.sell_threshold + 0.03,
                            }
                        )
                    if abs(pressure_signal) >= 0.12:
                        aligned = False
                        if abs(micro_signal) >= 0.25 and pressure_signal * micro_signal > 0.0:
                            aligned = True
                        if abs(wall_offset) >= 0.25 and pressure_signal * wall_offset > 0.0:
                            aligned = True
                        if not aligned:
                            conflict = self.clamp(abs(pressure_signal) / max(volatility, 1.0), 0.0, 1.0)
                            threshold_bump = 0.06 if spread_bucket == "tight" else 0.12
                            return model.__class__(
                                **{
                                    **model.__dict__,
                                    "target_position": int(
                                        round(model.target_position * (0.92 if spread_bucket == "tight" else 0.84))
                                    ),
                                    "buy_threshold": model.buy_threshold + threshold_bump * conflict,
                                    "sell_threshold": model.sell_threshold + threshold_bump * conflict,
                                    "take_size": max(6, int(round(model.take_size * (1.0 - 0.12 * conflict)))),
                                }
                            )
                return model

            _, _, _, volatility, _, _, _, imbalance_ema, _, _ = self.get_online_stats(ASH_COATED_OSMIUM, trader_state)
            micro_signal = snapshot.microprice - snapshot.mid
            wall_offset = snapshot.wall_mid - snapshot.mid
            pressure_signal = 0.60 * imbalance_ema + 0.40 * snapshot.residual_imbalance
            spread_bucket = self.spread_bucket(snapshot.spread)

            if variant.family == "wide_bias_only" and snapshot.one_sided == 0:
                bias = self.clamp(model.quote_bias, -1.0, 1.0)
                if spread_bucket == "wide" and abs(bias) >= float(params["wide_bias_threshold"]):
                    edge_skew = float(params["edge_scale"]) * abs(bias)
                    bid_edge = model.bid_edge
                    ask_edge = model.ask_edge
                    if bias > 0.0:
                        bid_edge = max(1.0, bid_edge - edge_skew)
                        ask_edge += edge_skew
                    else:
                        ask_edge = max(1.0, ask_edge - edge_skew)
                        bid_edge += edge_skew
                    return model.__class__(
                        **{
                            **model.__dict__,
                            "bid_edge": bid_edge,
                            "ask_edge": ask_edge,
                            "passive_size": min(20, model.passive_size + int(params["passive_bonus"])),
                        }
                    )
                if spread_bucket == "normal" and abs(bias) >= float(params["wide_bias_threshold"]) + 0.20:
                    return model.__class__(
                        **{
                            **model.__dict__,
                            "buy_threshold": model.buy_threshold + float(params["normal_threshold_bump"]),
                            "sell_threshold": model.sell_threshold + float(params["normal_threshold_bump"]),
                        }
                    )
                return model

            if variant.family == "trusted_combo" and snapshot.one_sided == 0:
                bias = self.clamp(model.quote_bias, -1.0, 1.0)
                if spread_bucket == "wide" and abs(bias) >= float(params["wide_bias_threshold"]):
                    edge_skew = 0.10 * abs(bias)
                    bid_edge = model.bid_edge
                    ask_edge = model.ask_edge
                    if bias > 0.0:
                        bid_edge = max(1.0, bid_edge - edge_skew)
                        ask_edge += edge_skew
                    else:
                        ask_edge = max(1.0, ask_edge - edge_skew)
                        bid_edge += edge_skew
                    model = model.__class__(
                        **{
                            **model.__dict__,
                            "bid_edge": bid_edge,
                            "ask_edge": ask_edge,
                            "passive_size": min(20, model.passive_size + 1),
                            "take_size": max(6, int(round(model.take_size * float(params["wide_take_scale"])))),
                        }
                    )
                elif spread_bucket == "normal" and abs(bias) >= float(params["wide_bias_threshold"]) + 0.20:
                    model = model.__class__(
                        **{
                            **model.__dict__,
                            "buy_threshold": model.buy_threshold + float(params["normal_threshold_bump"]),
                            "sell_threshold": model.sell_threshold + float(params["normal_threshold_bump"]),
                        }
                    )

                if abs(pressure_signal) >= 0.12:
                    aligned = False
                    if abs(micro_signal) >= 0.25 and pressure_signal * micro_signal > 0.0:
                        aligned = True
                    if abs(wall_offset) >= 0.25 and pressure_signal * wall_offset > 0.0:
                        aligned = True
                    if not aligned:
                        conflict = self.clamp(abs(pressure_signal) / max(volatility, 1.0), 0.0, 1.0)
                        threshold_bump = 0.06 if spread_bucket == "tight" else 0.12
                        target_scale = 0.92 if spread_bucket == "tight" else float(params["conflict_target_scale"])
                        take_scale = float(params["conflict_take_scale"])
                        return model.__class__(
                            **{
                                **model.__dict__,
                                "target_position": int(round(model.target_position * target_scale)),
                                "buy_threshold": model.buy_threshold + threshold_bump * conflict,
                                "sell_threshold": model.sell_threshold + threshold_bump * conflict,
                                "take_size": max(6, int(round(model.take_size * take_scale))),
                            }
                        )
                return model

            if variant.family == "align_passive" and snapshot.one_sided == 0:
                if spread_bucket == "wide":
                    return model
                if params["spread_scope"] == "normal_only" and spread_bucket != "normal":
                    return model
                min_signal = float(params["min_signal"])
                aligned = (
                    abs(micro_signal) >= min_signal
                    and abs(wall_offset) >= min_signal
                    and micro_signal * wall_offset > 0.0
                )
                if not aligned:
                    return model
                direction = 1.0 if micro_signal > 0.0 else -1.0
                edge_skew = float(params["edge_scale"]) * min(abs(micro_signal), abs(wall_offset)) / max(volatility, 1.0)
                bid_edge = model.bid_edge
                ask_edge = model.ask_edge
                if direction > 0.0:
                    bid_edge = max(1.0, bid_edge - edge_skew)
                    ask_edge += edge_skew
                else:
                    ask_edge = max(1.0, ask_edge - edge_skew)
                    bid_edge += edge_skew
                return model.__class__(
                    **{
                        **model.__dict__,
                        "bid_edge": bid_edge,
                        "ask_edge": ask_edge,
                        "passive_size": min(20, model.passive_size + int(params["passive_bonus"])),
                    }
                )

            if variant.family == "one_sided_light" and snapshot.one_sided != 0:
                if bool(params["late_only"]) and self.late_factor(ASH_COATED_OSMIUM, timestamp) < 0.25:
                    return model
                return model.__class__(
                    **{
                        **model.__dict__,
                        "target_position": int(round(model.target_position * float(params["target_scale"]))),
                        "take_size": max(6, int(round(model.take_size * float(params["take_scale"])))),
                        "clear_buy_threshold": model.clear_buy_threshold + float(params["clear_bump"]),
                        "clear_sell_threshold": model.clear_sell_threshold + float(params["clear_bump"]),
                    }
                )

            if variant.family == "disagreement_passive" and snapshot.one_sided == 0:
                if spread_bucket == "wide":
                    return model
                min_signal = float(params["min_signal"])
                if abs(micro_signal) < min_signal or abs(wall_offset) < min_signal or micro_signal * wall_offset >= 0.0:
                    return model
                direction = 1.0 if micro_signal > 0.0 else -1.0
                edge_skew = float(params["edge_scale"]) * min(abs(micro_signal), abs(wall_offset)) / max(volatility, 1.0)
                bid_edge = model.bid_edge
                ask_edge = model.ask_edge
                if direction > 0.0:
                    bid_edge = max(1.0, bid_edge - edge_skew)
                    ask_edge += edge_skew
                else:
                    ask_edge = max(1.0, ask_edge - edge_skew)
                    bid_edge += edge_skew
                return model.__class__(
                    **{
                        **model.__dict__,
                        "bid_edge": bid_edge,
                        "ask_edge": ask_edge,
                        "passive_size": min(20, model.passive_size + int(params["passive_bonus"])),
                        "take_size": max(6, int(round(model.take_size * float(params["take_scale"])))),
                    }
                )

            return model

    Trader.__name__ = "Trader"
    return Trader


def lane_metrics(
    challenger_cls,
    baseline_runs: Dict[Tuple[str, str, int], Dict],
    timeline_cache: Dict[str, Dict[str, List[List[Dict]]]],
    rounds: List[str],
    profiles: List[str],
    seeds: int,
    queue_share: float,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    lanes: List[Dict[str, float]] = []
    for round_name in rounds:
        for profile in profiles:
            total_deltas: List[float] = []
            dd_deltas: List[float] = []
            osmium_deltas: List[float] = []
            carry_deltas: List[float] = []
            open_markout: List[float] = []
            close_realized: List[float] = []
            for seed in range(seeds):
                baseline = baseline_runs[(round_name, profile, seed)]
                challenger = run_proxy_replay(challenger_cls, timeline_cache[round_name][profile][seed], queue_share)
                total_deltas.append(challenger["final_total_pnl"] - baseline["final_total_pnl"])
                dd_deltas.append(challenger["max_drawdown"] - baseline["max_drawdown"])
                osmium_deltas.append(
                    challenger["final_product_pnl"][ASH_COATED_OSMIUM] - baseline["final_product_pnl"][ASH_COATED_OSMIUM]
                )
                carry_deltas.append(
                    challenger["edge_stats"].get(f"{ASH_COATED_OSMIUM}_inventory_carry_pnl", 0.0)
                    - baseline["edge_stats"].get(f"{ASH_COATED_OSMIUM}_inventory_carry_pnl", 0.0)
                )
                open_markout.append(
                    challenger["edge_stats"].get(f"{ASH_COATED_OSMIUM}_open_markout_pnl", 0.0)
                    - baseline["edge_stats"].get(f"{ASH_COATED_OSMIUM}_open_markout_pnl", 0.0)
                )
                close_realized.append(
                    challenger["edge_stats"].get(f"{ASH_COATED_OSMIUM}_close_realized_pnl", 0.0)
                    - baseline["edge_stats"].get(f"{ASH_COATED_OSMIUM}_close_realized_pnl", 0.0)
                )
            total_summary = summarize(total_deltas)
            dd_summary = summarize(dd_deltas)
            osmium_summary = summarize(osmium_deltas)
            carry_summary = summarize(carry_deltas)
            open_summary = summarize(open_markout)
            close_summary = summarize(close_realized)
            lanes.append(
                {
                    "round": round_name,
                    "profile": profile,
                    "median_total": total_summary["median"],
                    "q1_total": total_summary["q1_like"],
                    "median_dd": dd_summary["median"],
                    "median_osmium": osmium_summary["median"],
                    "median_carry": carry_summary["median"],
                    "median_open_markout": open_summary["median"],
                    "median_close_realized": close_summary["median"],
                }
            )

    worst_total = min(lane["median_total"] for lane in lanes)
    worst_q1 = min(lane["q1_total"] for lane in lanes)
    worst_dd = max(lane["median_dd"] for lane in lanes)
    mean_total = sum(lane["median_total"] for lane in lanes) / len(lanes)
    mean_open = sum(lane["median_open_markout"] for lane in lanes) / len(lanes)
    mean_close = sum(lane["median_close_realized"] for lane in lanes) / len(lanes)
    mean_carry = sum(lane["median_carry"] for lane in lanes) / len(lanes)
    carry_burden = abs(mean_carry) / max(1.0, abs(mean_open + mean_close))
    summary = {
        "worst_lane_total": worst_total,
        "worst_lane_q1": worst_q1,
        "worst_lane_dd": worst_dd,
        "mean_total": mean_total,
        "mean_open_markout": mean_open,
        "mean_close_realized": mean_close,
        "mean_carry": mean_carry,
        "carry_burden": carry_burden,
        "all_positive": 1.0 if all(lane["median_total"] > 0 and lane["q1_total"] >= 0 for lane in lanes) else 0.0,
    }
    return lanes, summary


def score_variant(summary: Dict[str, float]) -> float:
    score = 0.0
    score += summary["worst_lane_q1"] * 1.4
    score += summary["worst_lane_total"] * 0.8
    score += summary["mean_total"] * 0.4
    score += summary["mean_close_realized"] * 0.2
    score += summary["mean_open_markout"] * 0.1
    score -= max(summary["worst_lane_dd"], 0.0) * 20.0
    score -= summary["carry_burden"] * 400.0
    if summary["all_positive"] < 1.0:
        score -= 500.0
    return score


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    all_variants = interleave_variants(trusted_variants(), args.skip_variants + args.max_variants)
    variants = all_variants[args.skip_variants : args.skip_variants + args.max_variants]
    recent_candidate_seconds: List[float] = []
    stopped_for_budget_guard = False

    timeline_cache: Dict[str, Dict[str, List[List[Dict]]]] = {}
    for round_name in args.rounds:
        timeline_cache[round_name] = {}
        for profile in args.profiles:
            timeline_cache[round_name][profile] = [
                build_timeline(ROUND_ROOTS[round_name], args.mask_prob, seed, profile) for seed in range(args.seeds)
            ]

    baseline_cls = load_trader_class(args.baseline, "trusted_state_search_baseline")
    baseline_runs: Dict[Tuple[str, str, int], Dict] = {}
    for round_name in args.rounds:
        for profile in args.profiles:
            for seed in range(args.seeds):
                baseline_runs[(round_name, profile, seed)] = run_proxy_replay(
                    baseline_cls, timeline_cache[round_name][profile][seed], args.queue_share
                )

    results: List[Dict[str, object]] = []
    for index, variant in enumerate(variants):
        elapsed = time.perf_counter() - start
        if elapsed > args.budget_seconds:
            break
        if recent_candidate_seconds:
            average_candidate_seconds = sum(recent_candidate_seconds) / len(recent_candidate_seconds)
            remaining_budget = args.budget_seconds - elapsed
            if remaining_budget < 0.90 * average_candidate_seconds:
                stopped_for_budget_guard = True
                break
        candidate_start = time.perf_counter()
        challenger_cls = build_variant_trader(variant)
        lanes, summary = lane_metrics(
            challenger_cls,
            baseline_runs,
            timeline_cache,
            args.rounds,
            args.profiles,
            args.seeds,
            args.queue_share,
        )
        result = {
            "rank_score": score_variant(summary),
            "variant_index": index,
            "label": variant.label,
            "family": variant.family,
            "bucket": variant.bucket,
            "params": variant.as_dict(),
            "summary": summary,
            "lanes": lanes,
        }
        results.append(result)
        candidate_elapsed = time.perf_counter() - candidate_start
        recent_candidate_seconds.append(candidate_elapsed)
        if len(recent_candidate_seconds) > 5:
            recent_candidate_seconds.pop(0)

    results.sort(key=lambda item: item["rank_score"], reverse=True)
    best_by_family: Dict[str, Dict[str, object]] = {}
    for result in results:
        best_by_family.setdefault(result["family"], result)

    output = {
        "metadata": {
            "baseline": str(args.baseline),
            "rounds": args.rounds,
            "profiles": args.profiles,
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "queue_share": args.queue_share,
            "budget_seconds": args.budget_seconds,
            "evaluated_variants": len(results),
            "searched_variants": len(variants),
            "skip_variants": args.skip_variants,
            "families_seen": sorted({variant.family for variant in variants}),
            "stopped_for_budget_guard": stopped_for_budget_guard,
            "elapsed_seconds": time.perf_counter() - start,
        },
        "top_overall": results[:20],
        "best_by_family": best_by_family,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote trusted-state search report to {args.output}")


if __name__ == "__main__":
    main()
