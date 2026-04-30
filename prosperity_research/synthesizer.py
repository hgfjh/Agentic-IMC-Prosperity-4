from __future__ import annotations

import ast
import hashlib
import json
import textwrap
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .candidate_registry import (
    GENERATED_CANDIDATES_ROOT,
    CandidateSpec,
    candidate_label_header,
    candidate_metadata_for_path,
    candidate_metadata_header,
    generated_candidate_path_for_label,
    load_candidate_registry,
)


@dataclass(frozen=True)
class MutationSite:
    index: int
    value: float | int
    replacement: float | int
    descriptor: str


@dataclass(frozen=True)
class MethodBlock:
    name: str
    source: str
    dependencies: Tuple[str, ...]
    lineno: int


@dataclass(frozen=True)
class ParsedCandidate:
    label: str
    path: Path
    import_blocks: Tuple[str, ...]
    methods: Dict[str, MethodBlock]

    def has_method(self, name: str) -> bool:
        return name in self.methods


@dataclass(frozen=True)
class MotifBundle:
    family: str
    source_label: str
    helper_name: str
    helper_source: str
    dependency_sources: Tuple[str, ...]
    import_blocks: Tuple[str, ...]
    base_lineage: str


def synthesize_variants(
    parent_labels: List[str],
    max_variants: int = 3,
    mode: str = "auto",
    recipe_budget_controls: Optional[Dict[str, Any]] = None,
    registry: Optional[Dict[str, CandidateSpec]] = None,
) -> List[dict]:
    registry = registry or load_candidate_registry()
    GENERATED_CANDIDATES_ROOT.mkdir(parents=True, exist_ok=True)
    normalized_mode = mode if mode in {"auto", "structural_only", "numeric_only", "motif_only", "ablation_only"} else "auto"
    selected_labels = _unique_parent_labels(parent_labels, registry)
    parsed_cache: Dict[str, ParsedCandidate] = {}
    results: List[dict] = []
    recipe_budget_controls = recipe_budget_controls or {}

    if normalized_mode == "auto":
        results.extend(
            _synthesize_campaign_variants(
                registry,
                selected_labels,
                parsed_cache,
                remaining=max_variants - len(results),
                recipe_budget_controls=recipe_budget_controls,
                existing_results=results,
            )
        )

    if normalized_mode in {"auto", "motif_only"}:
        results.extend(
            _synthesize_motif_variants(
                registry,
                selected_labels,
                parsed_cache,
                remaining=max_variants - len(results),
                recipe_budget_controls=recipe_budget_controls,
                existing_results=results,
            )
        )

    if normalized_mode in {"auto", "structural_only"} and len(results) < max_variants:
        results.extend(
            _synthesize_structural_variants(
                registry,
                selected_labels,
                parsed_cache,
                remaining=max_variants - len(results),
                recipe_budget_controls=recipe_budget_controls,
                existing_results=results,
            )
        )

    if normalized_mode in {"auto", "ablation_only"} and len(results) < max_variants:
        results.extend(
            _synthesize_ablation_variants(
                registry,
                selected_labels,
                parsed_cache,
                remaining=max_variants - len(results),
                recipe_budget_controls=recipe_budget_controls,
                existing_results=results,
            )
        )

    if normalized_mode in {"auto", "numeric_only"} and len(results) < max_variants:
        results.extend(
            _synthesize_numeric_variants(
                registry,
                selected_labels,
                remaining=max_variants - len(results),
                recipe_budget_controls=recipe_budget_controls,
                existing_results=results,
            )
        )

    return results[:max_variants]


def default_round3_parent_labels(
    preferred_labels: List[str],
    fallback_limit: int = 4,
    registry: Optional[Dict[str, CandidateSpec]] = None,
    allowed_parent_families: Optional[Set[str]] = None,
) -> List[str]:
    registry = registry or load_candidate_registry()
    allowed = set(allowed_parent_families or {"round3"})
    selected: List[str] = []
    for label in preferred_labels:
        spec = registry.get(label)
        if spec is not None and label not in selected and _is_round3_parent_spec(spec, allowed_parent_families=allowed):
            selected.append(label)
    if selected:
        return selected[: max(1, fallback_limit)]
    for label in ("anchor_reference",):
        if label in registry and label not in selected:
            selected.append(label)
    if selected:
        return selected[: max(1, fallback_limit)]
    for label, spec in registry.items():
        if spec.product_family == "round3" and label not in selected:
            selected.append(label)
        if len(selected) >= fallback_limit:
            break
    return selected[: max(1, fallback_limit)]


def _is_round3_parent_spec(
    spec: CandidateSpec,
    *,
    allowed_parent_families: Optional[Set[str]] = None,
) -> bool:
    allowed = set(allowed_parent_families or {"round3"})
    if spec.product_family in allowed:
        return True
    if spec.kind == "algorithm_autoresearch_experiment" and spec.product_family in allowed:
        return True
    path = Path(spec.path)
    return spec.label == "anchor_reference" or path.name == "algorithm.py"


def synthesize_round3_variants(
    parent_labels: List[str],
    max_variants: int = 3,
    mode: str = "auto",
    recipe_budget_controls: Optional[Dict[str, Any]] = None,
    registry: Optional[Dict[str, CandidateSpec]] = None,
    exclude_labels: Optional[Set[str]] = None,
    allowed_parent_families: Optional[Set[str]] = None,
    deadline_monotonic: Optional[float] = None,
) -> List[dict]:
    registry = registry or load_candidate_registry()
    GENERATED_CANDIDATES_ROOT.mkdir(parents=True, exist_ok=True)
    parents = default_round3_parent_labels(
        parent_labels,
        fallback_limit=max(2, min(4, max_variants)),
        registry=registry,
        allowed_parent_families=allowed_parent_families,
    )
    if not parents:
        return []
    normalized_mode = mode if mode in {"auto", "structural_only", "numeric_only", "motif_only", "ablation_only"} else "auto"
    recipe_budget_controls = recipe_budget_controls or {}
    excluded = {str(label) for label in (exclude_labels or set()) if label}
    recipe_order = _round3_recipe_order(normalized_mode)
    results: List[dict] = []
    parent_order = parents[: max(1, min(len(parents), 4))]
    for parent_label in parent_order:
        for recipe in recipe_order:
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                break
            if len(results) >= max_variants:
                break
            label = _round3_variant_label(recipe, parent_label)
            if label in excluded:
                continue
            if not _recipe_budget_allows(recipe_budget_controls, recipe, "round3", results):
                continue
            writer = _ROUND3_RECIPE_WRITERS.get(recipe)
            if writer is None:
                continue
            result = writer(parent_label)
            if result is not None:
                results.append(result)
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            break
        if len(results) >= max_variants:
            break
    return results[:max_variants]


def _round3_variant_label(recipe: str, parent_label: str) -> str:
    return f"{recipe}__{parent_label}"


def _round3_recipe_order(mode: str) -> List[str]:
    if mode == "motif_only":
        return [
            "round3_hydrogel_queue_sleeve",
            "round3_hydrogel_counterparty_short",
            "round3_velvet_delta_hedge",
            "round3_velvet_delta_dampener",
        ]
    if mode == "ablation_only":
        return [
            "round3_deep_parity_off",
            "round3_deep_taker_probe_off",
            "round3_hydrogel_queue_off",
            "round3_iv_5200_5300_off",
            "round3_iv_tail_off",
            "round3_vev5000_cover_only",
        ]
    if mode == "numeric_only":
        return [
            "round3_hydrogel_queue_tighter",
            "round3_deep_cliff_guard",
            "round3_deep_reservation_soft",
            "round3_deep_reservation_strong",
            "round3_deep_edge_strict",
            "round3_iv_entry_tight",
        ]
    if mode == "structural_only":
        return [
            "round3_deep_cliff_guard",
            "round3_vev5000_strict_filter",
            "round3_deep_parity_off",
            "round3_deep_taker_probe_off",
            "round3_deep_taker_probe_strict",
            "round3_iv_flow_only",
            "round3_velvet_delta_dampener",
        ]
    return [
        "round3_deep_cliff_guard",
        "round3_hydrogel_queue_sleeve",
        "round3_vev5000_strict_filter",
        "round3_velvet_delta_hedge",
        "round3_deep_parity_off",
        "round3_hydrogel_queue_tighter",
        "round3_deep_reservation_soft",
        "round3_deep_reservation_strong",
        "round3_deep_edge_strict",
        "round3_deep_queue_confident",
        "round3_deep_taker_probe_off",
        "round3_deep_taker_probe_strict",
        "round3_iv_5200_5300_off",
        "round3_iv_tail_off",
        "round3_iv_entry_tight",
        "round3_iv_flow_only",
        "round3_vev5000_cover_only",
        "round3_hydrogel_counterparty_short",
        "round3_velvet_delta_dampener",
    ]


def _round3_metadata(parent_label: str, recipe: str, components: Dict[str, Any]) -> Dict[str, object]:
    return {
        "parent_labels": [parent_label],
        "recipe": recipe,
        "family": "round3",
        "campaign_id": recipe,
        "components": {
            "round": "ROUND_3",
            "base_parent": parent_label,
            **components,
        },
    }


def _write_round3_deep_cliff_guard(parent_label: str) -> Optional[dict]:
    recipe = "round3_deep_cliff_guard"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def deep_parity_orders(self, symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias=0.0, queue_posterior=0.35, buy_bias=None, sell_bias=None, vertical_residual=0.0):
                orders = super().deep_parity_orders(symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias, queue_posterior, buy_bias, sell_bias, vertical_residual)
                risk_off = bool(alt_risk.get("risk_off", 0.0) >= 0.5)
                cliff_bias = float(alt_risk.get("deep_basis", 0.0)) <= -1.0 or float(alt_risk.get("hmm_bad", 0.0)) >= 0.48
                if risk_off or cliff_bias or long_delta_room <= 1:
                    return [order for order in orders if order.quantity <= 0]
                if position >= 2:
                    return [order for order in orders if order.quantity <= 0 or order.quantity == 1]
                return orders
        """
    ).lstrip()
    return _write_variant_file(
        label=f"{recipe}__{parent_label}",
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["deep_call_buy_filter", "cliff_bias_guard", "risk_off_sell_only"],
                "target_products": ["VEV_4000", "VEV_4500"],
            },
        ),
    )


def _write_round3_deep_parity_off(parent_label: str) -> Optional[dict]:
    recipe = "round3_deep_parity_off"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def deep_parity_orders(self, symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias=0.0, queue_posterior=0.35, buy_bias=None, sell_bias=None, vertical_residual=0.0):
                orders = super().deep_parity_orders(symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias, queue_posterior, buy_bias, sell_bias, vertical_residual)
                return [order for order in orders if order.quantity < 0]
        """
    ).lstrip()
    return _write_variant_file(
        label=f"{recipe}__{parent_label}",
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["deep_call_bid_ablation", "sell_only_inventory_relief"],
                "target_products": ["VEV_4000", "VEV_4500"],
                "ablation_of": parent_label,
            },
        ),
    )


def _write_round3_hydrogel_queue_sleeve(parent_label: str) -> Optional[dict]:
    recipe = "round3_hydrogel_queue_sleeve"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import HYDROGEL_PACK, Trader as BaseTrader


        class Trader(BaseTrader):
            def hydrogel_orders(self, snapshot, position, state, timestamp, counterparty_bias=0.0, alt_risk=None):
                limit = 2
                if snapshot.best_bid is None or snapshot.best_ask is None or snapshot.spread < 2.0:
                    state["hydrogel_alpha_target"] = 0.0
                    return []
                top_total = snapshot.bid_volume + snapshot.ask_volume
                top_imbalance = (snapshot.bid_volume - snapshot.ask_volume) / top_total if top_total > 0 else 0.0
                target = int(self.clamp(float(state.get("hydrogel_alpha_target", 0.0)), -limit, limit))
                if top_imbalance >= 0.55:
                    target = limit
                elif top_imbalance <= -0.55:
                    target = -limit
                elif abs(top_imbalance) <= 0.18:
                    target = 0
                state["hydrogel_alpha_target"] = float(target)
                diff = target - position
                if diff == 0:
                    return []
                remaining_buy, remaining_sell = self.projected_remaining(position, limit)
                orders = []
                if diff > 0 and top_imbalance >= 0.55:
                    price = min(snapshot.best_bid + 1, snapshot.best_ask - 1)
                    if snapshot.best_bid < price < snapshot.best_ask:
                        self.add_order(orders, HYDROGEL_PACK, price, min(1, diff), remaining_buy, remaining_sell)
                elif diff < 0 and top_imbalance <= -0.55:
                    price = max(snapshot.best_ask - 1, snapshot.best_bid + 1)
                    if snapshot.best_bid < price < snapshot.best_ask:
                        self.add_order(orders, HYDROGEL_PACK, price, -min(1, -diff), remaining_buy, remaining_sell)
                return orders
        """
    ).lstrip()
    return _write_variant_file(
        label=f"{recipe}__{parent_label}",
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["top_book_queue_imbalance", "symmetric_passive_sleeve", "small_inventory_cap"],
                "target_products": ["HYDROGEL_PACK"],
            },
        ),
    )


def _write_round3_hydrogel_queue_tighter(parent_label: str) -> Optional[dict]:
    recipe = "round3_hydrogel_queue_tighter"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import HYDROGEL_PACK, Trader as BaseTrader


        class Trader(BaseTrader):
            def hydrogel_orders(self, snapshot, position, state, timestamp, counterparty_bias=0.0, alt_risk=None):
                limit = 1
                if snapshot.best_bid is None or snapshot.best_ask is None or snapshot.spread < 2.0:
                    state["hydrogel_alpha_target"] = 0.0
                    return []
                top_total = snapshot.bid_volume + snapshot.ask_volume
                top_imbalance = (snapshot.bid_volume - snapshot.ask_volume) / top_total if top_total > 0 else 0.0
                target = int(self.clamp(float(state.get("hydrogel_alpha_target", 0.0)), -limit, limit))
                if top_imbalance >= 0.68:
                    target = limit
                elif top_imbalance <= -0.68:
                    target = -limit
                elif abs(top_imbalance) <= 0.24:
                    target = 0
                state["hydrogel_alpha_target"] = float(target)
                diff = target - position
                if diff == 0:
                    return []
                remaining_buy, remaining_sell = self.projected_remaining(position, limit)
                orders = []
                if diff > 0 and top_imbalance >= 0.68:
                    price = min(snapshot.best_bid + 1, snapshot.best_ask - 1)
                    if snapshot.best_bid < price < snapshot.best_ask:
                        self.add_order(orders, HYDROGEL_PACK, price, 1, remaining_buy, remaining_sell)
                elif diff < 0 and top_imbalance <= -0.68:
                    price = max(snapshot.best_ask - 1, snapshot.best_bid + 1)
                    if snapshot.best_bid < price < snapshot.best_ask:
                        self.add_order(orders, HYDROGEL_PACK, price, -1, remaining_buy, remaining_sell)
                return orders
        """
    ).lstrip()
    return _write_variant_file(
        label=f"{recipe}__{parent_label}",
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["higher_imbalance_threshold", "one_lot_cap", "fast_flatten_band"],
                "target_products": ["HYDROGEL_PACK"],
            },
        ),
    )


def _write_round3_hydrogel_queue_off(parent_label: str) -> Optional[dict]:
    recipe = "round3_hydrogel_queue_off"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def hydrogel_orders(self, snapshot, position, state, timestamp, counterparty_bias=0.0, alt_risk=None):
                state["hydrogel_alpha_target"] = 0.0
                return []
        """
    ).lstrip()
    return _write_variant_file(
        label=f"{recipe}__{parent_label}",
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["hydrogel_alpha_ablation"],
                "target_products": ["HYDROGEL_PACK"],
                "ablation_of": parent_label,
            },
        ),
    )


def _write_round3_vev5000_strict_filter(parent_label: str) -> Optional[dict]:
    recipe = "round3_vev5000_strict_filter"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        import math

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def vev_5000_orders(self, snapshot, fair, position, spot_reference, chain_signal=0.0):
                limit = 3
                if snapshot.best_bid is None or snapshot.best_ask is None:
                    return []
                remaining_buy, remaining_sell = self.projected_remaining(position, limit)
                orders = []
                intrinsic = max(0.0, spot_reference - 5000)
                time_value = snapshot.mid - intrinsic
                overvalued = snapshot.mid - fair
                if position > -limit and time_value >= 4.0 and overvalued >= max(3.0, 0.60 * snapshot.spread):
                    ask_price = max(snapshot.best_bid + 1, min(snapshot.best_ask - 1, int(math.ceil(fair + 2.5))))
                    if snapshot.best_bid < ask_price < snapshot.best_ask:
                        remaining_buy, remaining_sell = self.add_order(orders, "VEV_5000", ask_price, -1, remaining_buy, remaining_sell)
                if position < 0 and fair - snapshot.best_bid >= 2.5:
                    bid_price = min(snapshot.best_ask - 1, max(snapshot.best_bid + 1, int(math.floor(fair - 2.0))))
                    if snapshot.best_bid < bid_price < snapshot.best_ask:
                        self.add_order(orders, "VEV_5000", bid_price, 1, remaining_buy, remaining_sell)
                return orders
        """
    ).lstrip()
    return _write_variant_file(
        label=f"{recipe}__{parent_label}",
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["strict_time_value_short_filter", "smaller_5000_cap", "passive_cover_only"],
                "target_products": ["VEV_5000"],
            },
        ),
    )


def _write_round3_velvet_delta_hedge(parent_label: str) -> Optional[dict]:
    recipe = "round3_velvet_delta_hedge"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from datamodel import Order
        from algorithm import VELVETFRUIT_EXTRACT, Trader as BaseTrader


        class Trader(BaseTrader):
            def velvet_orders(self, snapshot, option_delta, hedge_position, state, counterparty_bias=0.0, alt_risk=None):
                if snapshot.best_bid is None or snapshot.best_ask is None or snapshot.spread < 2.0:
                    state["round3_velvet_target"] = 0.0
                    return []
                top_total = snapshot.bid_volume + snapshot.ask_volume
                imbalance = (snapshot.bid_volume - snapshot.ask_volume) / top_total if top_total > 0 else 0.0
                target = int(self.clamp(float(state.get("round3_velvet_target", 0.0)), -1, 1))
                if option_delta > 4.0 and imbalance <= -0.35:
                    target = -1
                elif option_delta < -4.0 and imbalance >= 0.35:
                    target = 1
                elif abs(option_delta) <= 2.0 or abs(imbalance) <= 0.18:
                    target = 0
                state["round3_velvet_target"] = float(target)
                diff = target - hedge_position
                if diff == 0:
                    return []
                if diff > 0 and imbalance >= 0.35:
                    price = min(snapshot.best_bid + 1, snapshot.best_ask - 1)
                    if snapshot.best_bid < price < snapshot.best_ask:
                        return [Order(VELVETFRUIT_EXTRACT, price, 1)]
                if diff < 0 and imbalance <= -0.35:
                    price = max(snapshot.best_ask - 1, snapshot.best_bid + 1)
                    if snapshot.best_bid < price < snapshot.best_ask:
                        return [Order(VELVETFRUIT_EXTRACT, price, -1)]
                return []
        """
    ).lstrip()
    return _write_variant_file(
        label=f"{recipe}__{parent_label}",
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["one_lot_passive_delta_hedge", "top_book_confirmation", "flat_when_delta_small"],
                "target_products": ["VELVETFRUIT_EXTRACT"],
            },
        ),
    )


def _write_round3_deep_reservation_soft(parent_label: str) -> Optional[dict]:
    recipe = "round3_deep_reservation_soft"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def deep_parity_orders(self, symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias=0.0, queue_posterior=0.35, buy_bias=None, sell_bias=None, vertical_residual=0.0):
                scaled_counterparty = self.clamp(counterparty_bias * 0.70, -2.0, 2.0)
                scaled_buy = None if buy_bias is None else self.clamp(buy_bias * 0.70, -2.0, 2.0)
                scaled_sell = None if sell_bias is None else self.clamp(sell_bias * 0.70, -2.0, 2.0)
                orders = super().deep_parity_orders(symbol, snapshot, fair, position, long_delta_room, alt_risk, scaled_counterparty, queue_posterior, scaled_buy, scaled_sell, vertical_residual)
                if float(alt_risk.get("hmm_bad", 0.0)) >= 0.40:
                    return [order for order in orders if order.quantity <= 0]
                return orders
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["soft_counterparty_reservation", "hmm_bad_buy_filter"],
                "target_products": ["VEV_4000", "VEV_4500"],
                "counterparty_reservation_scale": 0.70,
            },
        ),
    )


def _write_round3_deep_reservation_strong(parent_label: str) -> Optional[dict]:
    recipe = "round3_deep_reservation_strong"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def deep_parity_orders(self, symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias=0.0, queue_posterior=0.35, buy_bias=None, sell_bias=None, vertical_residual=0.0):
                scaled_counterparty = self.clamp(counterparty_bias * 1.30, -2.0, 2.0)
                scaled_buy = None if buy_bias is None else self.clamp(buy_bias * 1.30, -2.0, 2.0)
                scaled_sell = None if sell_bias is None else self.clamp(sell_bias * 1.30, -2.0, 2.0)
                orders = super().deep_parity_orders(symbol, snapshot, fair, position, long_delta_room, alt_risk, scaled_counterparty, max(queue_posterior, 0.58 if scaled_counterparty > 0.75 else queue_posterior), scaled_buy, scaled_sell, vertical_residual)
                if position >= 3:
                    return [order for order in orders if order.quantity <= 0 or order.quantity == 1]
                return orders
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["strong_counterparty_reservation", "queue_confidence_boost", "inventory_lot_cap"],
                "target_products": ["VEV_4000", "VEV_4500"],
                "counterparty_reservation_scale": 1.30,
            },
        ),
    )


def _write_round3_deep_edge_strict(parent_label: str) -> Optional[dict]:
    recipe = "round3_deep_edge_strict"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def deep_parity_orders(self, symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias=0.0, queue_posterior=0.35, buy_bias=None, sell_bias=None, vertical_residual=0.0):
                orders = super().deep_parity_orders(symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias, queue_posterior, buy_bias, sell_bias, vertical_residual)
                strict_edge = 2.75 if symbol == "VEV_4000" else 2.50
                filtered = []
                for order in orders:
                    edge = fair - order.price if order.quantity > 0 else order.price - fair
                    if edge >= strict_edge or (position != 0 and order.quantity * position < 0):
                        filtered.append(order)
                return filtered
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["strict_min_edge_filter", "inventory_relief_exception"],
                "target_products": ["VEV_4000", "VEV_4500"],
                "edge_floor": {"VEV_4000": 2.75, "VEV_4500": 2.50},
            },
        ),
    )


def _write_round3_deep_queue_confident(parent_label: str) -> Optional[dict]:
    recipe = "round3_deep_queue_confident"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def deep_parity_orders(self, symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias=0.0, queue_posterior=0.35, buy_bias=None, sell_bias=None, vertical_residual=0.0):
                if counterparty_bias <= 0.55 or queue_posterior < 0.45:
                    adjusted_queue = min(queue_posterior, 0.49)
                else:
                    adjusted_queue = max(queue_posterior, 0.62)
                orders = super().deep_parity_orders(symbol, snapshot, fair, position, long_delta_room, alt_risk, counterparty_bias, adjusted_queue, buy_bias, sell_bias, vertical_residual)
                if adjusted_queue < 0.55:
                    return [order for order in orders if order.quantity <= 0]
                return orders
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["queue_posterior_gate", "positive_flow_buy_only_when_confident"],
                "target_products": ["VEV_4000", "VEV_4500"],
                "queue_threshold": 0.55,
            },
        ),
    )


def _write_round3_deep_taker_probe_off(parent_label: str) -> Optional[dict]:
    recipe = "round3_deep_taker_probe_off"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def deep_buy_taker_probe_order(self, trader_state, existing_orders, snapshots, fairs, positions, projected_deep_net_delta, deep_delta_limit, counterparty_bias=None):
                return None
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["deep_taker_probe_ablation"],
                "target_products": ["VEV_4000", "VEV_4500"],
                "ablation_of": parent_label,
            },
        ),
    )


def _write_round3_deep_taker_probe_strict(parent_label: str) -> Optional[dict]:
    recipe = "round3_deep_taker_probe_strict"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def deep_buy_taker_probe_order(self, trader_state, existing_orders, snapshots, fairs, positions, projected_deep_net_delta, deep_delta_limit, counterparty_bias=None):
                has_strict_edge = False
                for symbol in ("VEV_4000", "VEV_4500"):
                    snapshot = snapshots.get(symbol)
                    fair = fairs.get(symbol)
                    if snapshot is None or fair is None or snapshot.best_ask is None:
                        continue
                    edge = float(fair) - float(snapshot.best_ask)
                    if edge >= max(11.0, 1.85 * snapshot.spread):
                        has_strict_edge = True
                        break
                if not has_strict_edge:
                    return None
                return super().deep_buy_taker_probe_order(trader_state, existing_orders, snapshots, fairs, positions, projected_deep_net_delta, deep_delta_limit, counterparty_bias)
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["strict_taker_probe_edge_gate", "spread_scaled_taker_floor"],
                "target_products": ["VEV_4000", "VEV_4500"],
                "taker_edge_floor": 11.0,
                "taker_spread_multiple": 1.85,
            },
        ),
    )


def _write_round3_iv_5200_5300_off(parent_label: str) -> Optional[dict]:
    recipe = "round3_iv_5200_5300_off"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def iv_scalp_orders(self, symbol, snapshot, fair, position, timestamp, counterparty_bias=0.0, carry_signal=0.0, cover_risk=0.0, markout_score=0.0, cliff_trim=False):
                if symbol in ("VEV_5200", "VEV_5300"):
                    return []
                return super().iv_scalp_orders(symbol, snapshot, fair, position, timestamp, counterparty_bias, carry_signal, cover_risk, markout_score, cliff_trim)
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["otm_5200_5300_iv_scalp_ablation"],
                "target_products": ["VEV_5200", "VEV_5300"],
                "ablation_of": parent_label,
            },
        ),
    )


def _write_round3_iv_tail_off(parent_label: str) -> Optional[dict]:
    recipe = "round3_iv_tail_off"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def iv_scalp_orders(self, symbol, snapshot, fair, position, timestamp, counterparty_bias=0.0, carry_signal=0.0, cover_risk=0.0, markout_score=0.0, cliff_trim=False):
                if symbol in ("VEV_5400", "VEV_5500"):
                    return []
                return super().iv_scalp_orders(symbol, snapshot, fair, position, timestamp, counterparty_bias, carry_signal, cover_risk, markout_score, cliff_trim)
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["tail_iv_scalp_ablation"],
                "target_products": ["VEV_5400", "VEV_5500"],
                "ablation_of": parent_label,
            },
        ),
    )


def _write_round3_iv_entry_tight(parent_label: str) -> Optional[dict]:
    recipe = "round3_iv_entry_tight"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def iv_scalp_orders(self, symbol, snapshot, fair, position, timestamp, counterparty_bias=0.0, carry_signal=0.0, cover_risk=0.0, markout_score=0.0, cliff_trim=False):
                adjusted_markout = markout_score - 2.0
                adjusted_cover_risk = cover_risk + 0.25
                return super().iv_scalp_orders(symbol, snapshot, fair, position, timestamp, counterparty_bias, carry_signal, adjusted_cover_risk, adjusted_markout, cliff_trim)
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["stricter_iv_entry_edge", "slower_otm_cover"],
                "target_products": ["VEV_5200", "VEV_5300", "VEV_5400", "VEV_5500"],
                "entry_markout_penalty": 2.0,
            },
        ),
    )


def _write_round3_iv_flow_only(parent_label: str) -> Optional[dict]:
    recipe = "round3_iv_flow_only"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def iv_scalp_orders(self, symbol, snapshot, fair, position, timestamp, counterparty_bias=0.0, carry_signal=0.0, cover_risk=0.0, markout_score=0.0, cliff_trim=False):
                if position == 0 and abs(counterparty_bias) < 0.55 and carry_signal <= 0.35:
                    return []
                return super().iv_scalp_orders(symbol, snapshot, fair, position, timestamp, counterparty_bias, carry_signal, cover_risk, markout_score, cliff_trim)
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["iv_entry_requires_flow_or_carry", "cover_positions_normally"],
                "target_products": ["VEV_5200", "VEV_5300", "VEV_5400", "VEV_5500"],
                "flow_entry_threshold": 0.55,
            },
        ),
    )


def _write_round3_vev5000_cover_only(parent_label: str) -> Optional[dict]:
    recipe = "round3_vev5000_cover_only"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def vev_5000_orders(self, snapshot, fair, position, spot_reference, chain_signal=0.0):
                return [order for order in super().vev_5000_orders(snapshot, fair, position, spot_reference, chain_signal) if order.quantity > 0]
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["vev5000_short_entry_ablation", "cover_only_when_short"],
                "target_products": ["VEV_5000"],
                "ablation_of": parent_label,
            },
        ),
    )


def _write_round3_hydrogel_counterparty_short(parent_label: str) -> Optional[dict]:
    recipe = "round3_hydrogel_counterparty_short"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def hydrogel_orders(self, snapshot, position, state, timestamp, counterparty_bias=0.0, alt_risk=None):
                adjusted_bias = self.clamp(counterparty_bias * 1.45 - 0.15, -2.0, 2.0)
                orders = super().hydrogel_orders(snapshot, position, state, timestamp, adjusted_bias, alt_risk)
                if position == 0 and adjusted_bias > -0.45:
                    return []
                return orders[:1]
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["hydrogel_entry_requires_bearish_counterparty_flow", "one_order_cap"],
                "target_products": ["HYDROGEL_PACK"],
                "counterparty_scale": 1.45,
            },
        ),
    )


def _write_round3_velvet_delta_dampener(parent_label: str) -> Optional[dict]:
    recipe = "round3_velvet_delta_dampener"
    body = textwrap.dedent(
        f"""
        # Synthesized from {parent_label}
        # Recipe: {recipe}
        # Family: round3

        from algorithm import Trader as BaseTrader


        class Trader(BaseTrader):
            def velvet_orders(self, snapshot, option_delta, hedge_position, state, counterparty_bias=0.0, alt_risk=None):
                damped_delta = option_delta * 0.55
                adjusted_bias = self.clamp(counterparty_bias * 0.75, -2.0, 2.0)
                orders = super().velvet_orders(snapshot, damped_delta, hedge_position, state, adjusted_bias, alt_risk)
                return orders[:1]
        """
    ).lstrip()
    return _write_variant_file(
        label=_round3_variant_label(recipe, parent_label),
        body=body,
        metadata=_round3_metadata(
            parent_label,
            recipe,
            {
                "mechanics": ["velvet_delta_dampening", "single_lot_cap", "soft_counterparty_bias"],
                "target_products": ["VELVETFRUIT_EXTRACT"],
                "delta_scale": 0.55,
            },
        ),
    )


_ROUND3_RECIPE_WRITERS = {
    "round3_deep_cliff_guard": _write_round3_deep_cliff_guard,
    "round3_deep_parity_off": _write_round3_deep_parity_off,
    "round3_deep_reservation_soft": _write_round3_deep_reservation_soft,
    "round3_deep_reservation_strong": _write_round3_deep_reservation_strong,
    "round3_deep_edge_strict": _write_round3_deep_edge_strict,
    "round3_deep_queue_confident": _write_round3_deep_queue_confident,
    "round3_deep_taker_probe_off": _write_round3_deep_taker_probe_off,
    "round3_deep_taker_probe_strict": _write_round3_deep_taker_probe_strict,
    "round3_hydrogel_queue_sleeve": _write_round3_hydrogel_queue_sleeve,
    "round3_hydrogel_queue_tighter": _write_round3_hydrogel_queue_tighter,
    "round3_hydrogel_queue_off": _write_round3_hydrogel_queue_off,
    "round3_hydrogel_counterparty_short": _write_round3_hydrogel_counterparty_short,
    "round3_iv_5200_5300_off": _write_round3_iv_5200_5300_off,
    "round3_iv_tail_off": _write_round3_iv_tail_off,
    "round3_iv_entry_tight": _write_round3_iv_entry_tight,
    "round3_iv_flow_only": _write_round3_iv_flow_only,
    "round3_vev5000_strict_filter": _write_round3_vev5000_strict_filter,
    "round3_vev5000_cover_only": _write_round3_vev5000_cover_only,
    "round3_velvet_delta_hedge": _write_round3_velvet_delta_hedge,
    "round3_velvet_delta_dampener": _write_round3_velvet_delta_dampener,
}


def _synthesize_campaign_variants(
    registry: Dict[str, CandidateSpec],
    parent_labels: List[str],
    parsed_cache: Dict[str, ParsedCandidate],
    remaining: int,
    recipe_budget_controls: Optional[Dict[str, Any]] = None,
    existing_results: Optional[List[dict]] = None,
) -> List[dict]:
    if remaining <= 0:
        return []

    results: List[dict] = []
    parents = [_parse_candidate(registry[label], parsed_cache) for label in parent_labels]
    parsed_parents = [candidate for candidate in parents if candidate is not None]
    if not parsed_parents:
        return []

    for candidate in parsed_parents:
        if len(results) >= remaining:
            break
        if candidate.has_method("model_pepper_root") and _recipe_budget_allows(
            recipe_budget_controls, "pepper_carry_exit", "pepper", results, existing_results
        ):
            result = _write_pepper_carry_exit_variant(candidate)
            if result is not None:
                results.append(result)
        if len(results) >= remaining:
            break
        if candidate.has_method("model_pepper_root") and _recipe_budget_allows(
            recipe_budget_controls, "pepper_adverse_selection_exit", "pepper", results, existing_results
        ):
            result = _write_pepper_adverse_selection_exit_variant(candidate)
            if result is not None:
                results.append(result)
        if len(results) >= remaining:
            break
        if candidate.has_method("model_pepper_root") and _recipe_budget_allows(
            recipe_budget_controls, "pepper_inventory_carry_continuation", "pepper", results, existing_results
        ):
            result = _write_pepper_inventory_carry_continuation_variant(candidate)
            if result is not None:
                results.append(result)
        if len(results) >= remaining:
            break
        if candidate.has_method("model_osmium") and _recipe_budget_allows(
            recipe_budget_controls, "osmium_execution_first", "osmium", results, existing_results
        ):
            result = _write_osmium_execution_first_variant(candidate)
            if result is not None:
                results.append(result)
        if len(results) >= remaining:
            break
        if candidate.has_method("model_osmium") and _recipe_budget_allows(
            recipe_budget_controls, "osmium_spread_state_taker_timing", "osmium", results, existing_results
        ):
            result = _write_osmium_spread_state_taker_timing_variant(candidate)
            if result is not None:
                results.append(result)
        if len(results) >= remaining:
            break
        if candidate.has_method("model_osmium") and _recipe_budget_allows(
            recipe_budget_controls, "osmium_passive_to_taker_flip", "osmium", results, existing_results
        ):
            result = _write_osmium_passive_to_taker_flip_variant(candidate)
            if result is not None:
                results.append(result)

    return results[:remaining]


def _synthesize_motif_variants(
    registry: Dict[str, CandidateSpec],
    parent_labels: List[str],
    parsed_cache: Dict[str, ParsedCandidate],
    remaining: int,
    recipe_budget_controls: Optional[Dict[str, Any]] = None,
    existing_results: Optional[List[dict]] = None,
) -> List[dict]:
    if remaining <= 0:
        return []

    results: List[dict] = []
    parents = [_parse_candidate(registry[label], parsed_cache) for label in parent_labels]
    parsed_parents = [candidate for candidate in parents if candidate is not None]
    if not parsed_parents:
        return []

    pepper_bundles = [
        bundle for candidate in parsed_parents if (bundle := _extract_motif_bundle(candidate, "pepper")) is not None
    ]
    osmium_bundles = [
        bundle for candidate in parsed_parents if (bundle := _extract_motif_bundle(candidate, "osmium")) is not None
    ]

    same_family_specs = [("pepper", pepper_bundles), ("osmium", osmium_bundles)]
    for family, bundles in same_family_specs:
        for index, first in enumerate(bundles):
            if len(results) >= remaining:
                return results[:remaining]
            for second in bundles[index + 1 :]:
                if len(results) >= remaining:
                    return results[:remaining]
                if first.source_label == second.source_label:
                    continue
                if not _recipe_budget_allows(recipe_budget_controls, "motif_combo", family, results, existing_results):
                    continue
                result = _write_motif_combo_variant(
                    label=f"{family}_motif_combo__{first.source_label}__{second.source_label}",
                    family=family,
                    motifs=[first, second],
                    parent_labels=[first.source_label, second.source_label],
                    recipe="motif_combo",
                )
                if result is not None:
                    results.append(result)

    for pepper_bundle in pepper_bundles:
        if len(results) >= remaining:
            break
        for osmium_bundle in osmium_bundles:
            if len(results) >= remaining:
                break
            if not _recipe_budget_allows(recipe_budget_controls, "mixed_motif_combo", "mixed", results, existing_results):
                continue
            result = _write_mixed_motif_variant(
                label=f"mixed_motif_combo__pepper_{pepper_bundle.source_label}__osmium_{osmium_bundle.source_label}",
                pepper_motifs=[pepper_bundle],
                osmium_motifs=[osmium_bundle],
                parent_labels=[pepper_bundle.source_label, osmium_bundle.source_label],
                recipe="mixed_motif_combo",
            )
            if result is not None:
                results.append(result)

    return results[:remaining]


def _synthesize_ablation_variants(
    registry: Dict[str, CandidateSpec],
    parent_labels: List[str],
    parsed_cache: Dict[str, ParsedCandidate],
    remaining: int,
    recipe_budget_controls: Optional[Dict[str, Any]] = None,
    existing_results: Optional[List[dict]] = None,
) -> List[dict]:
    if remaining <= 0:
        return []

    results: List[dict] = []
    parents = [_parse_candidate(registry[label], parsed_cache) for label in parent_labels]
    parsed_parents = [candidate for candidate in parents if candidate is not None]
    if not parsed_parents:
        return []

    for candidate in parsed_parents:
        if len(results) >= remaining:
            break
        pepper_block = _collect_family_block(candidate, "pepper")
        osmium_block = _collect_family_block(candidate, "osmium")
        if pepper_block is not None and _recipe_budget_allows(
            recipe_budget_controls, "leave_one_sleeve_out", "pepper", results, existing_results
        ):
            result = _write_structural_variant(
                label=f"pepper_leave_one_sleeve_out__{candidate.label}",
                methods=pepper_block,
                import_blocks=list(candidate.import_blocks),
                recipe="leave_one_sleeve_out",
                parent_labels=[candidate.label],
                family="pepper",
                components={"kept_family": "pepper", "ablation_of": candidate.label},
            )
            if result is not None:
                results.append(result)
        if len(results) >= remaining:
            break
        if osmium_block is not None and _recipe_budget_allows(
            recipe_budget_controls, "leave_one_sleeve_out", "osmium", results, existing_results
        ):
            result = _write_structural_variant(
                label=f"osmium_leave_one_sleeve_out__{candidate.label}",
                methods=osmium_block,
                import_blocks=list(candidate.import_blocks),
                recipe="leave_one_sleeve_out",
                parent_labels=[candidate.label],
                family="osmium",
                components={"kept_family": "osmium", "ablation_of": candidate.label},
            )
            if result is not None:
                results.append(result)
        if len(results) >= remaining:
            break
        if pepper_block is not None and _recipe_budget_allows(
            recipe_budget_controls, "replace_only_pepper_leg", "mixed", results, existing_results
        ):
            result = _write_structural_variant(
                label=f"mixed_replace_only_pepper__{candidate.label}",
                methods=pepper_block,
                import_blocks=list(candidate.import_blocks),
                recipe="replace_only_pepper_leg",
                parent_labels=[candidate.label],
                family="mixed",
                components={"replaced_family": "pepper", "ablation_of": candidate.label},
            )
            if result is not None:
                results.append(result)
        if len(results) >= remaining:
            break
        if osmium_block is not None and _recipe_budget_allows(
            recipe_budget_controls, "replace_only_osmium_leg", "mixed", results, existing_results
        ):
            result = _write_structural_variant(
                label=f"mixed_replace_only_osmium__{candidate.label}",
                methods=osmium_block,
                import_blocks=list(candidate.import_blocks),
                recipe="replace_only_osmium_leg",
                parent_labels=[candidate.label],
                family="mixed",
                components={"replaced_family": "osmium", "ablation_of": candidate.label},
            )
            if result is not None:
                results.append(result)

        for family in ("pepper", "osmium"):
            for dependency_name in _direct_family_dependencies(candidate, family):
                if len(results) >= remaining:
                    break
                if not _recipe_budget_allows(recipe_budget_controls, "dependency_ablation", family, results, existing_results):
                    continue
                result = _write_dependency_ablation_variant(candidate, family, dependency_name)
                if result is not None:
                    results.append(result)

        pepper_bundle = _extract_motif_bundle(candidate, "pepper")
        if len(results) >= remaining:
            break
        if pepper_bundle is not None and _recipe_budget_allows(
            recipe_budget_controls, "single_motif_ablation", "pepper", results, existing_results
        ):
            result = _write_motif_combo_variant(
                label=f"pepper_single_motif__{candidate.label}",
                family="pepper",
                motifs=[pepper_bundle],
                parent_labels=[candidate.label],
                recipe="single_motif_ablation",
                components={"single_family": "pepper", "ablation_of": candidate.label},
            )
            if result is not None:
                results.append(result)
        osmium_bundle = _extract_motif_bundle(candidate, "osmium")
        if len(results) >= remaining:
            break
        if osmium_bundle is not None and _recipe_budget_allows(
            recipe_budget_controls, "single_motif_ablation", "osmium", results, existing_results
        ):
            result = _write_motif_combo_variant(
                label=f"osmium_single_motif__{candidate.label}",
                family="osmium",
                motifs=[osmium_bundle],
                parent_labels=[candidate.label],
                recipe="single_motif_ablation",
                components={"single_family": "osmium", "ablation_of": candidate.label},
            )
            if result is not None:
                results.append(result)

    return results[:remaining]


def default_parent_labels(preferred_labels: List[str], fallback_limit: int = 4) -> List[str]:
    registry = load_candidate_registry()
    return _default_parent_labels_for_mode(registry, preferred_labels, fallback_limit, mode="auto")


def default_parent_labels_for_mode(
    preferred_labels: List[str],
    fallback_limit: int = 4,
    mode: str = "auto",
    registry: Optional[Dict[str, CandidateSpec]] = None,
) -> List[str]:
    registry = registry or load_candidate_registry()
    return _default_parent_labels_for_mode(registry, preferred_labels, fallback_limit, mode)


def _default_parent_labels_for_mode(
    registry: Dict[str, CandidateSpec],
    preferred_labels: List[str],
    fallback_limit: int,
    mode: str,
) -> List[str]:
    selected: List[str] = []
    for label in preferred_labels:
        spec = registry.get(label)
        if spec is None or label in selected:
            continue
        selected.append(label)

    if mode in {"auto", "motif_only"}:
        motif_labels = _motif_capable_labels(registry)
        for family in ("pepper", "osmium"):
            for label in motif_labels:
                spec = registry[label]
                if spec.product_family != family or label in selected:
                    continue
                selected.append(label)
                if len([item for item in selected if registry.get(item) and registry[item].product_family == family]) >= 2:
                    break

    family_targets = ("mixed", "pepper", "osmium")
    for family in family_targets:
        for label, spec in registry.items():
            if spec.source == "synthesized" or label in selected:
                continue
            if spec.product_family != family:
                continue
            selected.append(label)
            break

    if selected:
        return selected[: max(fallback_limit, len(selected))]

    for label, spec in registry.items():
        if spec.source == "synthesized":
            continue
        selected.append(label)
        if len(selected) >= fallback_limit:
            break
    return selected


def _motif_capable_labels(registry: Dict[str, CandidateSpec]) -> List[str]:
    cache: Dict[str, ParsedCandidate] = {}
    labels: List[str] = []
    for label, spec in registry.items():
        if spec.source == "synthesized":
            continue
        parsed = _parse_candidate(spec, cache)
        if parsed is None:
            continue
        if _extract_motif_bundle(parsed, "pepper") is not None or _extract_motif_bundle(parsed, "osmium") is not None:
            labels.append(label)
    return labels


def _unique_parent_labels(parent_labels: List[str], registry: Dict[str, CandidateSpec]) -> List[str]:
    unique: List[str] = []
    for label in parent_labels:
        spec = registry.get(label)
        if spec is None or label in unique:
            continue
        unique.append(label)
    return unique


def _recipe_budget_allows(
    controls: Optional[Dict[str, Any]],
    recipe: str,
    family: str,
    results: List[dict],
    existing_results: Optional[List[dict]] = None,
) -> bool:
    if not controls:
        return True
    blocked = {str(item) for item in controls.get("blocked_recipes", [])}
    if recipe in blocked:
        return False
    family_blocked = {
        (str(item.get("recipe")), str(item.get("family")))
        for item in controls.get("blocked_recipe_families", [])
        if isinstance(item, dict)
    }
    if (recipe, family) in family_blocked:
        return False
    max_by_recipe = controls.get("max_by_recipe", {})
    max_by_family = controls.get("max_by_family", {})
    max_by_recipe_family = controls.get("max_by_recipe_family", {})
    already = list(existing_results or []) + list(results)

    def count_where(match_recipe: Optional[str] = None, match_family: Optional[str] = None) -> int:
        count = 0
        for item in already:
            item_recipe = str(item.get("recipe") or "")
            item_family = str(item.get("family") or item.get("product_family") or "")
            if match_recipe is not None and item_recipe != match_recipe:
                continue
            if match_family is not None and item_family != match_family:
                continue
            count += 1
        return count

    recipe_cap = _optional_int(max_by_recipe.get(recipe) if isinstance(max_by_recipe, dict) else None)
    if recipe_cap is not None and count_where(match_recipe=recipe) >= recipe_cap:
        return False
    family_cap = _optional_int(max_by_family.get(family) if isinstance(max_by_family, dict) else None)
    if family_cap is not None and count_where(match_family=family) >= family_cap:
        return False
    if isinstance(max_by_recipe_family, dict):
        pair_cap = _optional_int(max_by_recipe_family.get(f"{recipe}:{family}"))
        if pair_cap is not None and count_where(match_recipe=recipe, match_family=family) >= pair_cap:
            return False
    return True


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _synthesize_structural_variants(
    registry: Dict[str, CandidateSpec],
    parent_labels: List[str],
    parsed_cache: Dict[str, ParsedCandidate],
    remaining: int,
    recipe_budget_controls: Optional[Dict[str, Any]] = None,
    existing_results: Optional[List[dict]] = None,
) -> List[dict]:
    if remaining <= 0:
        return []

    results: List[dict] = []
    parents = [_parse_candidate(registry[label], parsed_cache) for label in parent_labels]
    parsed_parents = [candidate for candidate in parents if candidate is not None]
    if not parsed_parents:
        return []

    pepper_candidates = [candidate for candidate in parsed_parents if _collect_family_block(candidate, "pepper")]
    osmium_candidates = [candidate for candidate in parsed_parents if _collect_family_block(candidate, "osmium")]
    for pepper_candidate in pepper_candidates:
        if len(results) >= remaining:
            break
        pepper_block = _collect_family_block(pepper_candidate, "pepper")
        if pepper_block is None:
            continue
        for osmium_candidate in osmium_candidates:
            if len(results) >= remaining:
                break
            if pepper_candidate.label == osmium_candidate.label:
                continue
            osmium_block = _collect_family_block(osmium_candidate, "osmium")
            if osmium_block is None:
                continue
            if not _recipe_budget_allows(recipe_budget_controls, "cross_product_blend", "mixed", results, existing_results):
                continue
            method_sources = _merge_method_sources(pepper_block, osmium_block)
            if method_sources is None:
                continue
            label = f"mixed_blend__pepper_{pepper_candidate.label}__osmium_{osmium_candidate.label}"
            import_blocks = list(pepper_candidate.import_blocks) + list(osmium_candidate.import_blocks)
            result = _write_structural_variant(
                label=label,
                methods=method_sources,
                import_blocks=import_blocks,
                recipe="cross_product_blend",
                parent_labels=[pepper_candidate.label, osmium_candidate.label],
                family="mixed",
            )
            if result is not None:
                results.append(result)

    for candidate in parsed_parents:
        if len(results) >= remaining:
            break
        for family in ("pepper", "osmium"):
            if len(results) >= remaining:
                break
            block = _collect_family_block(candidate, family)
            if block is None:
                continue
            if candidate.has_method("model_pepper_root") and candidate.has_method("model_osmium"):
                label = f"{family}_isolate__{candidate.label}"
                if not _recipe_budget_allows(recipe_budget_controls, "family_isolate", family, results, existing_results):
                    continue
                result = _write_structural_variant(
                    label=label,
                    methods=block,
                    import_blocks=list(candidate.import_blocks),
                    recipe="family_isolate",
                    parent_labels=[candidate.label],
                    family=family,
                )
                if result is not None:
                    results.append(result)

    return results[:remaining]


def _synthesize_numeric_variants(
    registry: Dict[str, CandidateSpec],
    parent_labels: List[str],
    remaining: int,
    recipe_budget_controls: Optional[Dict[str, Any]] = None,
    existing_results: Optional[List[dict]] = None,
) -> List[dict]:
    if remaining <= 0:
        return []

    results: List[dict] = []
    for parent_label in parent_labels:
        if len(results) >= remaining:
            break
        spec = registry.get(parent_label)
        if spec is None:
            continue
        parent_path = Path(spec.path)
        if not parent_path.exists():
            continue

        source = parent_path.read_text()
        tree = ast.parse(source)
        sites = _mutation_sites(tree)
        for site in sites:
            if len(results) >= remaining:
                break
            mutated = _apply_mutation(tree, site.index, site.replacement)
            if mutated == source:
                continue
            family = _infer_recipe_family(parent_label)
            if not _recipe_budget_allows(recipe_budget_controls, "numeric_mutation", family, results, existing_results):
                continue
            variant_label = f"{parent_label}__mut_{site.descriptor}"
            result = _write_variant_file(
                label=variant_label,
                body=(
                    f"# Synthesized from {parent_label}\n"
                    f"# Recipe: numeric_mutation\n"
                    f"# Mutation: constant[{site.index}] {site.value!r} -> {site.replacement!r}\n\n"
                    f"{mutated}"
                ),
                metadata={
                    "parent_labels": [parent_label],
                    "recipe": "numeric_mutation",
                    "family": _infer_recipe_family(variant_label),
                },
            )
            if result is None:
                continue
            result["mutation"] = {
                "constant_index": site.index,
                "from": site.value,
                "to": site.replacement,
                "descriptor": site.descriptor,
            }
            results.append(result)

    return results[:remaining]


def _parse_candidate(spec: CandidateSpec, cache: Dict[str, ParsedCandidate]) -> Optional[ParsedCandidate]:
    if spec.label in cache:
        return cache[spec.label]

    path = Path(spec.path)
    if not path.exists():
        return None

    source = path.read_text()
    tree = ast.parse(source)
    lines = source.splitlines()
    import_blocks: List[str] = []
    methods: Dict[str, MethodBlock] = {}
    trader_class: Optional[ast.ClassDef] = None

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            import_blocks.append(_slice_source(lines, node))
        elif isinstance(node, ast.ClassDef) and node.name == "Trader":
            trader_class = node

    if trader_class is None:
        return None

    for node in trader_class.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        methods[node.name] = MethodBlock(
            name=node.name,
            source=textwrap.dedent(_slice_source(lines, node)).rstrip(),
            dependencies=tuple(sorted(_self_call_dependencies(node))),
            lineno=node.lineno,
        )

    parsed = ParsedCandidate(
        label=spec.label,
        path=path,
        import_blocks=tuple(import_blocks),
        methods=methods,
    )
    cache[spec.label] = parsed
    return parsed


def _slice_source(lines: List[str], node: ast.AST) -> str:
    start = getattr(node, "lineno", 1) - 1
    end = getattr(node, "end_lineno", start + 1)
    return "\n".join(lines[start:end])


def _self_call_dependencies(node: ast.FunctionDef) -> Set[str]:
    dependencies: Set[str] = set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        if not isinstance(child.func, ast.Attribute):
            continue
        if not isinstance(child.func.value, ast.Name) or child.func.value.id != "self":
            continue
        dependencies.add(child.func.attr)
    return dependencies


def _collect_family_block(candidate: ParsedCandidate, family: str) -> Optional[List[MethodBlock]]:
    model_name = _family_model_name(family)
    if model_name not in candidate.methods:
        return None

    selected: Set[str] = set()

    def visit(method_name: str) -> None:
        if method_name in selected or method_name not in candidate.methods:
            return
        selected.add(method_name)
        for dependency in candidate.methods[method_name].dependencies:
            visit(dependency)

    visit(model_name)

    ordered = [
        candidate.methods[name]
        for name in sorted(selected, key=lambda method_name: candidate.methods[method_name].lineno)
    ]
    return ordered


def _merge_method_sources(first: List[MethodBlock], second: List[MethodBlock]) -> Optional[List[MethodBlock]]:
    merged: Dict[str, MethodBlock] = {block.name: block for block in first}
    for block in second:
        existing = merged.get(block.name)
        if existing is not None and existing.source != block.source:
            return None
        merged[block.name] = block
    return [merged[name] for name in sorted(merged, key=lambda method_name: merged[method_name].lineno)]


def _extract_motif_bundle(candidate: ParsedCandidate, family: str) -> Optional[MotifBundle]:
    model_name = _family_model_name(family)
    method = candidate.methods.get(model_name)
    if method is None:
        return None

    method_ast = _parse_function_source(method.source)
    if method_ast is None or _super_model_call_count(method_ast, model_name) != 1:
        return None

    family_block = _collect_family_block(candidate, family) or []
    dependency_names = [block.name for block in family_block if block.name != model_name]
    rename_map = {
        dependency: _motif_dependency_name(candidate.label, dependency)
        for dependency in dependency_names
        if dependency in candidate.methods
    }
    helper_name = _motif_helper_name(candidate.label, family)
    helper_source = _build_motif_helper_source(helper_name, method_ast, rename_map, model_name)
    if helper_source is None:
        return None

    dependency_sources: List[str] = []
    for dependency in sorted(rename_map, key=lambda name: candidate.methods[name].lineno):
        dependency_ast = _parse_function_source(candidate.methods[dependency].source)
        if dependency_ast is None:
            return None
        renamed_dependency = deepcopy(dependency_ast)
        renamed_dependency.name = rename_map[dependency]
        _rename_self_calls(renamed_dependency, rename_map)
        dependency_sources.append(ast.unparse(ast.fix_missing_locations(renamed_dependency)).rstrip())

    return MotifBundle(
        family=family,
        source_label=candidate.label,
        helper_name=helper_name,
        helper_source=helper_source,
        dependency_sources=tuple(dependency_sources),
        import_blocks=candidate.import_blocks,
        base_lineage=_candidate_base_lineage(candidate.import_blocks),
    )


def _parse_function_source(source: str) -> Optional[ast.FunctionDef]:
    module = ast.parse(textwrap.dedent(source))
    if not module.body or not isinstance(module.body[0], ast.FunctionDef):
        return None
    return module.body[0]


def _family_model_name(family: str) -> str:
    return "model_pepper_root" if family == "pepper" else "model_osmium"


def _is_super_model_call(node: ast.AST, model_name: str) -> bool:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    if node.func.attr != model_name:
        return False
    base = node.func.value
    return isinstance(base, ast.Call) and isinstance(base.func, ast.Name) and base.func.id == "super"


def _super_model_call_count(method_ast: ast.FunctionDef, model_name: str) -> int:
    return sum(1 for node in ast.walk(method_ast) if _is_super_model_call(node, model_name))


def _build_motif_helper_source(
    helper_name: str,
    method_ast: ast.FunctionDef,
    rename_map: Dict[str, str],
    model_name: str,
) -> Optional[str]:
    body = [deepcopy(stmt) for stmt in method_ast.body]
    if not body:
        return None
    body = [_replace_super_model_call(stmt, model_name) for stmt in body]

    helper_args = _helper_arguments(method_ast.args)
    helper_fn = ast.FunctionDef(
        name=helper_name,
        args=helper_args,
        body=body,
        decorator_list=[],
        returns=method_ast.returns,
        type_comment=None,
    )
    if not isinstance(helper_fn.body[-1], ast.Return):
        helper_fn.body.append(ast.Return(value=ast.Name(id="model", ctx=ast.Load())))
    _rename_self_calls(helper_fn, rename_map)
    return ast.unparse(ast.fix_missing_locations(helper_fn)).rstrip()


def _replace_super_model_call(node: ast.AST, model_name: str) -> ast.AST:
    class SuperCallRewriter(ast.NodeTransformer):
        def visit_Call(self, call: ast.Call):  # noqa: N802
            call = self.generic_visit(call)
            if _is_super_model_call(call, model_name):
                return ast.copy_location(ast.Name(id="model", ctx=ast.Load()), call)
            return call

    rewritten = SuperCallRewriter().visit(deepcopy(node))
    return ast.fix_missing_locations(rewritten)


def _helper_arguments(original_args: ast.arguments) -> ast.arguments:
    args = [deepcopy(arg) for arg in original_args.args]
    if not args or args[0].arg != "self":
        return ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="self"), ast.arg(arg="model")],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        )
    rebuilt_args = [deepcopy(args[0]), ast.arg(arg="model")] + [deepcopy(arg) for arg in args[1:]]
    return ast.arguments(
        posonlyargs=[deepcopy(arg) for arg in original_args.posonlyargs],
        args=rebuilt_args,
        vararg=deepcopy(original_args.vararg),
        kwonlyargs=[deepcopy(arg) for arg in original_args.kwonlyargs],
        kw_defaults=[deepcopy(item) for item in original_args.kw_defaults],
        kwarg=deepcopy(original_args.kwarg),
        defaults=[deepcopy(item) for item in original_args.defaults],
    )


def _rename_self_calls(node: ast.AST, rename_map: Dict[str, str]) -> None:
    class Renamer(ast.NodeTransformer):
        def visit_Attribute(self, attr: ast.Attribute):  # noqa: N802
            attr = self.generic_visit(attr)
            if isinstance(attr.value, ast.Name) and attr.value.id == "self" and attr.attr in rename_map:
                attr.attr = rename_map[attr.attr]
            return attr

    Renamer().visit(node)


def _motif_helper_name(label: str, family: str) -> str:
    return f"_motif_{family}_{_safe_label(label)}"


def _motif_dependency_name(label: str, dependency: str) -> str:
    return f"{dependency}__motif_{_safe_label(label)}"


def _safe_label(label: str) -> str:
    safe = []
    for char in label:
        safe.append(char if char.isalnum() or char == "_" else "_")
    return "".join(safe)


def _write_motif_combo_variant(
    label: str,
    family: str,
    motifs: List[MotifBundle],
    parent_labels: List[str],
    recipe: str,
    components: Optional[Dict[str, Any]] = None,
) -> Optional[dict]:
    model_name = "model_pepper_root" if family == "pepper" else "model_osmium"
    base_import = _base_import_for_lineage(_base_lineage_from_motifs(motifs))
    import_lines = _dedupe(
        [
            base_import,
            "from algorithm import ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT, DAY_END_TIMESTAMP, POSITION_LIMITS, MarketSnapshot, ModelOutput",
        ]
        + _sanitized_import_lines([block for motif in motifs for block in motif.import_blocks])
    )
    helper_sources = _dedupe([source for motif in motifs for source in motif.dependency_sources] + [motif.helper_source for motif in motifs])
    model_source = _motif_combo_model_source(model_name, [motif.helper_name for motif in motifs])
    body = (
        f"# Synthesized from {', '.join(parent_labels)}\n"
        f"# Recipe: {recipe}\n"
        f"# Family: {family}\n\n"
        f"{'\n'.join(import_lines)}\n\n\n"
        f"class Trader(BaseTrader):\n"
        f"{textwrap.indent(chr(10).join(helper_sources + [model_source]), '    ')}\n"
    )
    result = _write_variant_file(
        label=label,
        body=body,
        metadata={
            "parent_labels": parent_labels,
            "recipe": recipe,
            "family": family,
            "components": components or {
                "motif_sources": [motif.source_label for motif in motifs],
                "families": [family],
            },
        },
    )
    if result is None:
        return None
    smoke = _motif_contract_summary(
        Path(result["path"]),
        expected_models=[model_name],
        helper_names=[motif.helper_name for motif in motifs],
    )
    if not smoke["pass"]:
        Path(result["path"]).unlink(missing_ok=True)
        return None
    result["motif_smoke"] = smoke
    result["motif_count"] = len(motifs)
    return result


def _write_mixed_motif_variant(
    label: str,
    pepper_motifs: List[MotifBundle],
    osmium_motifs: List[MotifBundle],
    parent_labels: List[str],
    recipe: str,
    components: Optional[Dict[str, Any]] = None,
) -> Optional[dict]:
    base_import = _base_import_for_lineage(_base_lineage_from_motifs(pepper_motifs + osmium_motifs))
    import_lines = _dedupe(
        [
            base_import,
            "from algorithm import ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT, DAY_END_TIMESTAMP, POSITION_LIMITS, MarketSnapshot, ModelOutput",
        ]
        + _sanitized_import_lines([block for motif in (pepper_motifs + osmium_motifs) for block in motif.import_blocks])
    )
    helper_sources = _dedupe(
        [source for motif in (pepper_motifs + osmium_motifs) for source in motif.dependency_sources]
        + [motif.helper_source for motif in (pepper_motifs + osmium_motifs)]
    )
    model_sources = [
        _motif_combo_model_source("model_pepper_root", [motif.helper_name for motif in pepper_motifs]),
        _motif_combo_model_source("model_osmium", [motif.helper_name for motif in osmium_motifs]),
    ]
    body = (
        f"# Synthesized from {', '.join(parent_labels)}\n"
        f"# Recipe: {recipe}\n"
        f"# Family: mixed\n\n"
        f"{'\n'.join(import_lines)}\n\n\n"
        f"class Trader(BaseTrader):\n"
        f"{textwrap.indent(chr(10).join(helper_sources + model_sources), '    ')}\n"
    )
    result = _write_variant_file(
        label=label,
        body=body,
        metadata={
            "parent_labels": parent_labels,
            "recipe": recipe,
            "family": "mixed",
            "components": components
            or {
                "motif_sources": [motif.source_label for motif in (pepper_motifs + osmium_motifs)],
                "families": ["pepper", "osmium"],
            },
        },
    )
    if result is None:
        return None
    smoke = _motif_contract_summary(
        Path(result["path"]),
        expected_models=["model_pepper_root", "model_osmium"],
        helper_names=[motif.helper_name for motif in (pepper_motifs + osmium_motifs)],
    )
    if not smoke["pass"]:
        Path(result["path"]).unlink(missing_ok=True)
        return None
    result["motif_smoke"] = smoke
    result["motif_count"] = len(pepper_motifs) + len(osmium_motifs)
    return result


def _motif_combo_model_source(model_name: str, helper_names: List[str]) -> str:
    lines = [
        f"def {model_name}(self, timestamp, snapshot, position, trader_state):",
        f"    model = super().{model_name}(timestamp, snapshot, position, trader_state)",
    ]
    for helper_name in helper_names:
        lines.append(f"    model = self.{helper_name}(model, timestamp, snapshot, position, trader_state)")
    lines.append("    return model")
    return "\n".join(lines)


def _motif_contract_summary(path: Path, expected_models: List[str], helper_names: List[str]) -> Dict[str, object]:
    source = path.read_text()
    tree = ast.parse(source)
    trader_class = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Trader"),
        None,
    )
    if trader_class is None:
        return {"pass": False, "reason": "Missing Trader class."}

    methods = {
        node.name: node
        for node in trader_class.body
        if isinstance(node, ast.FunctionDef)
    }
    missing_helpers = [name for name in helper_names if name not in methods]
    if missing_helpers:
        return {"pass": False, "reason": f"Missing motif helpers: {missing_helpers}"}

    model_checks: Dict[str, Dict[str, int]] = {}
    for model_name in expected_models:
        method = methods.get(model_name)
        if method is None:
            return {"pass": False, "reason": f"Missing model method {model_name}."}
        super_calls = 0
        helper_calls = 0
        for node in ast.walk(method):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == model_name
                    and isinstance(node.func.value, ast.Call)
                    and isinstance(node.func.value.func, ast.Name)
                    and node.func.value.func.id == "super"
                ):
                    super_calls += 1
                if (
                    isinstance(node.func.value, ast.Attribute)
                    or (isinstance(node.func.value, ast.Name) and node.func.value.id == "self")
                ) and node.func.attr in helper_names:
                    helper_calls += 1
        model_checks[model_name] = {"super_calls": super_calls, "helper_calls": helper_calls}
        if super_calls != 1:
            return {"pass": False, "reason": f"{model_name} has {super_calls} super calls."}

    return {
        "pass": True,
        "expected_models": expected_models,
        "helper_names": helper_names,
        "model_checks": model_checks,
    }


def _candidate_base_lineage(import_blocks: Tuple[str, ...]) -> str:
    return _base_lineage_from_import_blocks(list(import_blocks))


def _base_lineage_from_motifs(motifs: List[MotifBundle]) -> str:
    lineages = {motif.base_lineage for motif in motifs}
    if "stable_osmium" in lineages:
        return "stable_osmium"
    return "anchor"


def _base_lineage_from_import_blocks(import_blocks: List[str]) -> str:
    for block in import_blocks:
        if "algorithm_osmium_stable_challenger" in block:
            return "stable_osmium"
    return "anchor"


def _base_import_for_lineage(lineage: str) -> str:
    if lineage == "stable_osmium":
        return "from algorithm_osmium_stable_challenger import Trader as BaseTrader"
    return "from algorithm import Trader as BaseTrader"


def _sanitized_import_lines(import_blocks: List[str]) -> List[str]:
    lines: List[str] = []
    for block in import_blocks:
        sanitized = _sanitize_import_block(block)
        if sanitized:
            lines.extend(sanitized)
    return lines


def _sanitize_import_block(block: str) -> List[str]:
    try:
        module = ast.parse(block)
    except SyntaxError:
        text = block.strip()
        if "Trader as BaseTrader" in text:
            return []
        return [text] if text else []

    sanitized: List[str] = []
    for node in module.body:
        if isinstance(node, ast.ImportFrom):
            names = [
                alias for alias in node.names
                if not (alias.name == "Trader" and alias.asname == "BaseTrader")
            ]
            if not names:
                continue
            cloned = deepcopy(node)
            cloned.names = names
            sanitized.append(ast.unparse(ast.fix_missing_locations(cloned)).strip())
        elif isinstance(node, ast.Import):
            names = [alias for alias in node.names if alias.asname != "BaseTrader"]
            if not names:
                continue
            cloned = deepcopy(node)
            cloned.names = names
            sanitized.append(ast.unparse(ast.fix_missing_locations(cloned)).strip())
        else:
            text = ast.unparse(ast.fix_missing_locations(deepcopy(node))).strip()
            if text:
                sanitized.append(text)
    return sanitized


def _write_structural_variant(
    label: str,
    methods: List[MethodBlock],
    import_blocks: List[str],
    recipe: str,
    parent_labels: List[str],
    family: str,
    components: Optional[Dict[str, Any]] = None,
) -> Optional[dict]:
    if not methods:
        return None

    base_import = _base_import_for_lineage(_base_lineage_from_import_blocks(import_blocks))
    import_lines = _dedupe(
        [
            base_import,
            "from algorithm import ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT, DAY_END_TIMESTAMP, POSITION_LIMITS, MarketSnapshot, ModelOutput",
        ]
        + _sanitized_import_lines(import_blocks)
    )
    method_body = "\n\n".join(textwrap.indent(block.source, "    ") for block in methods)
    body = (
        f"# Synthesized from {', '.join(parent_labels)}\n"
        f"# Recipe: {recipe}\n"
        f"# Family: {family}\n\n"
        f"{'\n'.join(import_lines)}\n\n\n"
        f"class Trader(BaseTrader):\n"
        f"{method_body}\n"
    )
    return _write_variant_file(
        label=label,
        body=body,
        metadata={
            "parent_labels": parent_labels,
            "recipe": recipe,
            "family": family,
            "components": components or {"method_names": [block.name for block in methods]},
        },
    )


def _write_pepper_carry_exit_variant(candidate: ParsedCandidate) -> Optional[dict]:
    base_import = _base_import_for_lineage(_candidate_base_lineage(candidate.import_blocks))
    body = (
        f"# Synthesized from {candidate.label}\n"
        f"# Recipe: pepper_carry_exit\n"
        f"# Family: pepper\n\n"
        f"{base_import}\n"
        f"from algorithm import INTARIAN_PEPPER_ROOT, ModelOutput\n\n\n"
        f"class Trader(BaseTrader):\n"
        f"    def model_pepper_root(self, timestamp, snapshot, position, trader_state):\n"
        f"        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)\n"
        f"        progress = self.progress(timestamp)\n"
        f"        volatility = max(float(getattr(model, 'volatility', 1.0)), 1.0)\n"
        f"        alpha = float(getattr(model, 'alpha', 0.0))\n"
        f"        carry_signal = self.clamp(alpha / volatility, -1.0, 1.0)\n"
        f"        exit_factor = 0.0\n"
        f"        if progress > 0.74:\n"
        f"            exit_factor = self.clamp((progress - 0.74) / 0.24, 0.0, 1.0)\n"
        f"        carry_floor = int(round(max(0.0, 10.0 * carry_signal) * (1.0 - exit_factor)))\n"
        f"        target = int(round(float(model.target_position) * (1.0 - 0.45 * exit_factor)))\n"
        f"        if carry_signal > 0.12 and progress < 0.88:\n"
        f"            target = max(target, carry_floor)\n"
        f"        if exit_factor > 0.0 and position > target:\n"
        f"            target = min(target, max(0, position - int(round(6.0 + 10.0 * exit_factor))))\n"
        f"        ceiling = min(int(model.inventory_ceiling), max(target + 8, 16))\n"
        f"        floor = min(int(model.inventory_floor), carry_floor)\n"
        f"        buy_threshold = float(model.buy_threshold) + 0.25 * exit_factor\n"
        f"        sell_threshold = max(0.15, float(model.sell_threshold) - 0.35 * exit_factor)\n"
        f"        clear_sell = max(0.05, float(model.clear_sell_threshold) - 0.50 * exit_factor)\n"
        f"        return ModelOutput(\n"
        f"            fair_value=model.fair_value,\n"
        f"            alpha=model.alpha,\n"
        f"            volatility=model.volatility,\n"
        f"            target_position=target,\n"
        f"            inventory_floor=floor,\n"
        f"            inventory_ceiling=ceiling,\n"
        f"            buy_threshold=buy_threshold,\n"
        f"            sell_threshold=sell_threshold,\n"
        f"            clear_buy_threshold=model.clear_buy_threshold,\n"
        f"            clear_sell_threshold=clear_sell,\n"
        f"            bid_edge=model.bid_edge,\n"
        f"            ask_edge=max(0.4, model.ask_edge - 0.20 * exit_factor),\n"
        f"            passive_size=max(1, int(round(model.passive_size * (1.0 - 0.35 * exit_factor)))),\n"
        f"            take_size=max(1, int(round(model.take_size * (1.0 + 0.50 * exit_factor)))),\n"
        f"            inventory_aversion=model.inventory_aversion * (1.0 + 0.35 * exit_factor),\n"
        f"            buy_toxicity=model.buy_toxicity + 0.20 * exit_factor,\n"
        f"            sell_toxicity=max(0.0, model.sell_toxicity - 0.25 * exit_factor),\n"
        f"            quote_bias=model.quote_bias - 0.20 * exit_factor,\n"
        f"        )\n"
    )
    return _write_variant_file(
        label=f"pepper_carry_exit__{candidate.label}",
        body=body,
        metadata={
            "parent_labels": [candidate.label],
            "recipe": "pepper_carry_exit",
            "family": "pepper",
            "campaign_id": "pepper_continuation_carry_exit",
            "components": {
                "template": "pepper_carry_exit",
                "base_parent": candidate.label,
                "mechanics": ["late_inventory_exit", "carry_floor_decay", "sell_threshold_release"],
            },
        },
    )


def _write_pepper_adverse_selection_exit_variant(candidate: ParsedCandidate) -> Optional[dict]:
    base_import = _base_import_for_lineage(_candidate_base_lineage(candidate.import_blocks))
    body = (
        f"# Synthesized from {candidate.label}\n"
        f"# Recipe: pepper_adverse_selection_exit\n"
        f"# Family: pepper\n\n"
        f"{base_import}\n"
        f"from algorithm import INTARIAN_PEPPER_ROOT, ModelOutput\n\n\n"
        f"class Trader(BaseTrader):\n"
        f"    def model_pepper_root(self, timestamp, snapshot, position, trader_state):\n"
        f"        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)\n"
        f"        alpha = float(getattr(model, 'alpha', 0.0))\n"
        f"        volatility = max(float(getattr(model, 'volatility', 1.0)), 1.0)\n"
        f"        spread = float(getattr(snapshot, 'spread', 1.0) or 1.0)\n"
        f"        signal = self.clamp(alpha / volatility, -1.0, 1.0)\n"
        f"        adverse = self.clamp((spread - 3.0) / 12.0 + max(0.0, -signal) * 0.6, 0.0, 1.0)\n"
        f"        exit_pressure = adverse * self.clamp(abs(position) / 50.0, 0.0, 1.0)\n"
        f"        target = int(round(float(model.target_position) * (1.0 - 0.55 * exit_pressure)))\n"
        f"        if position > 0 and signal < -0.08:\n"
        f"            target = min(target, max(0, position - int(round(4.0 + 12.0 * adverse))))\n"
        f"        return ModelOutput(\n"
        f"            fair_value=model.fair_value - 0.15 * adverse,\n"
        f"            alpha=model.alpha,\n"
        f"            volatility=model.volatility,\n"
        f"            target_position=target,\n"
        f"            inventory_floor=model.inventory_floor,\n"
        f"            inventory_ceiling=max(int(model.inventory_floor), int(round(model.inventory_ceiling * (1.0 - 0.25 * adverse)))),\n"
        f"            buy_threshold=float(model.buy_threshold) + 0.35 * adverse,\n"
        f"            sell_threshold=max(0.05, float(model.sell_threshold) - 0.45 * adverse),\n"
        f"            clear_buy_threshold=model.clear_buy_threshold,\n"
        f"            clear_sell_threshold=max(0.05, float(model.clear_sell_threshold) - 0.55 * adverse),\n"
        f"            bid_edge=model.bid_edge + 0.25 * adverse,\n"
        f"            ask_edge=max(0.1, model.ask_edge - 0.20 * adverse),\n"
        f"            passive_size=max(1, int(round(model.passive_size * (1.0 - 0.55 * adverse)))),\n"
        f"            take_size=max(1, int(round(model.take_size * (1.0 + 0.75 * exit_pressure)))),\n"
        f"            inventory_aversion=model.inventory_aversion * (1.0 + 0.75 * adverse),\n"
        f"            buy_toxicity=model.buy_toxicity + 0.45 * adverse,\n"
        f"            sell_toxicity=max(0.0, model.sell_toxicity - 0.20 * adverse),\n"
        f"            quote_bias=model.quote_bias - 0.25 * adverse,\n"
        f"        )\n"
    )
    return _write_variant_file(
        label=f"pepper_adverse_selection_exit__{candidate.label}",
        body=body,
        metadata={
            "parent_labels": [candidate.label],
            "recipe": "pepper_adverse_selection_exit",
            "family": "pepper",
            "campaign_id": "pepper_adverse_selection_exit",
            "components": {
                "template": "pepper_adverse_selection_exit",
                "base_parent": candidate.label,
                "mechanics": ["spread_adverse_filter", "long_exit_pressure", "passive_size_cut"],
            },
        },
    )


def _write_pepper_inventory_carry_continuation_variant(candidate: ParsedCandidate) -> Optional[dict]:
    base_import = _base_import_for_lineage(_candidate_base_lineage(candidate.import_blocks))
    body = (
        f"# Synthesized from {candidate.label}\n"
        f"# Recipe: pepper_inventory_carry_continuation\n"
        f"# Family: pepper\n\n"
        f"{base_import}\n"
        f"from algorithm import INTARIAN_PEPPER_ROOT, ModelOutput\n\n\n"
        f"class Trader(BaseTrader):\n"
        f"    def model_pepper_root(self, timestamp, snapshot, position, trader_state):\n"
        f"        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)\n"
        f"        progress = self.progress(timestamp)\n"
        f"        alpha = float(getattr(model, 'alpha', 0.0))\n"
        f"        volatility = max(float(getattr(model, 'volatility', 1.0)), 1.0)\n"
        f"        carry = self.clamp(alpha / volatility, -1.0, 1.0)\n"
        f"        continuation = self.clamp((0.86 - progress) / 0.36, 0.0, 1.0) * max(0.0, carry)\n"
        f"        target = int(round(float(model.target_position) + 10.0 * continuation))\n"
        f"        floor = min(int(model.inventory_floor), int(round(6.0 * continuation)))\n"
        f"        ceiling = max(int(model.inventory_ceiling), target + int(round(6.0 * continuation)))\n"
        f"        return ModelOutput(\n"
        f"            fair_value=model.fair_value + 0.10 * continuation,\n"
        f"            alpha=model.alpha,\n"
        f"            volatility=model.volatility,\n"
        f"            target_position=target,\n"
        f"            inventory_floor=floor,\n"
        f"            inventory_ceiling=ceiling,\n"
        f"            buy_threshold=max(0.05, float(model.buy_threshold) - 0.25 * continuation),\n"
        f"            sell_threshold=float(model.sell_threshold) + 0.15 * continuation,\n"
        f"            clear_buy_threshold=max(0.05, float(model.clear_buy_threshold) - 0.15 * continuation),\n"
        f"            clear_sell_threshold=model.clear_sell_threshold,\n"
        f"            bid_edge=max(0.1, model.bid_edge - 0.15 * continuation),\n"
        f"            ask_edge=model.ask_edge + 0.15 * continuation,\n"
        f"            passive_size=max(1, int(round(model.passive_size * (1.0 + 0.30 * continuation)))),\n"
        f"            take_size=max(1, int(round(model.take_size * (1.0 + 0.20 * continuation)))),\n"
        f"            inventory_aversion=max(0.05, model.inventory_aversion * (1.0 - 0.20 * continuation)),\n"
        f"            buy_toxicity=max(0.0, model.buy_toxicity - 0.15 * continuation),\n"
        f"            sell_toxicity=model.sell_toxicity + 0.10 * continuation,\n"
        f"            quote_bias=model.quote_bias + 0.20 * continuation,\n"
        f"        )\n"
    )
    return _write_variant_file(
        label=f"pepper_inventory_carry_continuation__{candidate.label}",
        body=body,
        metadata={
            "parent_labels": [candidate.label],
            "recipe": "pepper_inventory_carry_continuation",
            "family": "pepper",
            "campaign_id": "pepper_inventory_carry_continuation",
            "components": {
                "template": "pepper_inventory_carry_continuation",
                "base_parent": candidate.label,
                "mechanics": ["positive_carry_floor", "early_midday_continuation", "reduced_inventory_aversion"],
            },
        },
    )


def _write_osmium_execution_first_variant(candidate: ParsedCandidate) -> Optional[dict]:
    base_import = _base_import_for_lineage(_candidate_base_lineage(candidate.import_blocks))
    body = (
        f"# Synthesized from {candidate.label}\n"
        f"# Recipe: osmium_execution_first\n"
        f"# Family: osmium\n\n"
        f"{base_import}\n"
        f"from algorithm import ASH_COATED_OSMIUM, ModelOutput\n\n\n"
        f"class Trader(BaseTrader):\n"
        f"    def model_osmium(self, timestamp, snapshot, position, trader_state):\n"
        f"        model = super().model_osmium(timestamp, snapshot, position, trader_state)\n"
        f"        spread = float(getattr(snapshot, 'spread', 2.0) or 2.0)\n"
        f"        one_sided = int(getattr(snapshot, 'one_sided', 0) or 0)\n"
        f"        alpha = float(getattr(model, 'alpha', 0.0))\n"
        f"        volatility = max(float(getattr(model, 'volatility', 1.0)), 1.0)\n"
        f"        signal = self.clamp(alpha / volatility, -1.0, 1.0)\n"
        f"        execution_window = 1.0 if spread <= 18.0 and one_sided == 0 else 0.45\n"
        f"        urgency = self.clamp(abs(signal) * execution_window, 0.0, 1.0)\n"
        f"        target = int(round(float(model.target_position) + 7.0 * signal * urgency))\n"
        f"        target = int(self.clamp(target, int(model.inventory_floor), int(model.inventory_ceiling)))\n"
        f"        buy_threshold = max(0.05, float(model.buy_threshold) - 0.35 * urgency if signal > 0 else float(model.buy_threshold))\n"
        f"        sell_threshold = max(0.05, float(model.sell_threshold) - 0.35 * urgency if signal < 0 else float(model.sell_threshold))\n"
        f"        take_size = max(1, int(round(float(model.take_size) * (1.0 + 0.80 * urgency))))\n"
        f"        passive_size = max(1, int(round(float(model.passive_size) * (1.0 - 0.25 * urgency))))\n"
        f"        quote_bias = float(model.quote_bias) + 0.25 * signal * urgency\n"
        f"        return ModelOutput(\n"
        f"            fair_value=model.fair_value + 0.20 * signal * urgency,\n"
        f"            alpha=model.alpha,\n"
        f"            volatility=model.volatility,\n"
        f"            target_position=target,\n"
        f"            inventory_floor=model.inventory_floor,\n"
        f"            inventory_ceiling=model.inventory_ceiling,\n"
        f"            buy_threshold=buy_threshold,\n"
        f"            sell_threshold=sell_threshold,\n"
        f"            clear_buy_threshold=max(0.05, model.clear_buy_threshold - 0.20 * urgency),\n"
        f"            clear_sell_threshold=max(0.05, model.clear_sell_threshold - 0.20 * urgency),\n"
        f"            bid_edge=max(0.1, model.bid_edge - 0.15 * urgency if signal > 0 else model.bid_edge),\n"
        f"            ask_edge=max(0.1, model.ask_edge - 0.15 * urgency if signal < 0 else model.ask_edge),\n"
        f"            passive_size=passive_size,\n"
        f"            take_size=take_size,\n"
        f"            inventory_aversion=model.inventory_aversion,\n"
        f"            buy_toxicity=max(0.0, model.buy_toxicity - 0.15 * urgency if signal > 0 else model.buy_toxicity),\n"
        f"            sell_toxicity=max(0.0, model.sell_toxicity - 0.15 * urgency if signal < 0 else model.sell_toxicity),\n"
        f"            quote_bias=quote_bias,\n"
        f"        )\n"
    )
    return _write_variant_file(
        label=f"osmium_execution_first__{candidate.label}",
        body=body,
        metadata={
            "parent_labels": [candidate.label],
            "recipe": "osmium_execution_first",
            "family": "osmium",
            "campaign_id": "osmium_execution_first",
            "components": {
                "template": "osmium_execution_first",
                "base_parent": candidate.label,
                "mechanics": ["threshold_compression", "take_size_urgency", "same_direction_quote_bias"],
            },
        },
    )


def _write_osmium_spread_state_taker_timing_variant(candidate: ParsedCandidate) -> Optional[dict]:
    base_import = _base_import_for_lineage(_candidate_base_lineage(candidate.import_blocks))
    body = (
        f"# Synthesized from {candidate.label}\n"
        f"# Recipe: osmium_spread_state_taker_timing\n"
        f"# Family: osmium\n\n"
        f"{base_import}\n"
        f"from algorithm import ASH_COATED_OSMIUM, ModelOutput\n\n\n"
        f"class Trader(BaseTrader):\n"
        f"    def model_osmium(self, timestamp, snapshot, position, trader_state):\n"
        f"        model = super().model_osmium(timestamp, snapshot, position, trader_state)\n"
        f"        spread = float(getattr(snapshot, 'spread', 2.0) or 2.0)\n"
        f"        alpha = float(getattr(model, 'alpha', 0.0))\n"
        f"        volatility = max(float(getattr(model, 'volatility', 1.0)), 1.0)\n"
        f"        signal = self.clamp(alpha / volatility, -1.0, 1.0)\n"
        f"        tight = self.clamp((16.0 - spread) / 12.0, 0.0, 1.0)\n"
        f"        timing = tight * self.clamp(abs(signal), 0.0, 1.0)\n"
        f"        target = int(round(float(model.target_position) + 5.0 * signal * timing))\n"
        f"        return ModelOutput(\n"
        f"            fair_value=model.fair_value + 0.12 * signal * timing,\n"
        f"            alpha=model.alpha,\n"
        f"            volatility=model.volatility,\n"
        f"            target_position=target,\n"
        f"            inventory_floor=model.inventory_floor,\n"
        f"            inventory_ceiling=model.inventory_ceiling,\n"
        f"            buy_threshold=max(0.05, float(model.buy_threshold) - (0.30 * timing if signal > 0 else 0.0)),\n"
        f"            sell_threshold=max(0.05, float(model.sell_threshold) - (0.30 * timing if signal < 0 else 0.0)),\n"
        f"            clear_buy_threshold=max(0.05, model.clear_buy_threshold - 0.10 * timing),\n"
        f"            clear_sell_threshold=max(0.05, model.clear_sell_threshold - 0.10 * timing),\n"
        f"            bid_edge=max(0.1, model.bid_edge - (0.18 * timing if signal > 0 else 0.0)),\n"
        f"            ask_edge=max(0.1, model.ask_edge - (0.18 * timing if signal < 0 else 0.0)),\n"
        f"            passive_size=max(1, int(round(model.passive_size * (1.0 - 0.15 * timing)))),\n"
        f"            take_size=max(1, int(round(model.take_size * (1.0 + 0.90 * timing)))),\n"
        f"            inventory_aversion=model.inventory_aversion,\n"
        f"            buy_toxicity=max(0.0, model.buy_toxicity - (0.10 * timing if signal > 0 else 0.0)),\n"
        f"            sell_toxicity=max(0.0, model.sell_toxicity - (0.10 * timing if signal < 0 else 0.0)),\n"
        f"            quote_bias=model.quote_bias + 0.20 * signal * timing,\n"
        f"        )\n"
    )
    return _write_variant_file(
        label=f"osmium_spread_state_taker_timing__{candidate.label}",
        body=body,
        metadata={
            "parent_labels": [candidate.label],
            "recipe": "osmium_spread_state_taker_timing",
            "family": "osmium",
            "campaign_id": "osmium_spread_state_taker_timing",
            "components": {
                "template": "osmium_spread_state_taker_timing",
                "base_parent": candidate.label,
                "mechanics": ["tight_spread_taker_timing", "signal_direction_threshold_cut", "urgency_take_size"],
            },
        },
    )


def _write_osmium_passive_to_taker_flip_variant(candidate: ParsedCandidate) -> Optional[dict]:
    base_import = _base_import_for_lineage(_candidate_base_lineage(candidate.import_blocks))
    body = (
        f"# Synthesized from {candidate.label}\n"
        f"# Recipe: osmium_passive_to_taker_flip\n"
        f"# Family: osmium\n\n"
        f"{base_import}\n"
        f"from algorithm import ASH_COATED_OSMIUM, ModelOutput\n\n\n"
        f"class Trader(BaseTrader):\n"
        f"    def model_osmium(self, timestamp, snapshot, position, trader_state):\n"
        f"        model = super().model_osmium(timestamp, snapshot, position, trader_state)\n"
        f"        alpha = float(getattr(model, 'alpha', 0.0))\n"
        f"        volatility = max(float(getattr(model, 'volatility', 1.0)), 1.0)\n"
        f"        signal = self.clamp(alpha / volatility, -1.0, 1.0)\n"
        f"        inventory_drag = self.clamp(abs(position) / 50.0, 0.0, 1.0)\n"
        f"        flip = self.clamp(abs(signal) * (1.0 - 0.35 * inventory_drag), 0.0, 1.0)\n"
        f"        target = int(round(float(model.target_position) + 8.0 * signal * flip))\n"
        f"        return ModelOutput(\n"
        f"            fair_value=model.fair_value + 0.18 * signal * flip,\n"
        f"            alpha=model.alpha,\n"
        f"            volatility=model.volatility,\n"
        f"            target_position=target,\n"
        f"            inventory_floor=model.inventory_floor,\n"
        f"            inventory_ceiling=model.inventory_ceiling,\n"
        f"            buy_threshold=max(0.05, float(model.buy_threshold) - (0.25 * flip if signal > 0 else 0.0)),\n"
        f"            sell_threshold=max(0.05, float(model.sell_threshold) - (0.25 * flip if signal < 0 else 0.0)),\n"
        f"            clear_buy_threshold=max(0.05, model.clear_buy_threshold - (0.20 * flip if signal > 0 else 0.0)),\n"
        f"            clear_sell_threshold=max(0.05, model.clear_sell_threshold - (0.20 * flip if signal < 0 else 0.0)),\n"
        f"            bid_edge=max(0.1, model.bid_edge - (0.20 * flip if signal > 0 else 0.0)),\n"
        f"            ask_edge=max(0.1, model.ask_edge - (0.20 * flip if signal < 0 else 0.0)),\n"
        f"            passive_size=max(1, int(round(model.passive_size * (1.0 - 0.60 * flip)))),\n"
        f"            take_size=max(1, int(round(model.take_size * (1.0 + 1.10 * flip)))),\n"
        f"            inventory_aversion=model.inventory_aversion * (1.0 + 0.15 * inventory_drag),\n"
        f"            buy_toxicity=max(0.0, model.buy_toxicity - (0.20 * flip if signal > 0 else 0.0)),\n"
        f"            sell_toxicity=max(0.0, model.sell_toxicity - (0.20 * flip if signal < 0 else 0.0)),\n"
        f"            quote_bias=model.quote_bias + 0.30 * signal * flip,\n"
        f"        )\n"
    )
    return _write_variant_file(
        label=f"osmium_passive_to_taker_flip__{candidate.label}",
        body=body,
        metadata={
            "parent_labels": [candidate.label],
            "recipe": "osmium_passive_to_taker_flip",
            "family": "osmium",
            "campaign_id": "osmium_passive_to_taker_flip",
            "components": {
                "template": "osmium_passive_to_taker_flip",
                "base_parent": candidate.label,
                "mechanics": ["passive_size_reduction", "directional_take_flip", "inventory_drag_limit"],
            },
        },
    )


def _write_variant_file(label: str, body: str, metadata: Dict[str, object]) -> Optional[dict]:
    variant_path = generated_candidate_path_for_label(label)
    durable_metadata = _durable_metadata(label, metadata, body)
    serialized_body = _with_candidate_headers(label, durable_metadata, body)
    try:
        variant_path.write_text(serialized_body)
        compile(serialized_body, str(variant_path), "exec")
    except (OSError, SyntaxError, ValueError):
        variant_path.unlink(missing_ok=True)
        return None
    return {
        "label": label,
        "path": str(variant_path),
        **durable_metadata,
    }


def _dedupe(values: List[str]) -> List[str]:
    seen: Set[str] = set()
    ordered: List[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _with_candidate_headers(label: str, metadata: Dict[str, object], body: str) -> str:
    header = candidate_label_header(label)
    metadata_header = candidate_metadata_header(metadata)
    existing = body
    if existing.startswith(header):
        existing = existing[len(header) :]
    current_metadata = candidate_metadata_for_path(generated_candidate_path_for_label(label)) if generated_candidate_path_for_label(label).exists() else {}
    if current_metadata and existing.startswith(candidate_metadata_header(current_metadata)):
        existing = existing[len(candidate_metadata_header(current_metadata)) :]
    return header + metadata_header + existing


def _durable_metadata(label: str, metadata: Dict[str, object], body: str) -> Dict[str, object]:
    parent_labels = [str(item) for item in metadata.get("parent_labels", []) if item]
    components = metadata.get("components", {})
    semantic_fingerprint = _semantic_fingerprint(label, parent_labels, metadata, body)
    normalized = {
        "family": str(metadata.get("family") or _infer_recipe_family(label)),
        "recipe": str(metadata.get("recipe") or "synthesized"),
        "parent_labels": parent_labels,
        "components": components if isinstance(components, dict) else {},
        "semantic_fingerprint": semantic_fingerprint,
        "semantic_fingerprint_version": 2,
        "clone_cluster_id": _clone_cluster_id(parent_labels, metadata, semantic_fingerprint),
        "clone_cluster_version": 2,
        "lineage_key": _lineage_key(parent_labels, metadata),
        "lineage_version": 1,
    }
    if "ablation_of" in metadata:
        normalized["ablation_of"] = metadata["ablation_of"]
    elif isinstance(components, dict) and components.get("ablation_of"):
        normalized["ablation_of"] = components.get("ablation_of")
    if metadata.get("campaign_id"):
        normalized["campaign_id"] = str(metadata.get("campaign_id"))
    return normalized


def _semantic_fingerprint(label: str, parent_labels: List[str], metadata: Dict[str, object], body: str) -> str:
    payload = {
        "recipe": metadata.get("recipe"),
        "family": metadata.get("family"),
        "components": _normalize_semantic_components(label, parent_labels, metadata.get("components", {})),
        "structure": _canonical_semantic_structure(body),
    }
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def _clone_cluster_id(parent_labels: List[str], metadata: Dict[str, object], semantic_fingerprint: str) -> str:
    payload = {
        "recipe": metadata.get("recipe"),
        "family": metadata.get("family"),
        "parent_count": len(parent_labels),
        "semantic_fingerprint": semantic_fingerprint,
    }
    return f"cluster_{hashlib.sha1(_stable_json(payload).encode('utf-8')).hexdigest()[:16]}"


def _lineage_key(parent_labels: List[str], metadata: Dict[str, object]) -> str:
    payload = {
        "recipe": metadata.get("recipe"),
        "family": metadata.get("family"),
        "parents": sorted(parent_labels),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _infer_recipe_family(label: str) -> str:
    lowered = label.lower()
    if label.startswith("round4_") or "round4" in lowered:
        return "round4"
    if label.startswith("round3_") or "round3" in lowered:
        return "round3"
    if "pepper" in lowered and "osmium" in lowered:
        return "mixed"
    if "pepper" in lowered:
        return "pepper"
    if "osmium" in lowered:
        return "osmium"
    return "mixed"


def _mutation_sites(tree: ast.AST) -> List[MutationSite]:
    sites: List[MutationSite] = []
    counter = 0
    seen_descriptors: Set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue
        if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
            continue
        current_index = counter
        counter += 1
        for sweep_index, replacement in enumerate(_mutated_values(node.value)):
            descriptor = _descriptor(current_index, node.value, replacement, sweep_index)
            if descriptor in seen_descriptors:
                continue
            seen_descriptors.add(descriptor)
            sites.append(
                MutationSite(
                    index=current_index,
                    value=node.value,
                    replacement=replacement,
                    descriptor=descriptor,
                )
            )
            if len(sites) >= 12:
                return sites
    return sites


def _mutated_values(value: float | int) -> List[float | int]:
    abs_value = abs(float(value))
    if abs_value == 0.0:
        return []
    variants: List[float | int] = []
    if isinstance(value, int):
        if abs_value < 2 or abs_value > 200:
            return []
        step = max(1, int(round(abs_value * 0.1)))
        variants.extend([value + 1, value - 1, value + max(2, step), value - max(2, step)])
        return _dedupe_numeric_values(variants, original=value)
    if abs_value < 0.02 or abs_value > 50.0:
        return []
    delta = max(0.01, round(abs_value * 0.05, 4))
    for factor in (0.85, 1.15, 0.70, 1.30):
        variants.append(round(value * factor, 4))
    variants.extend([round(value - delta, 4), round(value + delta, 4)])
    return _dedupe_numeric_values(variants, original=value)


def _apply_mutation(tree: ast.AST, target_index: int, replacement: float | int) -> str:
    index = {"value": 0}

    class Mutator(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant):  # noqa: N802
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                return node
            if index["value"] == target_index:
                index["value"] += 1
                return ast.copy_location(ast.Constant(value=replacement), node)
            index["value"] += 1
            return node

    mutated_tree = Mutator().visit(ast.fix_missing_locations(ast.parse(ast.unparse(tree))))
    ast.fix_missing_locations(mutated_tree)
    return ast.unparse(mutated_tree) + "\n"


def _descriptor(index: int, original: float | int, replacement: float | int, sweep_index: int = 0) -> str:
    direction = "up" if float(replacement) > float(original) else "down"
    return f"{index:02d}_{direction}_{sweep_index:02d}"


def _direct_family_dependencies(candidate: ParsedCandidate, family: str) -> List[str]:
    model_method = candidate.methods.get(_family_model_name(family))
    if model_method is None:
        return []
    method_ast = _parse_function_source(model_method.source)
    if method_ast is None:
        return []
    dependencies: List[str] = []
    for node in ast.walk(method_ast):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute):
            continue
        if not isinstance(node.func.value, ast.Name) or node.func.value.id != "self":
            continue
        if not node.args or not isinstance(node.args[0], ast.Name) or node.args[0].id != "model":
            continue
        dependency = node.func.attr
        if dependency not in candidate.methods or dependency in dependencies:
            continue
        dependencies.append(dependency)
    return dependencies


def _write_dependency_ablation_variant(
    candidate: ParsedCandidate,
    family: str,
    dependency_name: str,
) -> Optional[dict]:
    family_block = _collect_family_block(candidate, family)
    if family_block is None:
        return None
    rewritten_methods = _rewrite_family_block_without_dependency(family_block, family, dependency_name)
    if rewritten_methods is None:
        return None
    return _write_structural_variant(
        label=f"{family}_dependency_ablation__{candidate.label}__{dependency_name}",
        methods=rewritten_methods,
        import_blocks=list(candidate.import_blocks),
        recipe="dependency_ablation",
        parent_labels=[candidate.label],
        family=family,
        components={
            "ablation_of": candidate.label,
            "ablated_dependency": dependency_name,
            "kept_family": family,
        },
    )


def _rewrite_family_block_without_dependency(
    family_block: List[MethodBlock],
    family: str,
    dependency_name: str,
) -> Optional[List[MethodBlock]]:
    model_name = _family_model_name(family)
    rewritten: List[MethodBlock] = []
    replaced_calls = 0
    for block in family_block:
        if block.name != model_name:
            rewritten.append(block)
            continue
        method_ast = _parse_function_source(block.source)
        if method_ast is None:
            return None
        rewritten_ast, replaced_calls = _replace_dependency_calls_with_model(method_ast, dependency_name)
        if replaced_calls == 0:
            return None
        rewritten.append(
            MethodBlock(
                name=block.name,
                source=ast.unparse(ast.fix_missing_locations(rewritten_ast)).rstrip(),
                dependencies=tuple(dependency for dependency in block.dependencies if dependency != dependency_name),
                lineno=block.lineno,
            )
        )
    return rewritten if replaced_calls > 0 else None


def _replace_dependency_calls_with_model(
    method_ast: ast.FunctionDef,
    dependency_name: str,
) -> Tuple[ast.FunctionDef, int]:
    replacement_count = {"value": 0}

    class DependencyCallRewriter(ast.NodeTransformer):
        def visit_Call(self, call: ast.Call):  # noqa: N802
            call = self.generic_visit(call)
            if (
                isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "self"
                and call.func.attr == dependency_name
                and call.args
            ):
                replacement_count["value"] += 1
                return ast.copy_location(deepcopy(call.args[0]), call)
            return call

    rewritten = DependencyCallRewriter().visit(deepcopy(method_ast))
    return ast.fix_missing_locations(rewritten), replacement_count["value"]


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _normalize_semantic_components(label: str, parent_labels: List[str], value: Any) -> Any:
    aliases = {label: "candidate"}
    aliases.update({parent: f"parent_{index:02d}" for index, parent in enumerate(parent_labels)})
    if isinstance(value, dict):
        return {
            str(key): _normalize_semantic_components(label, parent_labels, item)
            for key, item in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, list):
        return [_normalize_semantic_components(label, parent_labels, item) for item in value]
    if isinstance(value, tuple):
        return [_normalize_semantic_components(label, parent_labels, item) for item in value]
    if isinstance(value, str):
        normalized = aliases.get(value, value)
        for raw_label, alias in aliases.items():
            safe_label = _safe_label(raw_label)
            if safe_label and safe_label in normalized:
                normalized = normalized.replace(safe_label, alias)
        return normalized
    return value


def _canonical_semantic_structure(body: str) -> Dict[str, Any]:
    try:
        module = ast.parse(body)
    except SyntaxError:
        return {"body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest()}

    canonical = _canonicalize_trader_module(module)
    imports = [
        ast.dump(node, include_attributes=False)
        for node in canonical.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    trader_class = next(
        (node for node in canonical.body if isinstance(node, ast.ClassDef) and node.name == "Trader"),
        None,
    )
    methods: List[Dict[str, Any]] = []
    if trader_class is not None:
        for node in trader_class.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            methods.append(
                {
                    "name": node.name,
                    "signature": ast.dump(node.args, include_attributes=False),
                    "body": [ast.dump(stmt, include_attributes=False) for stmt in node.body],
                }
            )
    return {"imports": imports, "methods": methods}


def _canonicalize_trader_module(module: ast.Module) -> ast.Module:
    canonical = deepcopy(module)
    trader_class = next(
        (node for node in canonical.body if isinstance(node, ast.ClassDef) and node.name == "Trader"),
        None,
    )
    if trader_class is None:
        return canonical

    rename_map: Dict[str, str] = {}
    helper_index = 0
    for node in trader_class.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name in {"model_pepper_root", "model_osmium"}:
            continue
        rename_map[node.name] = f"helper_{helper_index:02d}"
        helper_index += 1

    class Canonicalizer(ast.NodeTransformer):
        def visit_FunctionDef(self, fn: ast.FunctionDef):  # noqa: N802
            fn = self.generic_visit(fn)
            if fn.name in rename_map:
                fn.name = rename_map[fn.name]
            return fn

        def visit_Attribute(self, attr: ast.Attribute):  # noqa: N802
            attr = self.generic_visit(attr)
            if isinstance(attr.value, ast.Name) and attr.value.id == "self" and attr.attr in rename_map:
                attr.attr = rename_map[attr.attr]
            return attr

    return ast.fix_missing_locations(Canonicalizer().visit(canonical))


def _dedupe_numeric_values(values: List[float | int], original: float | int) -> List[float | int]:
    deduped: List[float | int] = []
    seen: Set[float] = set()
    original_value = round(float(original), 8)
    for value in values:
        rounded = round(float(value), 8)
        if rounded == original_value or rounded in seen:
            continue
        seen.add(rounded)
        if isinstance(original, int):
            deduped.append(int(round(value)))
        else:
            deduped.append(round(float(value), 4))
    return deduped
