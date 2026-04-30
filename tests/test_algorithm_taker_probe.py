from __future__ import annotations

import json

import pytest

from algorithm import (
    FAIR_MODELS,
    FLATTEN_AFTER,
    INTERNAL_CAPS,
    POSITION_LIMITS,
    RegimeSignal,
    ROBOT_DISHES,
    ROBOT_DISHES_CAP,
    ROBOT_DISHES_FLATTEN_AFTER,
    ROUND5_PRODUCTS,
    STATE_VERSION,
    Snapshot,
    Trader,
)
from datamodel import Listing, Observation, Order, OrderDepth, Trade, TradingState


def depth(bid: int = 100, ask: int = 110, bid_volume: int = 5, ask_volume: int = 7) -> OrderDepth:
    order_depth = OrderDepth()
    order_depth.buy_orders[bid] = bid_volume
    order_depth.sell_orders[ask] = -ask_volume
    return order_depth


def state_for(
    timestamp: int,
    order_depths: dict[str, OrderDepth] | None = None,
    position: dict[str, int] | None = None,
    trader_data: str = "",
    market_trades: dict[str, list[Trade]] | None = None,
) -> TradingState:
    products = set(order_depths or {}) | set(position or {}) | set(market_trades or {})
    return TradingState(
        traderData=trader_data,
        timestamp=timestamp,
        listings={product: Listing(product, product, "XIRECS") for product in products},
        order_depths=order_depths or {},
        own_trades={product: [] for product in products},
        market_trades=market_trades or {},
        position=position or {},
        observations=Observation({}, {}),
    )


def test_round5_universe_uses_only_new_products_with_limit_10() -> None:
    old_products = {"VEV_4000", "VEV_4500", "HYDROGEL_PACK", "VELVETFRUIT_EXTRACT"}

    assert len(ROUND5_PRODUCTS) == 50
    assert old_products.isdisjoint(POSITION_LIMITS)
    assert set(POSITION_LIMITS) == set(ROUND5_PRODUCTS)
    assert set(INTERNAL_CAPS).issubset(ROUND5_PRODUCTS)
    assert all(limit == 10 for limit in POSITION_LIMITS.values())


def test_build_snapshot_uses_negative_sell_volume_contract() -> None:
    trader = Trader()

    snapshot = trader.build_snapshot(depth(bid=101, ask=109, bid_volume=4, ask_volume=6))

    assert snapshot is not None
    assert snapshot.best_bid == 101
    assert snapshot.best_ask == 109
    assert snapshot.bid_volume == 4
    assert snapshot.ask_volume == 6
    assert snapshot.mid == 105.0
    assert snapshot.spread == 8.0


def test_build_snapshot_rejects_positive_sell_volume_from_unconverted_csv() -> None:
    trader = Trader()
    bad_depth = OrderDepth()
    bad_depth.buy_orders[100] = 5
    bad_depth.sell_orders[110] = 7

    assert trader.build_snapshot(bad_depth) is None


def test_fair_value_requires_all_model_legs_and_uses_discovery_fit() -> None:
    trader = Trader()
    residual_sd, intercept, coefficients = FAIR_MODELS["PEBBLES_XL"]
    snapshots = {
        product: Snapshot(mid - 1, mid + 1, 10, 10, mid, 2.0)
        for product, mid in {
            "PEBBLES_XS": 10_001.0,
            "PEBBLES_S": 10_002.0,
            "PEBBLES_M": 10_003.0,
            "PEBBLES_L": 10_004.0,
        }.items()
    }
    expected = intercept + sum(coefficients[product] * snapshot.mid for product, snapshot in snapshots.items())

    fair = trader.fair_value("PEBBLES_XL", snapshots)
    missing_leg = dict(snapshots)
    missing_leg.pop("PEBBLES_L")

    assert fair is not None
    assert fair[0] == pytest.approx(expected)
    assert fair[1] == residual_sd
    assert trader.fair_value("PEBBLES_XL", missing_leg) is None
    assert trader.fair_value("VEV_4000", snapshots) is None


def test_model_orders_enter_buy_sell_and_exit_around_fair() -> None:
    trader = Trader()
    snapshot = Snapshot(best_bid=100, best_ask=110, bid_volume=9, ask_volume=8, mid=105.0, spread=10.0)

    buy_orders = trader.model_orders("PEBBLES_XL", snapshot, fair=120.0, residual_sd=1.0, position=0, timestamp=0)
    sell_orders = trader.model_orders("PEBBLES_XL", snapshot, fair=90.0, residual_sd=1.0, position=0, timestamp=0)
    small_edge = trader.model_orders("PEBBLES_XL", snapshot, fair=116.0, residual_sd=1.0, position=0, timestamp=0)
    exit_long = trader.model_orders("PEBBLES_XL", snapshot, fair=101.0, residual_sd=1.0, position=3, timestamp=0)
    exit_short = trader.model_orders("PEBBLES_XL", snapshot, fair=109.0, residual_sd=1.0, position=-3, timestamp=0)

    assert [(order.symbol, order.price, order.quantity) for order in buy_orders] == [("PEBBLES_XL", 110, 2)]
    assert [(order.symbol, order.price, order.quantity) for order in sell_orders] == [("PEBBLES_XL", 100, -2)]
    assert small_edge == []
    assert [(order.symbol, order.price, order.quantity) for order in exit_long] == [("PEBBLES_XL", 100, -2)]
    assert [(order.symbol, order.price, order.quantity) for order in exit_short] == [("PEBBLES_XL", 110, 2)]


def test_model_orders_regime_tightens_adverse_entry_and_resizes_shock() -> None:
    trader = Trader()
    snapshot = Snapshot(best_bid=100, best_ask=110, bid_volume=9, ask_volume=8, mid=105.0, spread=10.0)
    adverse_buy = RegimeSignal(latent_z=-2.0, velocity_z=-2.0, innovation_z=-0.8, mean_revert=0.08, trend=0.62, shock=0.58)
    supportive_buy = RegimeSignal(latent_z=-2.0, velocity_z=1.2, innovation_z=0.2, mean_revert=0.82, trend=0.10, shock=0.08)

    blocked = trader.model_orders("PEBBLES_XL", snapshot, fair=120.0, residual_sd=1.0, position=0, timestamp=0, regime=adverse_buy)
    supported = trader.model_orders("PEBBLES_XL", snapshot, fair=120.0, residual_sd=1.0, position=0, timestamp=0, regime=supportive_buy)

    assert blocked == []
    assert [(order.symbol, order.price, order.quantity) for order in supported] == [("PEBBLES_XL", 110, 2)]


def test_model_orders_regime_accelerates_adverse_inventory_exit() -> None:
    trader = Trader()
    snapshot = Snapshot(best_bid=100, best_ask=110, bid_volume=9, ask_volume=8, mid=105.0, spread=10.0)
    adverse_long = RegimeSignal(latent_z=-1.5, velocity_z=-1.0, innovation_z=-0.4, mean_revert=0.10, trend=0.55, shock=0.50)

    normal_exit = trader.model_orders("PEBBLES_XL", snapshot, fair=104.5, residual_sd=1.0, position=3, timestamp=0)
    regime_exit = trader.model_orders(
        "PEBBLES_XL",
        snapshot,
        fair=104.5,
        residual_sd=1.0,
        position=3,
        timestamp=0,
        regime=adverse_long,
    )

    assert normal_exit == []
    assert [(order.symbol, order.price, order.quantity) for order in regime_exit] == [("PEBBLES_XL", 100, -2)]


def test_model_orders_flattens_after_round5_horizon_guard() -> None:
    trader = Trader()
    snapshot = Snapshot(best_bid=100, best_ask=110, bid_volume=9, ask_volume=8, mid=105.0, spread=10.0)

    flatten_long = trader.model_orders("PEBBLES_XL", snapshot, fair=200.0, residual_sd=1.0, position=5, timestamp=FLATTEN_AFTER)
    flatten_short = trader.model_orders("PEBBLES_XL", snapshot, fair=0.0, residual_sd=1.0, position=-4, timestamp=FLATTEN_AFTER)
    flat = trader.model_orders("PEBBLES_XL", snapshot, fair=200.0, residual_sd=1.0, position=0, timestamp=FLATTEN_AFTER)

    assert [(order.price, order.quantity) for order in flatten_long] == [(100, -2)]
    assert [(order.price, order.quantity) for order in flatten_short] == [(110, 2)]
    assert flat == []


def test_robot_dishes_sleeve_is_short_only_capped_and_flattened_early() -> None:
    trader = Trader()
    entry_snapshot = Snapshot(best_bid=10100, best_ask=10108, bid_volume=8, ask_volume=8, mid=10104.0, spread=8.0)
    exit_snapshot = Snapshot(best_bid=9498, best_ask=9506, bid_volume=8, ask_volume=8, mid=9502.0, spread=8.0)

    entry = trader.model_orders(ROBOT_DISHES, entry_snapshot, fair=9500.0, residual_sd=1.0, position=0, timestamp=0)
    cap_full = trader.model_orders(ROBOT_DISHES, entry_snapshot, fair=9500.0, residual_sd=1.0, position=-2, timestamp=0)
    cover = trader.model_orders(ROBOT_DISHES, exit_snapshot, fair=9500.0, residual_sd=1.0, position=-2, timestamp=1000)
    flatten = trader.model_orders(
        ROBOT_DISHES,
        entry_snapshot,
        fair=9500.0,
        residual_sd=1.0,
        position=-2,
        timestamp=ROBOT_DISHES_FLATTEN_AFTER,
    )

    assert INTERNAL_CAPS[ROBOT_DISHES] == ROBOT_DISHES_CAP == 2
    assert ROBOT_DISHES in FAIR_MODELS
    assert [(order.symbol, order.price, order.quantity) for order in entry] == [(ROBOT_DISHES, 10100, -1)]
    assert cap_full == []
    assert [(order.symbol, order.price, order.quantity) for order in cover] == [(ROBOT_DISHES, 9506, 1)]
    assert [(order.symbol, order.price, order.quantity) for order in flatten] == [(ROBOT_DISHES, 10108, 1)]


def test_validate_orders_drops_old_products_symbol_mismatches_and_clips_limits() -> None:
    trader = Trader()
    current_state = state_for(0, position={"PEBBLES_XL": 9, "MICROCHIP_RECTANGLE": -9})
    raw = {
        "VEV_4000": [Order("VEV_4000", 1, 1)],
        "PEBBLES_XL": [
            Order("MICROCHIP_RECTANGLE", 100, 1),
            Order("PEBBLES_XL", 101, 5),
            Order("PEBBLES_XL", 99, -30),
        ],
        "MICROCHIP_RECTANGLE": [Order("MICROCHIP_RECTANGLE", 50, -5), Order("MICROCHIP_RECTANGLE", 55, 4)],
    }

    clean = trader.validate_orders(current_state, raw)

    assert "VEV_4000" not in clean
    assert [(order.price, order.quantity) for order in clean["PEBBLES_XL"]] == [(101, 1), (99, -19)]
    assert [(order.price, order.quantity) for order in clean["MICROCHIP_RECTANGLE"]] == [(50, -1), (55, 4)]


def test_run_emits_versioned_round5_state_and_ignores_market_trade_tape() -> None:
    trader = Trader()
    orders, conversions, trader_data = trader.run(
        state_for(
            100,
            market_trades={
                "PEBBLES_XL": [Trade("PEBBLES_XL", 10_000, 1, buyer="", seller="", timestamp=100)]
            },
        )
    )

    assert orders == {}
    assert conversions == 0
    assert json.loads(trader_data) == {"v": STATE_VERSION, "last": 100}
    assert len(trader_data) < 32


def test_run_places_only_round5_orders_when_full_model_context_has_edge() -> None:
    trader = Trader()
    order_depths = {
        "PEBBLES_XS": depth(9_999, 10_001),
        "PEBBLES_S": depth(10_000, 10_002),
        "PEBBLES_M": depth(10_001, 10_003),
        "PEBBLES_L": depth(10_002, 10_004),
        "PEBBLES_XL": depth(20, 30),
    }

    orders, _, trader_data = trader.run(state_for(200, order_depths=order_depths))

    assert set(orders) == {"PEBBLES_XL"}
    assert [(order.symbol, order.price, order.quantity) for order in orders["PEBBLES_XL"]] == [("PEBBLES_XL", 30, 2)]
    assert json.loads(trader_data)["last"] == 200


def test_run_persists_compact_product_and_family_regime_state() -> None:
    trader = Trader()
    order_depths = {
        "PEBBLES_XS": depth(9_999, 10_001),
        "PEBBLES_S": depth(10_000, 10_002),
        "PEBBLES_M": depth(10_001, 10_003),
        "PEBBLES_L": depth(10_002, 10_004),
        "PEBBLES_XL": depth(20, 30),
    }

    _, _, trader_data = trader.run(state_for(200, order_depths=order_depths))
    _, _, next_trader_data = trader.run(state_for(300, order_depths=order_depths, trader_data=trader_data))
    payload = json.loads(next_trader_data)

    assert payload["v"] == STATE_VERSION
    assert payload["last"] == 300
    assert "PEBBLES_XL" in payload["p"]
    assert "PEBBLES" in payload["f"]
    assert len(payload["p"]["PEBBLES_XL"]) == 8
    assert sum(payload["p"]["PEBBLES_XL"][5:8]) == pytest.approx(1.0, abs=1e-3)
    assert len(next_trader_data) < 1500
