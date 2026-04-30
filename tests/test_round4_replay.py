from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from algorithm import OFFICIAL_HIDDEN_4500_PAIR_QTY_RATIO
from datamodel import Order


ROOT = Path(__file__).resolve().parents[1]
ROUND3_REPLAY = ROOT / "scripts" / "round3_replay.py"
ROUND4_REPLAY = ROOT / "scripts" / "round4_replay.py"
SCORE_OFFICIAL = ROOT / "scripts" / "score_official_batch.py"
OFFICIAL_AUDIT = ROOT / "scripts" / "round3_official_fill_audit.py"
HIDDEN_REPORT = ROOT / "scripts" / "build_round4_hidden_fill_report.py"


class NoopTrader:
    def run(self, state):
        return {}, 0, state.traderData


class Round4PassiveFixtureTrader:
    """Deterministic VEV fixture for testing the ROUND_4 replay harness."""

    def run(self, state):
        orders = {}
        product = "VEV_4000"
        depth = state.order_depths.get(product)
        position = int(state.position.get(product, 0))
        room = 300 - position
        if depth is not None and depth.buy_orders and room > 0:
            orders[product] = [Order(product, max(depth.buy_orders), min(10, room))]
        return orders, 0, state.traderData or "fixture"


class Round4PairProxyFixtureTrader:
    """Posts a 4000 order that can fill, plus a far 4500 rest for proxy shadow tests."""

    def run(self, state):
        orders = {}
        depth_4000 = state.order_depths.get("VEV_4000")
        position_4000 = int(state.position.get("VEV_4000", 0))
        room_4000 = 300 - position_4000
        if depth_4000 is not None and depth_4000.buy_orders and room_4000 > 0:
            orders["VEV_4000"] = [Order("VEV_4000", max(depth_4000.buy_orders), min(10, room_4000))]

        depth_4500 = state.order_depths.get("VEV_4500")
        position_4500 = int(state.position.get("VEV_4500", 0))
        room_4500 = 300 - position_4500
        if depth_4500 is not None and depth_4500.buy_orders and room_4500 > 0:
            orders["VEV_4500"] = [Order("VEV_4500", max(1, max(depth_4500.buy_orders) - 10_000), min(10, room_4500))]
        return orders, 0, state.traderData or "fixture"


def load_round_replay_module():
    spec = importlib.util.spec_from_file_location("round3_replay_for_round4_tests", ROUND3_REPLAY)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_script_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_round4_load_trades_preserves_counterparty_tags() -> None:
    replay = load_round_replay_module()

    trades = replay.load_trades(ROOT / "ROUND_4" / "trades_round_4_day_1.csv")
    first_trade = trades[4500]["VEV_5400"][0]

    assert first_trade.buyer == "Mark 01"
    assert first_trade.seller == "Mark 22"
    assert first_trade.symbol == "VEV_5400"


def test_round4_replay_day_uses_round4_files_and_emits_risk_metrics() -> None:
    replay = load_round_replay_module()

    result = replay.replay_day(
        NoopTrader,
        ROOT / "ROUND_4",
        day=1,
        passive=False,
        queue_share=0.25,
        timestamp_max=0,
        round_number=4,
        market_trade_lag=1,
    )

    assert result["day"] == 1
    assert result["timestamp_first"] == 0
    assert result["timestamp_last"] == 0
    assert result["timestamp_count"] == 1
    assert "final_total_pnl" in result
    assert "max_drawdown" in result
    assert "product_max_drawdown" in result
    assert "passive_fill_ratio" in result
    assert "sharpe_proxy" in result
    assert "sortino_proxy" in result
    assert "end_positions" in result
    assert result["stats"].get("limit_violations", 0.0) == 0.0
    assert set(result["product_pnl"]) == set(replay.PRODUCTS)


def test_round4_replay_can_lag_market_trades_to_avoid_same_tick_leak() -> None:
    replay = load_round_replay_module()

    class RecordingTrader:
        seen_counts: list[int] = []

        def run(self, state):
            self.__class__.seen_counts.append(sum(len(trades) for trades in state.market_trades.values()))
            return {}, 0, state.traderData

    RecordingTrader.seen_counts = []
    replay.replay_day(RecordingTrader, ROOT / "ROUND_4", 1, False, 0.25, 4_500, 4, 0)
    current_tick_counts = list(RecordingTrader.seen_counts)

    RecordingTrader.seen_counts = []
    replay.replay_day(RecordingTrader, ROOT / "ROUND_4", 1, False, 0.25, 4_500, 4, 1)
    lagged_counts = list(RecordingTrader.seen_counts)

    assert current_tick_counts[-1] == 4
    assert lagged_counts[-1] == 0


def test_round4_passive_replay_exercises_multi_tick_state_path() -> None:
    replay = load_round_replay_module()

    result = replay.replay_day(
        Round4PassiveFixtureTrader,
        ROOT / "ROUND_4",
        day=1,
        passive=True,
        queue_share=0.25,
        timestamp_max=99_900,
        round_number=4,
        market_trade_lag=1,
    )

    assert result["timestamp_count"] > 1
    assert result["stats"]["VEV_4000_passive_rest_qty"] > 0
    assert result["stats"]["VEV_4000_passive_fill_qty"] > 0
    assert result["max_abs_position"]["VEV_4000"] > 0
    assert result["trader_data_len"] > 0
    assert result["stats"].get("limit_violations", 0.0) == 0.0


def test_round4_passive_fill_qty_is_monotonic_with_queue_share() -> None:
    replay = load_round_replay_module()

    q0 = replay.replay_day(Round4PassiveFixtureTrader, ROOT / "ROUND_4", 1, True, 0.0, 99_900, 4, 1)
    q25 = replay.replay_day(Round4PassiveFixtureTrader, ROOT / "ROUND_4", 1, True, 0.25, 99_900, 4, 1)
    q50 = replay.replay_day(Round4PassiveFixtureTrader, ROOT / "ROUND_4", 1, True, 0.50, 99_900, 4, 1)

    fills = [
        q0["stats"]["VEV_4000_passive_fill_qty"],
        q25["stats"]["VEV_4000_passive_fill_qty"],
        q50["stats"]["VEV_4000_passive_fill_qty"],
    ]
    assert fills[0] <= fills[1] <= fills[2]
    assert fills[0] == 0
    assert fills[2] > fills[1] > fills[0]
    assert q0["stats"].get("limit_violations", 0.0) == 0.0
    assert q25["stats"].get("limit_violations", 0.0) == 0.0
    assert q50["stats"].get("limit_violations", 0.0) == 0.0


def test_round4_deep_pair_proxy_mirrors_4000_hidden_path_to_4500() -> None:
    replay = load_round_replay_module()
    resting = [
        replay.Order("VEV_4500", 791, 1),
        replay.Order("VEV_4500", 806, -1),
    ]
    sibling_fills = [
        replay.Trade("VEV_4000", 1287, 1, buyer="SUBMISSION", seller="BOT", timestamp=1700),
        replay.Trade("VEV_4000", 1310, 1, buyer="BOT", seller="SUBMISSION", timestamp=8700),
    ]

    fills, qty = replay.simulate_deep_pair_proxy("VEV_4500", resting, sibling_fills, [], 1700)

    assert qty == 2
    assert fills[0].buyer == "SUBMISSION"
    assert fills[0].seller == "Mark 38"
    assert fills[0].price == 791
    assert fills[1].buyer == "Mark 38"
    assert fills[1].seller == "SUBMISSION"
    assert fills[1].price == 806


def test_round4_deep_pair_proxy_calibrates_large_sibling_batches() -> None:
    replay = load_round_replay_module()
    assert replay.DEEP_PAIR_PROXY_QTY_RATIO == OFFICIAL_HIDDEN_4500_PAIR_QTY_RATIO
    resting = [replay.Order("VEV_4500", 791, 6)]
    sibling_fills = [replay.Trade("VEV_4000", 1287, 6, buyer="SUBMISSION", seller="BOT", timestamp=1700)]

    fills, qty = replay.simulate_deep_pair_proxy("VEV_4500", resting, sibling_fills, [], 1700)

    assert qty == 5
    assert fills[0].quantity == 5


def test_round4_deep_pair_proxy_confidence_can_dampen_singletons() -> None:
    replay = load_round_replay_module()
    resting = [replay.Order("VEV_4500", 791, 1)]
    sibling_fills = [replay.Trade("VEV_4000", 1287, 1, buyer="SUBMISSION", seller="BOT", timestamp=1700)]

    fills, qty = replay.simulate_deep_pair_proxy("VEV_4500", resting, sibling_fills, [], 1700, confidence=0.4)

    assert qty == 0
    assert fills == []


def test_hidden_4500_prior_scores_expected_pnl_without_position_mutation() -> None:
    replay = load_round_replay_module()
    depth = replay.OrderDepth()
    depth.buy_orders[790] = 4
    depth.sell_orders[805] = -4
    resting = [replay.Order("VEV_4500", 791, 1)]
    sibling_fills = [replay.Trade("VEV_4000", 1288, 1, buyer="SUBMISSION", seller="BOT", timestamp=1700)]
    prior = {"qty_ratio": 0.8, "relation_fill_rates": {}, "source": "unit"}

    qty, score = replay.hidden_4500_expected_score(resting, depth, sibling_fills, [], 800.0, prior, 1.0)

    assert qty == 0.8
    assert score == 7.2


def test_candidate_source_identity_normalizes_only_final_newline() -> None:
    replay = load_round_replay_module()
    tmp_dir = ROOT / "tests" / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    no_newline = tmp_dir / "candidate_no_newline.py"
    with_newline = tmp_dir / "candidate_with_newline.py"
    no_newline.write_text("class Trader:\n    pass", newline="\n")
    with_newline.write_text("class Trader:\n    pass\n", newline="\n")

    no_newline_id = replay.candidate_source_identity(no_newline)
    with_newline_id = replay.candidate_source_identity(with_newline)

    assert no_newline_id["raw_sha256"] != with_newline_id["raw_sha256"]
    assert no_newline_id["normalized_final_newline_sha256"] == with_newline_id["normalized_final_newline_sha256"]
    assert no_newline_id["ends_with_newline"] is False
    assert with_newline_id["ends_with_newline"] is True


def test_round4_intent_model_flags_4500_inside_quotes_as_hidden_pair_candidates() -> None:
    replay = load_round_replay_module()

    assert replay.fill_likelihood_class("VEV_4500", "inside_bid") == "hidden_pair_proxy_candidate"
    assert replay.fill_likelihood_class("VEV_4000", "inside_bid") == "sparse_official_passive"


def test_hidden_fill_report_infers_same_timestamp_pair_proxy() -> None:
    report = load_script_module(HIDDEN_REPORT, "hidden_fill_report_for_tests")
    result = report.build_report(ROOT / "PERFORMANCE_LOGS" / "ROUND_4_TEST", ["493158", "498230"])

    assert result["aggregate"]["target_without_source_events"] == []
    assert result["aggregate"]["target_precision_same_timestamp_side"] == 1.0
    assert result["recommended_proxy"]["qty_ratio"] > 0.7


def test_official_scorer_emits_fill_prior_keys_and_reconciliation_blocker() -> None:
    scorer = load_script_module(SCORE_OFFICIAL, "score_official_batch_for_tests")
    activities = (
        "day;timestamp;product;bid_price_1;bid_volume_1;bid_price_2;bid_volume_2;bid_price_3;bid_volume_3;"
        "ask_price_1;ask_volume_1;ask_price_2;ask_volume_2;ask_price_3;ask_volume_3;mid_price;profit_and_loss\n"
        "3;100;VEV_4500;100;5;;;;;110;5;;;;;105;0\n"
    )
    payload = {
        "activitiesLog": activities,
        "tradeHistory": [
            {"timestamp": 100, "buyer": "SUBMISSION", "seller": "Mark 38", "symbol": "VEV_4500", "price": 105, "quantity": 2}
        ],
    }

    recon = scorer.official_fill_reconciliation(payload)

    assert recon["actual_fill_qty"] == 2
    assert recon["actual_by_product_side_relation_counterparty_time"]["VEV_4500|buy|inside|Mark38|early"]["filled_qty"] == 2
    assert recon["submitted_order_reconciliation"]["status"] == "needs_lambda_order_log"


def test_official_audit_matches_limit_compatible_price_improvement() -> None:
    audit = load_script_module(OFFICIAL_AUDIT, "round3_official_fill_audit_for_tests")
    remaining = {(100, "VEV_4000", "SELL", 1300, "Mark 38"): 2}

    matched, counterparties = audit.take_compatible_fill_qty(remaining, 100, "VEV_4000", "SELL", 1299, 1)

    assert matched == 1
    assert counterparties == {"Mark 38": 1}
    assert remaining[(100, "VEV_4000", "SELL", 1300, "Mark 38")] == 1


def test_round4_official_audit_defaults_to_lagged_market_trades() -> None:
    audit = load_script_module(OFFICIAL_AUDIT, "round3_official_fill_audit_lag_for_tests")
    tmp_path = ROOT / "tests" / "_tmp" / f"round4_official_audit_lag_{uuid4().hex}"
    tmp_path.mkdir(parents=True, exist_ok=True)
    sidecar = tmp_path / "candidate.py"
    sidecar.write_text(
        "\n".join(
            [
                "from datamodel import Order",
                "class Trader:",
                "    def run(self, state):",
                "        seen = sum(len(v) for v in state.market_trades.values())",
                "        if state.timestamp == 100 and seen:",
                "            return {'VEV_4000': [Order('VEV_4000', 105, 1)]}, 0, state.traderData",
                "        return {}, 0, state.traderData",
                "",
            ]
        )
    )
    activities = (
        "day;timestamp;product;bid_price_1;bid_volume_1;bid_price_2;bid_volume_2;bid_price_3;bid_volume_3;"
        "ask_price_1;ask_volume_1;ask_price_2;ask_volume_2;ask_price_3;ask_volume_3;mid_price;profit_and_loss\n"
        "4;0;VEV_4000;100;5;;;;;110;5;;;;;105;0\n"
        "4;100;VEV_4000;100;5;;;;;110;5;;;;;105;0\n"
    )
    payload = {
        "activitiesLog": activities,
        "tradeHistory": [
            {"timestamp": 0, "buyer": "Mark 14", "seller": "Mark 38", "symbol": "VEV_4000", "price": 105, "quantity": 1},
            {"timestamp": 100, "buyer": "SUBMISSION", "seller": "Mark 38", "symbol": "VEV_4000", "price": 105, "quantity": 1},
        ],
    }
    log = tmp_path / "official.json"
    log.write_text(json.dumps(payload))

    lagged = audit.run_audit(log, sidecar, round_number=4)
    unlagged = audit.run_audit(log, sidecar, round_number=4, market_trade_lag=0)

    assert lagged["market_trade_lag"] == 1
    assert lagged["summary"]["total_orders"] == 1
    assert lagged["summary"]["posterior_rows"][0]["fill_rate"] == 1.0
    assert lagged["summary"]["submitted_vs_filled"]["key_kind"] == "product_side_relation_time_v1"
    assert unlagged["market_trade_lag"] == 0
    assert unlagged["summary"]["total_orders"] == 0
    assert unlagged["summary"]["unmatched_official_fills"][0]["counterparty"] == "Mark 38"


def test_round4_pair_proxy_shadow_exposes_missing_4500_passive_path() -> None:
    replay = load_round_replay_module()

    result = replay.replay_day(
        Round4PairProxyFixtureTrader,
        ROOT / "ROUND_4",
        day=3,
        passive=True,
        queue_share=0.50,
        timestamp_max=99_900,
        round_number=4,
        market_trade_lag=1,
        deep_pair_proxy_fills=False,
    )

    assert result["stats"]["VEV_4000_passive_fill_qty"] > 0
    assert result["stats"].get("VEV_4500_passive_fill_qty", 0.0) == 0.0
    assert result["stats"]["VEV_4500_pair_proxy_shadow_qty"] > 0


def test_round4_replay_cli_writes_first_class_payload() -> None:
    output = ROOT / "tests" / "_tmp" / "round4_cli_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)

    completed = subprocess.run(
        [
            sys.executable,
            str(ROUND4_REPLAY),
            "--days",
            "1",
            "--timestamp-max",
            "0",
            "--output",
            str(output),
        ],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    payload = json.loads(output.read_text())

    assert completed.stdout.strip().startswith("{")
    assert payload["round"] == 4
    assert payload["market_trade_lag"] == 1
    assert payload["days"] == [1]
    assert payload["aggregate"]["limit_violations"] == 0.0
    assert "product_max_drawdown" in payload["aggregate"]
    assert "passive_fill_ratio" in payload["aggregate"]
    assert "end_position" in payload["aggregate"]
    assert "end_position_abs_sum" in payload["aggregate"]
    assert "order_intent_summary" in payload["aggregate"]
    assert payload["candidate_source_identity"]["raw_sha256"]
    assert payload["candidate_source_identity"]["normalized_final_newline_sha256"]
    assert "ends_with_newline" in payload["candidate_source_identity"]
