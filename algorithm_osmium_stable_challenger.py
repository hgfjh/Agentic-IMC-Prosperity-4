from typing import Dict

from algorithm import (
    ASH_COATED_OSMIUM,
    ModelOutput,
    MarketSnapshot,
    POSITION_LIMITS,
    Trader as AnchorTrader,
)


class Trader(AnchorTrader):
    def osmium_stable_state_signal(
        self,
        snapshot: MarketSnapshot,
        volatility: float,
        late_penalty: float,
    ) -> float:
        scale = max(volatility, 1.0)
        if snapshot.one_sided != 0:
            strength = self.clamp(0.58 + 0.08 * snapshot.wall_strength, 0.55, 0.72)
            strength *= self.clamp(1.0 - 0.30 * late_penalty, 0.55, 1.0)
            return snapshot.one_sided * strength

        micro_signal = snapshot.microprice - snapshot.mid
        wall_offset = snapshot.wall_mid - snapshot.mid
        micro_strength = self.clamp(abs(micro_signal) / scale, 0.0, 1.0)
        wall_strength = self.clamp(abs(wall_offset) / scale, 0.0, 1.0)

        signal = 0.0
        if abs(micro_signal) >= 0.25:
            signal += 0.55 * (1.0 if micro_signal > 0.0 else -1.0) * micro_strength
        if abs(wall_offset) >= 0.25:
            signal += 0.20 * (1.0 if wall_offset > 0.0 else -1.0) * wall_strength

        disagreement = self.osmium_disagreement_signal(snapshot, volatility, late_penalty)
        if disagreement != 0.0:
            signal += 0.35 * disagreement

        return self.clamp(signal, -1.0, 1.0)

    def model_osmium(
        self,
        timestamp: int,
        snapshot: MarketSnapshot,
        position: int,
        trader_state: Dict[str, float],
    ) -> ModelOutput:
        (
            ema_fast,
            ema_slow,
            ema_ret,
            volatility,
            wall_fast,
            wall_slow,
            _flow_ema,
            _imbalance_ema,
            buy_markout,
            sell_markout,
        ) = self.get_online_stats(ASH_COATED_OSMIUM, trader_state)

        late_penalty = self.late_factor(ASH_COATED_OSMIUM, timestamp)
        wall_trend = wall_fast - wall_slow
        micro_signal = snapshot.microprice - snapshot.mid
        wall_offset = snapshot.wall_mid - snapshot.mid

        anchor_weight = 0.34 + 0.22 * snapshot.wall_strength
        anchor = (1.0 - anchor_weight) * ema_slow + anchor_weight * snapshot.wall_mid
        dislocation = anchor - snapshot.mid
        stable_signal = self.osmium_stable_state_signal(snapshot, volatility, late_penalty)

        execution_confidence = self.clamp(
            0.82
            + 0.14 * abs(stable_signal)
            + 0.10 * snapshot.wall_strength
            + 0.10 * abs(dislocation) / max(volatility, 1.0),
            0.78,
            1.18,
        )
        if snapshot.one_sided == 0 and abs(stable_signal) < 0.25:
            execution_confidence = min(execution_confidence, 0.92)

        fair_value = snapshot.mid
        fair_value += 0.90 * dislocation
        fair_value += 0.28 * wall_offset
        fair_value += 0.52 * micro_signal
        fair_value += stable_signal * max(volatility / 2.2, 0.75)
        fair_value -= 0.16 * (ema_fast - ema_slow)
        fair_value -= 0.10 * ema_ret
        fair_value -= 0.06 * wall_trend
        if snapshot.one_sided != 0:
            fair_value = 0.76 * fair_value + 0.24 * anchor

        alpha = fair_value - snapshot.mid
        normalized_signal = alpha / max(volatility, 1.0)
        raw_target = self.clamp(
            12.0 * normalized_signal * min(execution_confidence, 1.0) + 3.0 * stable_signal,
            -20.0,
            20.0,
        )
        target_position = int(round(raw_target * self.endgame_scale(timestamp)))

        buy_toxicity = self.clamp(-buy_markout / max(volatility, 1.0), 0.0, 2.5)
        sell_toxicity = self.clamp(-sell_markout / max(volatility, 1.0), 0.0, 2.5)

        caution = max(0.0, 1.0 - execution_confidence)
        conviction = max(0.0, execution_confidence - 1.0)
        buy_pressure = max(0.0, stable_signal)
        sell_pressure = max(0.0, -stable_signal)

        common_threshold = 0.78 + 0.34 * volatility + 0.28 * caution - 0.12 * conviction
        buy_threshold = max(
            0.48,
            common_threshold + 0.34 * buy_toxicity - 0.10 * normalized_signal - 0.07 * buy_pressure,
        )
        sell_threshold = max(
            0.48,
            common_threshold + 0.34 * sell_toxicity + 0.10 * normalized_signal - 0.07 * sell_pressure,
        )

        clear_buy_threshold = max(0.0, 0.12 * volatility + 0.14 * buy_toxicity + 0.05 * sell_pressure)
        clear_sell_threshold = max(0.0, 0.12 * volatility + 0.14 * sell_toxicity + 0.05 * buy_pressure)

        common_edge = 1.34 + 0.18 * volatility + 0.14 * caution - 0.08 * conviction
        bid_edge = max(1.0, common_edge + 0.30 * buy_toxicity - 0.10 * normalized_signal - 0.05 * buy_pressure)
        ask_edge = max(1.0, common_edge + 0.30 * sell_toxicity + 0.10 * normalized_signal - 0.05 * sell_pressure)

        passive_size = 6 + int(min(3.0, abs(normalized_signal) * 1.4))
        passive_size += int(max(0.0, snapshot.spread - 10.0) / 4.0)
        passive_size = int(
            self.clamp(passive_size * execution_confidence * (1.0 - 0.35 * late_penalty), 4.0, 14.0)
        )

        take_size = int(self.clamp((6 + min(4.0, abs(normalized_signal) * 1.8)) * execution_confidence, 5.0, 12.0))
        inventory_aversion = 1.55 + 1.3 * late_penalty + 0.25 * caution
        quote_bias = 0.72 * normalized_signal + 0.28 * stable_signal

        return ModelOutput(
            fair_value=fair_value,
            alpha=alpha,
            volatility=volatility,
            target_position=target_position,
            inventory_floor=-POSITION_LIMITS[ASH_COATED_OSMIUM],
            inventory_ceiling=POSITION_LIMITS[ASH_COATED_OSMIUM],
            buy_threshold=buy_threshold,
            sell_threshold=sell_threshold,
            clear_buy_threshold=clear_buy_threshold,
            clear_sell_threshold=clear_sell_threshold,
            bid_edge=bid_edge,
            ask_edge=ask_edge,
            passive_size=passive_size,
            take_size=take_size,
            inventory_aversion=inventory_aversion,
            buy_toxicity=buy_toxicity,
            sell_toxicity=sell_toxicity,
            quote_bias=quote_bias,
        )
