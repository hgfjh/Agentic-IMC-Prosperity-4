from dataclasses import replace

from algorithm import ASH_COATED_OSMIUM, POSITION_LIMITS, Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        (
            ema_fast,
            ema_slow,
            ema_ret,
            volatility,
            wall_fast,
            wall_slow,
            flow_ema,
            imbalance_ema,
            buy_markout,
            sell_markout,
        ) = self.get_online_stats(ASH_COATED_OSMIUM, trader_state)

        wall_trend = wall_fast - wall_slow
        micro_signal = snapshot.microprice - snapshot.mid
        wall_offset = snapshot.wall_mid - snapshot.mid

        anchor_weight = 0.35 + 0.25 * snapshot.wall_strength
        anchor = (1.0 - anchor_weight) * ema_slow + anchor_weight * snapshot.wall_mid
        dislocation = anchor - snapshot.mid
        execution_confidence = self.clamp(
            0.78
            + 0.16 * snapshot.one_sided * snapshot.one_sided
            + 0.14 * snapshot.wall_strength
            + 0.18 * abs(dislocation) / max(volatility, 1.0)
            + 0.08 * abs(wall_offset) / max(volatility, 1.0)
            + 0.05 * abs(micro_signal) / max(volatility, 1.0),
            0.72,
            1.30,
        )
        if snapshot.one_sided == 0 and abs(dislocation) < 0.55 * volatility:
            execution_confidence = min(execution_confidence, 0.94)

        fair_value = snapshot.mid
        fair_value += 1.05 * dislocation
        fair_value += 0.40 * wall_offset
        fair_value += 0.35 * micro_signal
        fair_value += 0.18 * flow_ema
        fair_value += 0.18 * snapshot.one_sided * max(volatility / 2.0, 1.0)
        fair_value -= 0.22 * (ema_fast - ema_slow)
        fair_value -= 0.15 * ema_ret
        if snapshot.one_sided != 0:
            fair_value = 0.80 * fair_value + 0.20 * anchor

        alpha = fair_value - snapshot.mid
        normalized_signal = alpha / max(volatility, 1.0)
        raw_target = self.clamp(16.0 * normalized_signal * min(execution_confidence, 1.0), -28.0, 28.0)
        target_position = int(round(raw_target * self.endgame_scale(timestamp)))

        late_penalty = self.late_factor(ASH_COATED_OSMIUM, timestamp)
        buy_toxicity = self.clamp(-buy_markout / max(volatility, 1.0), 0.0, 2.5)
        sell_toxicity = self.clamp(-sell_markout / max(volatility, 1.0), 0.0, 2.5)

        caution = max(0.0, 1.0 - execution_confidence)
        conviction = max(0.0, execution_confidence - 1.0)
        common_threshold = 0.74 + 0.35 * volatility + 0.30 * caution - 0.12 * conviction
        buy_threshold = max(0.50, common_threshold + 0.35 * buy_toxicity - 0.10 * normalized_signal)
        sell_threshold = max(0.50, common_threshold + 0.35 * sell_toxicity + 0.10 * normalized_signal)

        clear_buy_threshold = max(0.0, 0.12 * volatility + 0.15 * buy_toxicity)
        clear_sell_threshold = max(0.0, 0.12 * volatility + 0.15 * sell_toxicity)

        common_edge = 1.28 + 0.20 * volatility + 0.16 * caution - 0.08 * conviction
        bid_edge = max(1.0, common_edge + 0.30 * buy_toxicity - 0.10 * normalized_signal)
        ask_edge = max(1.0, common_edge + 0.30 * sell_toxicity + 0.10 * normalized_signal)

        passive_size = 6 + int(min(5.0, abs(normalized_signal) * 1.8))
        passive_size += int(max(0.0, snapshot.spread - 10.0) / 4.0)
        passive_size = int(
            self.clamp(passive_size * execution_confidence * (1.0 - 0.35 * late_penalty), 4.0, 18.0)
        )

        take_size = int(self.clamp((8 + min(6.0, abs(normalized_signal) * 2.2)) * execution_confidence, 6.0, 16.0))
        inventory_aversion = 1.55 + 1.3 * late_penalty + 0.25 * caution
        quote_bias = 0.75 * normalized_signal + 0.20 * flow_ema - 0.10 * wall_trend

        if snapshot.one_sided == 0:
            spread_bucket = self.spread_bucket(snapshot.spread)
            bias = self.clamp(quote_bias, -1.0, 1.0)
            if spread_bucket == "wide" and abs(bias) >= 0.25:
                edge_skew = 0.10 * abs(bias)
                if bias > 0.0:
                    bid_edge = max(1.0, bid_edge - edge_skew)
                    ask_edge += edge_skew
                else:
                    ask_edge = max(1.0, ask_edge - edge_skew)
                    bid_edge += edge_skew
                passive_size = min(20, passive_size + 1)
            elif spread_bucket == "normal" and abs(bias) >= 0.60:
                buy_threshold += 0.03
                sell_threshold += 0.03

        return replace(
            super().model_osmium(timestamp, snapshot, position, trader_state),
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
