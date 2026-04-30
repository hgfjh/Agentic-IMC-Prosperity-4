from dataclasses import replace

from algorithm import ASH_COATED_OSMIUM, Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)

        _, _, _, volatility, _, _, _, imbalance_ema, _, _ = self.get_online_stats(ASH_COATED_OSMIUM, trader_state)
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
                model = replace(
                    model,
                    bid_edge=bid_edge,
                    ask_edge=ask_edge,
                    passive_size=min(20, model.passive_size + 1),
                    buy_threshold=model.buy_threshold + 0.04,
                    sell_threshold=model.sell_threshold + 0.04,
                    take_size=max(6, int(round(model.take_size * 0.85))),
                )
            elif spread_bucket == "normal" and abs(bias) >= 0.60:
                model = replace(
                    model,
                    buy_threshold=model.buy_threshold + 0.03,
                    sell_threshold=model.sell_threshold + 0.03,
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
                    model = replace(
                        model,
                        target_position=int(round(model.target_position * (0.92 if spread_bucket == "tight" else 0.84))),
                        buy_threshold=model.buy_threshold + threshold_bump * conflict,
                        sell_threshold=model.sell_threshold + threshold_bump * conflict,
                        take_size=max(6, int(round(model.take_size * (1.0 - 0.12 * conflict)))),
                    )

        return model
