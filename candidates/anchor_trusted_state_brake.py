from dataclasses import replace

from algorithm import ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT, Trader as BaseTrader


class Trader(BaseTrader):
    def _misaligned_pressure(self, product, snapshot, trader_state):
        _, _, _, volatility, _, _, _, imbalance_ema, _, _ = self.get_online_stats(product, trader_state)
        micro_signal = snapshot.microprice - snapshot.mid
        wall_offset = snapshot.wall_mid - snapshot.mid
        if product == ASH_COATED_OSMIUM:
            raw_signal = 0.60 * imbalance_ema + 0.40 * snapshot.residual_imbalance
            raw_threshold = 0.12
        else:
            raw_signal = imbalance_ema
            raw_threshold = 0.10

        if snapshot.one_sided != 0 or abs(raw_signal) < raw_threshold:
            return 0.0

        support = 0
        if abs(micro_signal) >= 0.25 and raw_signal * micro_signal > 0.0:
            support += 1
        if abs(wall_offset) >= 0.25 and raw_signal * wall_offset > 0.0:
            support += 1
        if support > 0:
            return 0.0

        return self.clamp(abs(raw_signal) / max(volatility, 1.0), 0.0, 1.0)

    def model_pepper_root(self, timestamp, snapshot, position, trader_state):
        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)
        conflict = self._misaligned_pressure(INTARIAN_PEPPER_ROOT, snapshot, trader_state)
        if conflict <= 0.0:
            return model

        target_scale = 0.90 if self.spread_bucket(snapshot.spread) == "tight" else 0.82
        threshold_bump = 0.10 if self.spread_bucket(snapshot.spread) == "tight" else 0.18
        clear_bump = 0.04 if self.spread_bucket(snapshot.spread) == "tight" else 0.08
        return replace(
            model,
            target_position=int(round(model.target_position * target_scale)),
            buy_threshold=model.buy_threshold + threshold_bump * conflict,
            sell_threshold=model.sell_threshold + threshold_bump * conflict,
            clear_buy_threshold=model.clear_buy_threshold + clear_bump * conflict,
            clear_sell_threshold=model.clear_sell_threshold + clear_bump * conflict,
            take_size=max(6, int(round(model.take_size * (1.0 - 0.18 * conflict)))),
        )

    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)
        conflict = self._misaligned_pressure(ASH_COATED_OSMIUM, snapshot, trader_state)
        if conflict <= 0.0:
            return model

        spread_bucket = self.spread_bucket(snapshot.spread)
        target_scale = 0.88 if spread_bucket == "tight" else 0.80
        threshold_bump = 0.08 if spread_bucket == "tight" else 0.14
        edge_bump = 0.06 if spread_bucket == "tight" else 0.10
        return replace(
            model,
            target_position=int(round(model.target_position * target_scale)),
            buy_threshold=model.buy_threshold + threshold_bump * conflict,
            sell_threshold=model.sell_threshold + threshold_bump * conflict,
            bid_edge=model.bid_edge + edge_bump * conflict,
            ask_edge=model.ask_edge + edge_bump * conflict,
            take_size=max(6, int(round(model.take_size * (1.0 - 0.15 * conflict)))),
        )
