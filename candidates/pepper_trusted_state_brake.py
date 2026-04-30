from dataclasses import replace

from algorithm import INTARIAN_PEPPER_ROOT, Trader as BaseTrader


class Trader(BaseTrader):
    def model_pepper_root(self, timestamp, snapshot, position, trader_state):
        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided != 0:
            return model

        _, _, _, volatility, _, _, _, imbalance_ema, _, _ = self.get_online_stats(INTARIAN_PEPPER_ROOT, trader_state)
        if abs(imbalance_ema) < 0.10:
            return model

        micro_signal = snapshot.microprice - snapshot.mid
        wall_offset = snapshot.wall_mid - snapshot.mid
        aligned = False
        if abs(micro_signal) >= 0.25 and imbalance_ema * micro_signal > 0.0:
            aligned = True
        if abs(wall_offset) >= 0.25 and imbalance_ema * wall_offset > 0.0:
            aligned = True
        if aligned:
            return model

        conflict = self.clamp(abs(imbalance_ema) / max(volatility, 1.0), 0.0, 1.0)
        spread_bucket = self.spread_bucket(snapshot.spread)
        threshold_bump = 0.08 if spread_bucket == "tight" else 0.16
        target_scale = 0.92 if spread_bucket == "tight" else 0.84
        clear_bump = 0.03 if spread_bucket == "tight" else 0.06
        return replace(
            model,
            target_position=int(round(model.target_position * target_scale)),
            buy_threshold=model.buy_threshold + threshold_bump * conflict,
            sell_threshold=model.sell_threshold + threshold_bump * conflict,
            clear_buy_threshold=model.clear_buy_threshold + clear_bump * conflict,
            clear_sell_threshold=model.clear_sell_threshold + clear_bump * conflict,
            take_size=max(7, int(round(model.take_size * (1.0 - 0.15 * conflict)))),
        )
