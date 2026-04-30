from dataclasses import replace

from algorithm import Trader as BaseTrader


class Trader(BaseTrader):
    def model_pepper_root(self, timestamp, snapshot, position, trader_state):
        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided != 0:
            return model

        micro_signal = snapshot.microprice - snapshot.mid
        wall_offset = snapshot.wall_mid - snapshot.mid
        if micro_signal * wall_offset >= 0.0:
            return model
        if abs(micro_signal) < 0.35 or abs(wall_offset) < 0.35:
            return model

        return replace(
            model,
            buy_threshold=model.buy_threshold + 0.12,
            sell_threshold=model.sell_threshold + 0.12,
        )
