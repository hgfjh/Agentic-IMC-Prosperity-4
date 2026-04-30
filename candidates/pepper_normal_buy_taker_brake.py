from dataclasses import replace

from algorithm import Trader as BaseTrader


class Trader(BaseTrader):
    def model_pepper_root(self, timestamp, snapshot, position, trader_state):
        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided != 0 or self.spread_bucket(snapshot.spread) != "normal":
            return model

        return replace(
            model,
            buy_threshold=model.buy_threshold + 0.18,
        )
