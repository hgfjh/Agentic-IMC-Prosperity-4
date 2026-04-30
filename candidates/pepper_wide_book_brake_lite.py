from dataclasses import replace

from algorithm import Trader as BaseTrader


class Trader(BaseTrader):
    def model_pepper_root(self, timestamp, snapshot, position, trader_state):
        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided != 0 or self.spread_bucket(snapshot.spread) != "wide":
            return model

        return replace(
            model,
            target_position=int(round(model.target_position * 0.94)),
            buy_threshold=model.buy_threshold + 0.05,
            sell_threshold=model.sell_threshold + 0.05,
            take_size=max(8, int(round(model.take_size * 0.82))),
            passive_size=min(25, model.passive_size + 1),
            quote_bias=0.96 * model.quote_bias,
        )
