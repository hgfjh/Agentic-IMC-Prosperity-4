from dataclasses import replace

from algorithm import Trader as BaseTrader


class Trader(BaseTrader):
    def model_pepper_root(self, timestamp, snapshot, position, trader_state):
        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided != 0:
            return model

        spread_bucket = self.spread_bucket(snapshot.spread)
        if spread_bucket == "normal":
            return replace(
                model,
                target_position=int(round(model.target_position * 0.90)),
                buy_threshold=model.buy_threshold + 0.10,
                sell_threshold=model.sell_threshold + 0.10,
                take_size=max(6, int(round(model.take_size * 0.80))),
                passive_size=min(26, model.passive_size + 1),
                quote_bias=0.94 * model.quote_bias,
            )
        if spread_bucket == "wide":
            return replace(
                model,
                target_position=int(round(model.target_position * 0.72)),
                buy_threshold=model.buy_threshold + 0.22,
                sell_threshold=model.sell_threshold + 0.22,
                take_size=max(4, int(round(model.take_size * 0.55))),
                passive_size=min(28, model.passive_size + 2),
                quote_bias=0.82 * model.quote_bias,
            )
        return model
