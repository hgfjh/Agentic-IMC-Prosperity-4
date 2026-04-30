from dataclasses import replace

from algorithm import Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided != 0:
            return model

        spread_bucket = self.spread_bucket(snapshot.spread)
        if spread_bucket == "wide":
            return replace(
                model,
                target_position=int(round(model.target_position * 0.82)),
                take_size=max(2, int(round(model.take_size * 0.55))),
                buy_threshold=model.buy_threshold + 0.12,
                sell_threshold=model.sell_threshold + 0.12,
                clear_buy_threshold=model.clear_buy_threshold + 0.04,
                clear_sell_threshold=model.clear_sell_threshold + 0.04,
            )
        if spread_bucket == "normal":
            return replace(
                model,
                target_position=int(round(model.target_position * 0.92)),
                take_size=max(2, int(round(model.take_size * 0.80))),
                buy_threshold=model.buy_threshold + 0.04,
                sell_threshold=model.sell_threshold + 0.04,
            )
        return model
