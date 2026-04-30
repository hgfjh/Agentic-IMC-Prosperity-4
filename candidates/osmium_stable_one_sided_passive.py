from dataclasses import replace

from algorithm_osmium_stable_challenger import Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided == 0:
            return replace(
                model,
                target_position=int(round(model.target_position * 0.88)),
                take_size=max(4, int(round(model.take_size * 0.62))),
                buy_threshold=model.buy_threshold + 0.08,
                sell_threshold=model.sell_threshold + 0.08,
            )
        return replace(
            model,
            target_position=int(round(model.target_position * 0.42)),
            take_size=max(2, int(round(model.take_size * 0.18))),
            passive_size=min(16, model.passive_size + 2),
            buy_threshold=model.buy_threshold + 0.55,
            sell_threshold=model.sell_threshold + 0.55,
            quote_bias=0.82 * model.quote_bias,
        )
