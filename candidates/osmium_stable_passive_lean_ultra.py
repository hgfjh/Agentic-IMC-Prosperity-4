from dataclasses import replace

from candidates.osmium_stable_passive_lean import Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)
        return replace(
            model,
            target_position=int(round(model.target_position * 0.50)),
            take_size=max(1, int(round(model.take_size * 0.18))),
            passive_size=min(18, model.passive_size + 2),
            buy_threshold=model.buy_threshold + 0.22,
            sell_threshold=model.sell_threshold + 0.22,
            quote_bias=0.90 * model.quote_bias,
        )
