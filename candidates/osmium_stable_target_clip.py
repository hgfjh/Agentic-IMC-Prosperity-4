from dataclasses import replace

from algorithm_osmium_stable_challenger import Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)
        target_scale = 0.48 if snapshot.one_sided != 0 else 0.62
        take_scale = 0.45 if snapshot.one_sided != 0 else 0.55
        threshold_bump = 0.24 if snapshot.one_sided != 0 else 0.12
        return replace(
            model,
            target_position=int(round(model.target_position * target_scale)),
            take_size=max(3, int(round(model.take_size * take_scale))),
            buy_threshold=model.buy_threshold + threshold_bump,
            sell_threshold=model.sell_threshold + threshold_bump,
            inventory_aversion=model.inventory_aversion + 0.18,
            quote_bias=0.84 * model.quote_bias,
        )
