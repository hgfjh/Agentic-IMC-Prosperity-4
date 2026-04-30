from dataclasses import replace

from algorithm_osmium_stable_challenger import Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)
        one_sided = snapshot.one_sided != 0
        take_scale = 0.35 if one_sided else 0.58
        target_scale = 0.55 if one_sided else 0.78
        threshold_bump = 0.32 if one_sided else 0.10
        passive_bump = 1 if one_sided else 0
        return replace(
            model,
            target_position=int(round(model.target_position * target_scale)),
            buy_threshold=model.buy_threshold + threshold_bump,
            sell_threshold=model.sell_threshold + threshold_bump,
            take_size=max(3, int(round(model.take_size * take_scale))),
            passive_size=min(16, model.passive_size + passive_bump),
            quote_bias=0.88 * model.quote_bias,
        )
