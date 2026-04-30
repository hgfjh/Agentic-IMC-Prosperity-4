from dataclasses import replace

from algorithm import Trader as BaseTrader


class Trader(BaseTrader):
    def model_pepper_root(self, timestamp, snapshot, position, trader_state):
        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided == 0:
            return model

        late_penalty = self.late_factor(snapshot.product, timestamp)
        carry_floor = max(model.target_position, int(round((1.0 - late_penalty) * 10.0)))
        return replace(
            model,
            target_position=max(model.target_position, carry_floor),
            sell_threshold=model.sell_threshold + 0.12,
            clear_sell_threshold=model.clear_sell_threshold + 0.10,
            passive_size=min(28, model.passive_size + 2),
            quote_bias=1.05 * model.quote_bias,
        )
