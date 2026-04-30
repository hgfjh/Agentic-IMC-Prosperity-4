from dataclasses import replace

from algorithm import INTARIAN_PEPPER_ROOT, Trader as BaseTrader


class Trader(BaseTrader):
    def model_pepper_root(self, timestamp, snapshot, position, trader_state):
        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided != 0 or self.spread_bucket(snapshot.spread) != "tight":
            return model

        signal = model.alpha / max(model.volatility, 1.0)
        if abs(signal) > 0.55:
            return model

        late_penalty = self.late_factor(INTARIAN_PEPPER_ROOT, timestamp)
        short_floor = -int(round((1.0 - late_penalty) * 8.0))
        return replace(
            model,
            target_position=max(short_floor, int(round(model.target_position * 0.75)) - 2),
            inventory_floor=short_floor,
            clear_sell_threshold=max(0.05, model.clear_sell_threshold - 0.08),
            take_size=max(6, int(round(model.take_size * 0.90))),
            passive_size=min(26, model.passive_size + 1),
        )
