from dataclasses import replace

from candidates.osmium_stable_passive_lean import Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided == 0:
            return replace(
                model,
                target_position=int(round(model.target_position * 0.82)),
                take_size=max(3, int(round(model.take_size * 0.70))),
                buy_threshold=model.buy_threshold + 0.06,
                sell_threshold=model.sell_threshold + 0.06,
            )
        return replace(
            model,
            target_position=int(round(model.target_position * 0.30)),
            take_size=1,
            passive_size=min(18, model.passive_size + 3),
            buy_threshold=model.buy_threshold + 0.70,
            sell_threshold=model.sell_threshold + 0.70,
        )
