from dataclasses import replace

from candidates.osmium_stable_passive_lean import Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)
        one_sided = snapshot.one_sided != 0
        return replace(
            model,
            target_position=int(round(model.target_position * (0.52 if one_sided else 0.68))),
            take_size=max(2, int(round(model.take_size * (0.40 if one_sided else 0.55)))),
            passive_size=min(18, model.passive_size + 1),
            buy_threshold=model.buy_threshold + (0.20 if one_sided else 0.08),
            sell_threshold=model.sell_threshold + (0.20 if one_sided else 0.08),
        )
