from dataclasses import replace

from algorithm import Trader as BaseTrader


class Trader(BaseTrader):
    def model_pepper_root(self, timestamp, snapshot, position, trader_state):
        model = super().model_pepper_root(timestamp, snapshot, position, trader_state)
        if snapshot.one_sided != 0 or self.spread_bucket(snapshot.spread) != "tight":
            return model

        micro_signal = snapshot.microprice - snapshot.mid
        wall_offset = snapshot.wall_mid - snapshot.mid
        if micro_signal * wall_offset <= 0.0:
            return model
        if abs(micro_signal) < 0.35 or abs(wall_offset) < 0.35:
            return model

        if micro_signal > 0.0:
            return replace(
                model,
                bid_edge=max(1.0, model.bid_edge - 0.18),
                ask_edge=model.ask_edge + 0.18,
                passive_size=min(24, model.passive_size + 1),
            )
        return replace(
            model,
            bid_edge=model.bid_edge + 0.18,
            ask_edge=max(1.0, model.ask_edge - 0.18),
            passive_size=min(24, model.passive_size + 1),
        )
