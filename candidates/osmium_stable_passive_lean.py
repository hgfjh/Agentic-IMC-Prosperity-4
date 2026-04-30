from dataclasses import replace

from algorithm_osmium_stable_challenger import Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)
        edge_skew = 0.12 * self.clamp(abs(model.quote_bias), 0.0, 1.0)
        bid_edge = model.bid_edge
        ask_edge = model.ask_edge
        if model.quote_bias > 0.0:
            bid_edge = max(1.0, bid_edge - edge_skew)
            ask_edge += edge_skew
        elif model.quote_bias < 0.0:
            ask_edge = max(1.0, ask_edge - edge_skew)
            bid_edge += edge_skew

        threshold_bump = 0.18 if snapshot.one_sided != 0 else 0.10
        target_scale = 0.60 if snapshot.one_sided != 0 else 0.74
        return replace(
            model,
            target_position=int(round(model.target_position * target_scale)),
            take_size=max(3, int(round(model.take_size * 0.30))),
            passive_size=min(16, model.passive_size + 2),
            buy_threshold=model.buy_threshold + threshold_bump,
            sell_threshold=model.sell_threshold + threshold_bump,
            bid_edge=bid_edge,
            ask_edge=ask_edge,
        )
