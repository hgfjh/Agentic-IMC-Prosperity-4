from dataclasses import replace

from algorithm import ASH_COATED_OSMIUM, Trader as BaseTrader


class Trader(BaseTrader):
    def model_osmium(self, timestamp, snapshot, position, trader_state):
        model = super().model_osmium(timestamp, snapshot, position, trader_state)

        if snapshot.one_sided != 0:
            return model

        spread_bucket = self.spread_bucket(snapshot.spread)
        bias = self.clamp(model.quote_bias, -1.0, 1.0)
        if spread_bucket == "wide" and abs(bias) >= 0.25:
            edge_skew = 0.08 * abs(bias)
            bid_edge = model.bid_edge
            ask_edge = model.ask_edge
            if bias > 0.0:
                bid_edge = max(1.0, bid_edge - edge_skew)
                ask_edge += edge_skew
            else:
                ask_edge = max(1.0, ask_edge - edge_skew)
                bid_edge += edge_skew
            return replace(
                model,
                bid_edge=bid_edge,
                ask_edge=ask_edge,
                passive_size=min(20, model.passive_size + 2),
            )

        if spread_bucket == "normal" and abs(bias) >= 0.45:
            return replace(
                model,
                buy_threshold=model.buy_threshold + 0.03,
                sell_threshold=model.sell_threshold + 0.03,
            )

        return model
