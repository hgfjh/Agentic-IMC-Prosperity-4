from algorithm import INTARIAN_PEPPER_ROOT, Order, Trader as BaseTrader


class Trader(BaseTrader):
    def passive_orders(
        self,
        product,
        snapshot,
        model,
        timestamp,
        remaining_buy,
        remaining_sell,
        projected_position,
    ):
        orders = super().passive_orders(
            product,
            snapshot,
            model,
            timestamp,
            remaining_buy,
            remaining_sell,
            projected_position,
        )
        if product != INTARIAN_PEPPER_ROOT or snapshot.one_sided == 0 or not orders:
            return orders

        alpha_strength = model.alpha / max(model.volatility, 1.0)
        target_guard = 2
        suppress_buy = (
            snapshot.one_sided < 0
            and alpha_strength < -0.10
            and projected_position >= model.target_position - target_guard
        )
        suppress_sell = (
            snapshot.one_sided > 0
            and alpha_strength > 0.10
            and projected_position <= model.target_position + target_guard
        )
        if not suppress_buy and not suppress_sell:
            return orders

        adjusted = []
        for order in orders:
            if suppress_buy and order.quantity > 0:
                continue
            if suppress_sell and order.quantity < 0:
                continue
            adjusted.append(Order(order.symbol, order.price, order.quantity))
        return adjusted
