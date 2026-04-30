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
        scale = None
        target_is_buy_side = False

        if snapshot.one_sided > 0 and alpha_strength > 0.15 and projected_position <= model.target_position + target_guard:
            scale = 0.0 if alpha_strength > 0.35 else 0.25
            target_is_buy_side = False
        elif snapshot.one_sided < 0 and alpha_strength < -0.15 and projected_position >= model.target_position - target_guard:
            scale = 0.0 if alpha_strength < -0.35 else 0.25
            target_is_buy_side = True

        if scale is None:
            return orders

        adjusted = []
        for order in orders:
            if target_is_buy_side and order.quantity > 0:
                new_qty = int(round(order.quantity * scale))
                if new_qty > 0:
                    adjusted.append(Order(order.symbol, order.price, new_qty))
            elif not target_is_buy_side and order.quantity < 0:
                new_qty = int(round(order.quantity * scale))
                if new_qty < 0:
                    adjusted.append(Order(order.symbol, order.price, new_qty))
            else:
                adjusted.append(order)
        return adjusted
