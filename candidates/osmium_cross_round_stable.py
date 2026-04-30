from algorithm import Trader as AnchorTrader


class Trader(AnchorTrader):
    def osmium_disagreement_signal(self, snapshot, volatility: float, late_penalty: float) -> float:
        if volatility <= 0.0:
            return 0.0

        if snapshot.one_sided != 0:
            strength = self.clamp(0.70 + 0.20 * snapshot.wall_strength, 0.0, 1.0)
            strength *= self.clamp(1.0 - 0.60 * late_penalty, 0.35, 1.0)
            return float(snapshot.one_sided) * strength

        if self.spread_bucket(snapshot.spread) == "wide":
            return 0.0

        micro_offset = snapshot.microprice - snapshot.mid
        wall_offset = snapshot.wall_mid - snapshot.mid
        micro_sign = 1.0 if micro_offset > 0.25 else -1.0 if micro_offset < -0.25 else 0.0
        if micro_sign == 0.0:
            return 0.0

        score = 0.55 * micro_sign
        if micro_offset * wall_offset < 0.0 and abs(micro_offset) >= 0.35 and abs(wall_offset) >= 0.35:
            score += 0.30 * micro_sign

        imbalance_aligns = abs(snapshot.depth_imbalance) >= 0.15 and (
            (snapshot.depth_imbalance > 0.0) == (micro_sign > 0.0)
        )
        if snapshot.spread <= 14.0 and imbalance_aligns:
            score += 0.15 * micro_sign

        strength = self.clamp(abs(score), 0.0, 1.0)
        strength *= self.clamp(1.0 - 0.65 * late_penalty, 0.35, 1.0)
        return micro_sign * strength
