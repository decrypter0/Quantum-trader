"""
Risk Engine
Capital preservation is priority #1.
Every trade passes through ALL gates before execution.
If ANY gate fails → NO TRADE.
"""

import logging
import math
from datetime import datetime, timedelta

logger = logging.getLogger("risk")


class RiskEngine:
    def __init__(self, config, db=None):
        self.config = config
        self.db = db
        self.consecutive_losses = 0
        self.max_consecutive_losses = 4
        self._weekly_start_capital = config.initial_capital
        self._week_start = datetime.utcnow()

    # ── Main gate: must pass ALL checks ───────────────────────────────────────

    def pre_trade_check(self, capital: float, daily_start: float,
                         open_positions: int, regime: str,
                         ml_confidence: float) -> dict:
        """
        Returns: {ok: bool, reason: str}
        Called before EVERY trade. Single failure = no trade.
        """
        checks = [
            self._check_daily_drawdown(capital, daily_start),
            self._check_weekly_drawdown(capital),
            self._check_consecutive_losses(),
            self._check_open_positions(open_positions),
            self._check_regime(regime),
            self._check_ml_confidence(ml_confidence),
            self._check_capital_floor(capital),
        ]

        for ok, reason in checks:
            if not ok:
                logger.warning(f"Risk gate BLOCKED: {reason}")
                return {"ok": False, "reason": reason}

        return {"ok": True, "reason": "All gates passed"}

    # ── Position sizing ───────────────────────────────────────────────────────

    def position_size(self, capital: float, entry: float,
                       sl: float, regime_multiplier: float = 1.0) -> float:
        """
        Kelly-inspired fixed fractional sizing.
        Dollar risk = capital * risk_per_trade (1%)
        Size = dollar_risk / (entry - sl)  [for longs]
        Never exceeds max_position_pct of capital.
        """
        dollar_risk = capital * self.config.risk_per_trade
        price_risk  = abs(entry - sl)

        if price_risk <= 0:
            return 0.0

        raw_size = dollar_risk / price_risk

        # Apply regime multiplier (e.g. 0.6 in ranging market)
        raw_size *= regime_multiplier

        # Cap at max position size
        max_size = (capital * 0.15) / entry
        size = min(raw_size, max_size)

        # Reduce size after consecutive losses (progressive de-risking)
        if self.consecutive_losses >= 2:
            reduction = 0.5 ** (self.consecutive_losses - 1)
            size *= max(reduction, 0.25)

        return max(math.floor(size * 1e5) / 1e5, 0.0)

    def sl_tp_levels(self, entry: float, direction: str,
                      atr: float) -> tuple[float, float]:
        """
        ATR-based stop loss and take profit.
        SL = 1.5x ATR from entry
        TP = 3.0x ATR from entry (2:1 R:R minimum)
        """
        sl_dist = atr * 1.5
        tp_dist = atr * 3.0

        # Enforce minimum R:R
        if tp_dist / (sl_dist + 1e-9) < self.config.min_risk_reward:
            tp_dist = sl_dist * self.config.min_risk_reward

        if direction == "long":
            sl = round(entry - sl_dist, 4)
            tp = round(entry + tp_dist, 4)
        else:
            sl = round(entry + sl_dist, 4)
            tp = round(entry - tp_dist, 4)

        return sl, tp

    # ── Outcome tracking ──────────────────────────────────────────────────────

    def record_outcome(self, pnl: float):
        if pnl > 0:
            self.consecutive_losses = 0
        else:
            self.consecutive_losses += 1
            logger.info(f"Consecutive losses: {self.consecutive_losses}")

    def reset_weekly(self, capital: float):
        self._weekly_start_capital = capital
        self._week_start = datetime.utcnow()

    # ── Individual gates ──────────────────────────────────────────────────────

    def _check_daily_drawdown(self, capital, daily_start):
        if daily_start <= 0:
            return True, ""
        loss_pct = (capital - daily_start) / daily_start
        if loss_pct < -self.config.max_daily_drawdown:
            return False, f"Daily loss limit: {loss_pct:.2%} (max {-self.config.max_daily_drawdown:.2%})"
        return True, ""

    def _check_weekly_drawdown(self, capital):
        loss_pct = (capital - self._weekly_start_capital) / (self._weekly_start_capital + 1e-9)
        if loss_pct < -self.config.max_weekly_drawdown:
            return False, f"Weekly loss limit: {loss_pct:.2%} (max {-self.config.max_weekly_drawdown:.2%})"
        # Auto-reset weekly tracker
        if (datetime.utcnow() - self._week_start).days >= 7:
            self.reset_weekly(capital)
        return True, ""

    def _check_consecutive_losses(self):
        if self.consecutive_losses >= self.max_consecutive_losses:
            return False, f"{self.consecutive_losses} consecutive losses — cooling down"
        return True, ""

    def _check_open_positions(self, count):
        if count >= self.config.max_concurrent_positions:
            return False, f"Max concurrent positions reached ({count})"
        return True, ""

    def _check_regime(self, regime):
        if regime == "volatile":
            return False, "Market regime: VOLATILE — skipping all trades"
        if regime == "unknown":
            return False, "Market regime unknown — waiting for data"
        return True, ""

    def _check_ml_confidence(self, confidence):
        if confidence < self.config.ml_min_confidence:
            return False, f"ML confidence {confidence:.2f} below threshold {self.config.ml_min_confidence}"
        return True, ""

    def _check_capital_floor(self, capital):
        floor = self.config.initial_capital * 0.20
        if capital < floor:
            return False, f"Capital ${capital:.2f} below floor ${floor:.2f} — bot halted"
        return True, ""
