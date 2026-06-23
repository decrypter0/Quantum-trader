"""
Execution Engine
Handles order placement for paper and live trading.
Tracks open positions in memory + database.
"""

import logging
import time
import random
from datetime import datetime

logger = logging.getLogger("executor")


class Executor:
    def __init__(self, config, db, telegram):
        self.config   = config
        self.db       = db
        self.telegram = telegram
        self._positions: dict[str, dict] = {}  # symbol -> position

    def has_position(self, symbol: str) -> bool:
        return symbol in self._positions

    def open_position_count(self) -> int:
        return len(self._positions)

    async def open_trade(self, trade: dict):
        symbol = trade["symbol"]
        if self.has_position(symbol):
            return

        # Simulate slippage in paper mode
        if self.config.paper_trading:
            slip = random.uniform(0.0001, 0.0003)
            if trade["side"] == "long":
                trade["entry_price"] *= (1 + slip)
            else:
                trade["entry_price"] *= (1 - slip)

        trade["opened_at"] = datetime.utcnow().isoformat()
        trade["exchange"]  = "paper" if self.config.paper_trading else "binance"

        trade_id = self.db.open_trade(trade)
        trade["id"] = trade_id

        self._positions[symbol] = trade

        logger.info(
            f"{'[PAPER] ' if self.config.paper_trading else ''}TRADE OPENED "
            f"{trade['side'].upper()} {symbol} @ {trade['entry_price']:.4f} "
            f"size={trade['size']} SL={trade['sl']} TP={trade['tp']} "
            f"ML={trade.get('ml_confidence',0):.0%}"
        )
        await self.telegram.trade_opened(trade)

    async def manage_positions(self, symbol: str, current_price: float) -> list[dict]:
        """Check SL/TP on open position. Returns list of closed trades."""
        if symbol not in self._positions:
            return []

        pos = self._positions[symbol]
        side = pos["side"]

        hit_sl = current_price <= pos["sl"] if side == "long" else current_price >= pos["sl"]
        hit_tp = current_price >= pos["tp"] if side == "long" else current_price <= pos["tp"]

        if not (hit_sl or hit_tp):
            return []

        reason = "TP" if hit_tp else "SL"
        pnl = (
            (current_price - pos["entry_price"]) * pos["size"]
            if side == "long"
            else (pos["entry_price"] - current_price) * pos["size"]
        )
        # Deduct trading fee (0.04% per side = 0.08% round trip)
        fee = current_price * pos["size"] * 0.0008
        pnl -= fee
        pnl = round(pnl, 4)
        pnl_pct = pnl / (pos["entry_price"] * pos["size"] + 1e-9)

        self.db.close_trade(pos["id"], current_price, pnl, pnl_pct, reason)

        closed = {**pos, "exit_price": current_price, "pnl": pnl,
                  "pnl_pct": pnl_pct, "close_reason": reason}
        await self.telegram.trade_closed(closed)

        del self._positions[symbol]
        logger.info(
            f"{'[PAPER] ' if self.config.paper_trading else ''}TRADE CLOSED "
            f"{reason} {symbol} @ {current_price:.4f} PnL={pnl:+.4f}"
        )
        return [closed]
