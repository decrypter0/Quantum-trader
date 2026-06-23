"""
Backtester
Runs strategy + ML filter on historical data.
Reports: win rate, Sharpe, max drawdown, profit factor.
"""

import asyncio
import logging
import numpy as np
from dataclasses import dataclass, field

logger = logging.getLogger("backtest")


@dataclass
class BacktestResult:
    symbol: str = ""
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    sharpe: float = 0.0
    profit_factor: float = 0.0
    final_capital: float = 0.0
    trade_log: list = field(default_factory=list)

    @property
    def win_rate(self):
        return self.wins / self.total_trades if self.total_trades else 0


class Backtester:
    def __init__(self, config):
        self.config = config

    async def run(self, symbol: str) -> BacktestResult:
        from market_data.feed import fetch_historical
        from strategy_engine.strategy import StrategyEngine
        from market_data.regime import RegimeDetector

        candles = await fetch_historical(symbol, self.config.timeframe, limit=1000)
        if len(candles) < 100:
            logger.warning(f"Not enough data to backtest {symbol}")
            return BacktestResult(symbol=symbol)

        strategy = StrategyEngine(symbol)
        regime_det = RegimeDetector()
        capital = self.config.initial_capital
        peak    = capital
        returns = []
        result  = BacktestResult(symbol=symbol, final_capital=capital)
        position = None

        for i, candle in enumerate(candles):
            price = candle["close"]
            strategy.add_candle(candle)

            # Manage position
            if position:
                hit_sl = price <= position["sl"] if position["side"] == "long" else price >= position["sl"]
                hit_tp = price >= position["tp"] if position["side"] == "long" else price <= position["tp"]

                if hit_sl or hit_tp:
                    pnl = (
                        (price - position["entry"]) * position["size"]
                        if position["side"] == "long"
                        else (position["entry"] - price) * position["size"]
                    )
                    fee = price * position["size"] * 0.0008
                    pnl -= fee
                    capital += pnl

                    result.total_trades += 1
                    result.total_pnl    += pnl
                    if pnl > 0: result.wins   += 1
                    else:        result.losses += 1

                    returns.append(pnl / max(capital, 1))
                    peak = max(peak, capital)
                    dd   = (capital - peak) / peak
                    result.max_drawdown = min(result.max_drawdown, dd)
                    result.trade_log.append({
                        "idx": i, "side": position["side"],
                        "entry": position["entry"], "exit": price,
                        "pnl": round(pnl, 4), "reason": "TP" if hit_tp else "SL"
                    })
                    position = None

            if position:
                continue

            if not strategy.ready():
                continue

            sig = strategy.evaluate()
            if sig["direction"] == "flat" or sig["confidence"] < 0.60:
                continue

            regime_info = regime_det.detect(list(strategy.candles))
            if regime_info["regime"] in ("volatile", "unknown"):
                continue

            atr  = sig.get("atr", price * 0.01)
            sl_d = atr * 1.5
            tp_d = atr * 3.0

            if sig["direction"] == "long":
                sl = price - sl_d;  tp = price + tp_d
            else:
                sl = price + sl_d;  tp = price - tp_d

            risk = capital * self.config.risk_per_trade
            size = round(risk / (abs(price - sl) + 1e-9), 6)
            if size <= 0:
                continue

            position = {"side": sig["direction"], "entry": price,
                        "size": size, "sl": sl, "tp": tp}

        result.final_capital = round(capital, 2)
        result.total_pnl     = round(result.total_pnl, 4)
        result.max_drawdown  = round(abs(result.max_drawdown), 4)

        if returns:
            arr = np.array(returns)
            if arr.std() > 0:
                result.sharpe = round(float(arr.mean() / arr.std()) * np.sqrt(105120), 2)

        wins_pnl  = sum(t["pnl"] for t in result.trade_log if t["pnl"] > 0)
        loss_pnl  = abs(sum(t["pnl"] for t in result.trade_log if t["pnl"] <= 0))
        result.profit_factor = round(wins_pnl / (loss_pnl + 1e-9), 2)

        return result
