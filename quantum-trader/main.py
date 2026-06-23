"""
Quantum Trader AI — Main Orchestrator
Ties every module together into one autonomous loop.
"""

import asyncio
import logging
import signal
import sys
from datetime import datetime

from config import CONFIG
from core.pairs import select_best_pairs
from market_data.feed import start_feeds, get_candles, on_candle
from market_data.regime import RegimeDetector
from strategy_engine.strategy import StrategyEngine
from ml_filter.ensemble import EnsembleFilter
from news_intelligence.news import NewsIntelligence
from risk_engine.risk import RiskEngine
from execution_engine.executor import Executor
from memory_db.database import MemoryDB
from telegram_alerts.telegram import TelegramBot
from backtesting.backtester import Backtester

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)-14s] %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("quantum_trader.log"),
    ]
)
logger = logging.getLogger("main")


class QuantumTrader:
    def __init__(self):
        logger.info(f"\n{'='*60}")
        logger.info(f"  {CONFIG.system_name} v{CONFIG.version}")
        logger.info(f"  Mode: {'PAPER TRADING' if CONFIG.paper_trading else '🔴 LIVE TRADING'}")
        logger.info(f"{'='*60}\n")

        self.db       = MemoryDB(CONFIG.db_path)
        self.telegram = TelegramBot(CONFIG.telegram_token, CONFIG.telegram_chat_id)
        self.regime   = RegimeDetector()
        self.ml       = EnsembleFilter()
        self.risk     = RiskEngine(CONFIG, self.db)
        self.news     = NewsIntelligence(self.db)
        self.executor = Executor(CONFIG, self.db, self.telegram)

        self.strategies: dict[str, StrategyEngine] = {}
        self.capital        = CONFIG.initial_capital
        self.daily_start    = CONFIG.initial_capital
        self.symbols: list[str] = []
        self.running        = False
        self.trades_since_retrain = 0
        self._prev_regimes: dict[str, str] = {}

        # Register candle handler
        on_candle(self._on_candle)

    async def start(self):
        self.running = True

        # 1. Select best pairs
        logger.info("Selecting best trading pairs...")
        self.symbols = await select_best_pairs(CONFIG.max_pairs)
        for sym in self.symbols:
            self.strategies[sym] = StrategyEngine(sym)

        # 2. Run backtest to validate strategy before going live
        logger.info("Running pre-launch backtest...")
        await self._run_backtest()

        # 3. Start news feed
        asyncio.create_task(self.news.start())

        # 4. Daily reset loop
        asyncio.create_task(self._daily_reset_loop())

        # 5. Pair refresh every 4 hours
        asyncio.create_task(self._pair_refresh_loop())

        # 6. Start market data feeds (blocking)
        logger.info(f"Starting live feeds for: {self.symbols}")
        await start_feeds(self.symbols, CONFIG.timeframe)

    async def _on_candle(self, symbol: str, candle: dict):
        """Called on every closed candle — core decision loop"""
        if not self.running:
            return
        if symbol not in self.strategies:
            return

        strategy = self.strategies[symbol]
        strategy.add_candle(candle)

        candles = get_candles(symbol)
        if len(candles) < 60:
            return

        # ── 1. Detect market regime ───────────────────────────────────────────
        regime_info = self.regime.detect(candles)
        regime      = regime_info["regime"]

        if regime != self._prev_regimes.get(symbol):
            logger.info(f"{symbol} regime → {regime}")
            self.db.log_regime(symbol, regime, regime_info["atr_pct"])
            if self._prev_regimes.get(symbol):
                asyncio.create_task(self.telegram.regime_change(symbol, regime))
            self._prev_regimes[symbol] = regime

        # ── 2. Manage open positions ──────────────────────────────────────────
        closed = await self.executor.manage_positions(symbol, candle["close"])
        for trade in closed:
            self.capital += trade["pnl"]
            self.risk.record_outcome(trade["pnl"])
            self.trades_since_retrain += 1
            if self.trades_since_retrain >= CONFIG.ml_retrain_every_n_trades:
                asyncio.create_task(self._retrain_ml(candles))
                self.trades_since_retrain = 0

        # ── 3. Check if already in position on this symbol ───────────────────
        open_positions = self.executor.open_position_count()
        if self.executor.has_position(symbol):
            return

        # ── 4. Get strategy signal ────────────────────────────────────────────
        rule_signal = strategy.evaluate()
        if rule_signal["direction"] == "flat":
            return

        # ── 5. News sentiment filter ──────────────────────────────────────────
        news_sentiment = self.news.get_sentiment_for(symbol)
        if (news_sentiment["sentiment"] == "bearish" and rule_signal["direction"] == "long" and
                news_sentiment["score"] < -0.5):
            logger.info(f"{symbol} LONG blocked by bearish news: {news_sentiment['top_headline'][:60]}")
            return
        if (news_sentiment["sentiment"] == "bullish" and rule_signal["direction"] == "short" and
                news_sentiment["score"] > 0.5):
            logger.info(f"{symbol} SHORT blocked by bullish news")
            return

        # ── 6. ML ensemble filter ─────────────────────────────────────────────
        ml_result = self.ml.evaluate(
            candles, rule_signal, min_confidence=CONFIG.ml_min_confidence
        )
        self.db.log_signal({
            "symbol": symbol,
            "direction": rule_signal["direction"],
            "confidence": rule_signal["confidence"],
            "ml_confidence": ml_result["confidence"],
            "reasons": rule_signal.get("reasons", []),
            "regime": regime,
            "acted_on": ml_result["pass"],
        })

        if not ml_result["pass"]:
            logger.debug(f"{symbol} ML filter: {ml_result.get('reason','')}")
            return

        # ── 7. Risk gates ─────────────────────────────────────────────────────
        risk_check = self.risk.pre_trade_check(
            capital=self.capital,
            daily_start=self.daily_start,
            open_positions=open_positions,
            regime=regime,
            ml_confidence=ml_result["confidence"],
        )
        if not risk_check["ok"]:
            return

        # ── 8. Calculate levels ───────────────────────────────────────────────
        price     = candle["close"]
        atr       = rule_signal.get("atr", price * 0.01)
        direction = ml_result["direction"]
        sl, tp    = self.risk.sl_tp_levels(price, direction, atr)
        size      = self.risk.position_size(
            self.capital, price, sl,
            regime_multiplier=regime_info["size_multiplier"]
        )

        if size <= 0:
            return

        # ── 9. Execute ────────────────────────────────────────────────────────
        await self.executor.open_trade({
            "symbol": symbol,
            "side": direction,
            "entry_price": price,
            "size": size,
            "sl": sl,
            "tp": tp,
            "signal_confidence": rule_signal["confidence"],
            "ml_confidence": ml_result["confidence"],
            "reasons": rule_signal.get("reasons", []),
            "regime": regime,
        })

    async def _run_backtest(self):
        """Quick backtest on each pair before going live"""
        bt = Backtester(CONFIG)
        for symbol in self.symbols[:2]:  # test first 2 pairs
            result = await bt.run(symbol)
            logger.info(
                f"Backtest {symbol}: "
                f"WR={result.win_rate:.0%} "
                f"PnL={result.total_pnl:+.2f} "
                f"Sharpe={result.sharpe:.2f} "
                f"MaxDD={result.max_drawdown:.2%}"
            )
            if result.win_rate < 0.40:
                logger.warning(f"{symbol}: low win rate in backtest — consider tuning")

    async def _retrain_ml(self, candles: list[dict]):
        """Retrain ML models on accumulated data"""
        logger.info("Retraining ML ensemble...")
        trades = self.db.get_recent_trades(200)
        await asyncio.get_event_loop().run_in_executor(
            None, self.ml.retrain, candles, trades
        )
        analysis = self.db.analyze_what_works()
        logger.info(f"Learning analysis: {analysis['best_regimes'][:2]}")

    async def _daily_reset_loop(self):
        while self.running:
            await asyncio.sleep(3600)
            now = datetime.utcnow()
            if now.hour == 0:
                self.daily_start = self.capital
                stats = self.db.get_trade_stats()
                await self.telegram.daily_summary(stats, self.capital)
                logger.info(f"Daily reset — Capital: ${self.capital:.2f}")

    async def _pair_refresh_loop(self):
        while self.running:
            await asyncio.sleep(4 * 3600)
            logger.info("Refreshing pair selection...")
            new_pairs = await select_best_pairs(CONFIG.max_pairs)
            added   = [s for s in new_pairs if s not in self.symbols]
            removed = [s for s in self.symbols if s not in new_pairs]
            for sym in added:
                self.strategies[sym] = StrategyEngine(sym)
            self.symbols = new_pairs
            if added or removed:
                logger.info(f"Pairs updated — added:{added} removed:{removed}")

    def stop(self):
        self.running = False
        stats = self.db.get_trade_stats()
        logger.info(f"\nFinal stats: {stats}")


async def main():
    qt = QuantumTrader()

    def shutdown(sig, frame):
        logger.info("Shutting down Quantum Trader...")
        qt.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    await qt.start()


if __name__ == "__main__":
    asyncio.run(main())
