"""
QUANTUM TRADER AI
═══════════════════════════════════════════════════════
Autonomous trading intelligence system.
Capital preservation first. Edge-only entries.
Continuous learning. Regime-adaptive.
═══════════════════════════════════════════════════════
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class QTConfig:
    # ── Identity ──────────────────────────────────────
    system_name: str = "Quantum Trader AI"
    version: str = "1.0.0"

    # ── Exchange ──────────────────────────────────────
    binance_api_key: str = ""
    binance_api_secret: str = ""
    bybit_api_key: str = ""
    bybit_api_secret: str = ""
    paper_trading: bool = True          # ALWAYS start True

    # ── Market ────────────────────────────────────────
    timeframe: str = "5m"              # 5m = better signal/noise than 1m
    max_pairs: int = 5                 # concurrent pairs to monitor
    auto_select_pairs: bool = True

    # ── Capital & Risk ────────────────────────────────
    initial_capital: float = 1000.0    # USDT
    risk_per_trade: float = 0.01       # 1% max risk per trade
    max_daily_drawdown: float = 0.03   # halt if down 3% today
    max_weekly_drawdown: float = 0.10  # halt if down 10% this week
    max_concurrent_positions: int = 3  # never overexposed
    min_risk_reward: float = 2.0       # minimum 2:1 R:R, no exceptions

    # ── ML ────────────────────────────────────────────
    ml_min_confidence: float = 0.62    # minimum ML confidence to trade
    ml_retrain_every_n_trades: int = 50
    ensemble_voting: bool = True       # XGBoost + LSTM + Rules all vote

    # ── Signal thresholds ─────────────────────────────
    min_signal_score: int = 3          # out of 5 indicators must agree
    min_atr_pct: float = 0.10         # skip flat/choppy markets
    max_spread_pct: float = 0.05      # skip illiquid entries

    # ── News & Sentiment ──────────────────────────────
    news_enabled: bool = True
    sentiment_weight: float = 0.15    # how much news affects signal score

    # ── Telegram ─────────────────────────────────────
    telegram_token: str = ""
    telegram_chat_id: str = ""

    # ── Database ─────────────────────────────────────
    db_path: str = "quantum_trader.db"

    # ── Backtesting ───────────────────────────────────
    backtest_days: int = 90           # 90 days of history to test on


# Global config instance (override in main.py)
CONFIG = QTConfig()
