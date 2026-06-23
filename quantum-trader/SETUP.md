# QUANTUM TRADER AI — Setup Guide

## Structure
```
quantum-trader/
├── main.py                    ← Start here
├── config.py                  ← All settings
├── requirements.txt
├── market_data/
│   ├── feed.py                ← Binance + Bybit WebSocket
│   └── regime.py              ← Market regime detector (ADX/ATR/Hurst)
├── strategy_engine/
│   └── strategy.py            ← EMA + RSI + MACD + Volume signals
├── ml_filter/
│   └── ensemble.py            ← XGBoost + LSTM voting ensemble
├── news_intelligence/
│   └── news.py                ← Crypto news sentiment scoring
├── risk_engine/
│   └── risk.py                ← All safety gates + position sizing
├── execution_engine/
│   └── executor.py            ← Paper + live order execution
├── memory_db/
│   └── database.py            ← SQLite — every trade/signal/regime/news
├── backtesting/
│   └── backtester.py          ← Pre-launch validation
├── telegram_alerts/
│   └── telegram.py            ← Instant notifications
└── core/
    └── pairs.py               ← Auto pair selector (Binance + Bybit scan)
```

## Step 1 — Install
```bash
pip install -r requirements.txt
# TensorFlow is optional (heavy). Remove it from requirements.txt
# if deploying on Railway free tier — XGBoost alone is strong.
```

## Step 2 — Configure (config.py)
```python
# Minimum config to start paper trading (no API keys needed):
CONFIG = QTConfig(
    paper_trading=True,       # start here ALWAYS
    initial_capital=1000.0,
)

# Add Telegram for alerts (free):
# 1. Message @BotFather on Telegram → create bot → get token
# 2. Message @userinfobot → get your chat_id
CONFIG.telegram_token   = "your_bot_token"
CONFIG.telegram_chat_id = "your_chat_id"

# Add exchange keys ONLY when ready for live:
CONFIG.binance_api_key    = "..."
CONFIG.binance_api_secret = "..."
CONFIG.bybit_api_key      = "..."
CONFIG.bybit_api_secret   = "..."
CONFIG.paper_trading      = False  # ONLY after 30+ days paper profit
```

## Step 3 — Run
```bash
python main.py
```

Bot will:
1. Auto-select best 5 pairs (scans Binance + Bybit by volume + ATR)
2. Load 500 historical candles per pair (ML warmup)
3. Run pre-launch backtest on top 2 pairs
4. Start live WebSocket feeds
5. Begin trading (paper mode by default)

## Step 4 — Deploy to Railway (for S23 PWA)
```bash
git init && git add . && git commit -m "Quantum Trader AI"
gh repo create quantum-trader --private --push --source=.
```
Then Railway → New Project → Deploy from GitHub.

## Step 5 — ML Training
Models train automatically every 50 closed trades.
To manually trigger:
```python
from ml_filter.ensemble import EnsembleFilter
ml = EnsembleFilter()
ml.retrain(candles, trades)
```

## Step 6 — Monitor
- Logs: `quantum_trader.log`
- Database: `quantum_trader.db` (open with DB Browser for SQLite)
- Telegram: real-time alerts on every trade

## Production Checklist
- [ ] Run paper trading for minimum 30 days
- [ ] Win rate > 50% in paper mode
- [ ] Sharpe ratio > 1.0 in backtest
- [ ] Profit factor > 1.5
- [ ] Max drawdown < 15%
- [ ] THEN set paper_trading = False
- [ ] Start with small capital (10-20% of intended amount)
- [ ] Monitor daily for first 2 weeks
