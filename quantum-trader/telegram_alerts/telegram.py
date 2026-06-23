"""
Telegram Alerts
Sends instant notifications for: trade entry, TP/SL hit,
daily summary, risk limit alerts, regime changes.
"""

import aiohttp
import asyncio
import logging
from datetime import datetime

logger = logging.getLogger("telegram")


class TelegramBot:
    def __init__(self, token: str, chat_id: str):
        self.token   = token
        self.chat_id = chat_id
        self.enabled = bool(token and chat_id)
        if not self.enabled:
            logger.info("Telegram disabled (no token/chat_id)")

    async def send(self, text: str):
        if not self.enabled:
            return
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        try:
            async with aiohttp.ClientSession() as s:
                await s.post(url, json={
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": "HTML"
                }, timeout=aiohttp.ClientTimeout(total=8))
        except Exception as e:
            logger.warning(f"Telegram send failed: {e}")

    async def trade_opened(self, trade: dict):
        side_emoji = "🟢" if trade["side"] == "long" else "🔴"
        await self.send(
            f"{side_emoji} <b>TRADE OPENED</b>\n"
            f"Symbol: <code>{trade['symbol']}</code>\n"
            f"Side:   <b>{trade['side'].upper()}</b>\n"
            f"Entry:  <code>{trade['entry_price']:.4f}</code>\n"
            f"SL:     <code>{trade['sl']:.4f}</code>\n"
            f"TP:     <code>{trade['tp']:.4f}</code>\n"
            f"Size:   <code>{trade['size']}</code>\n"
            f"ML Conf: <code>{trade.get('ml_confidence', 0):.0%}</code>\n"
            f"Regime: <code>{trade.get('regime', 'unknown')}</code>"
        )

    async def trade_closed(self, trade: dict):
        pnl   = trade.get("pnl", 0)
        emoji = "✅" if pnl > 0 else "❌"
        reason = trade.get("close_reason", "")
        await self.send(
            f"{emoji} <b>TRADE CLOSED — {reason}</b>\n"
            f"Symbol: <code>{trade['symbol']}</code>\n"
            f"Side:   <b>{trade['side'].upper()}</b>\n"
            f"Entry:  <code>{trade['entry_price']:.4f}</code>\n"
            f"Exit:   <code>{trade['exit_price']:.4f}</code>\n"
            f"PnL:    <b>{'+'if pnl>0 else ''}{pnl:.2f} USDT</b>\n"
            f"Return: <code>{trade.get('pnl_pct',0):.2%}</code>"
        )

    async def risk_alert(self, message: str):
        await self.send(f"⚠️ <b>RISK ALERT</b>\n{message}")

    async def daily_summary(self, stats: dict, capital: float):
        wr   = stats.get("win_rate", 0)
        pnl  = stats.get("total_pnl", 0)
        trades = stats.get("total", 0)
        await self.send(
            f"📊 <b>DAILY SUMMARY</b>\n"
            f"Capital:    <code>${capital:.2f}</code>\n"
            f"Trades:     <code>{trades}</code>\n"
            f"Win Rate:   <code>{wr}%</code>\n"
            f"Total PnL:  <b>{'+'if pnl>0 else ''}{pnl:.2f} USDT</b>\n"
            f"Profit Factor: <code>{stats.get('profit_factor',0):.2f}</code>"
        )

    async def regime_change(self, symbol: str, new_regime: str):
        emoji = {"trending_up":"🟢","trending_down":"🔴","ranging":"🟡","volatile":"🟠"}.get(new_regime,"⚪")
        await self.send(
            f"{emoji} <b>REGIME CHANGE</b>\n"
            f"{symbol}: <code>{new_regime.upper()}</code>"
        )
