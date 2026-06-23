"""
Market Data Feed
Real WebSocket connections to Binance + Bybit.
Multi-symbol, auto-reconnecting, normalized output.
"""

import asyncio
import json
import logging
import aiohttp
from collections import defaultdict, deque
from typing import Callable, Awaitable

logger = logging.getLogger("market_data")

# symbol -> deque of candles
_candle_store: dict[str, deque] = defaultdict(lambda: deque(maxlen=300))
_callbacks: list[Callable] = []


def get_candles(symbol: str) -> list[dict]:
    return list(_candle_store[symbol])


def on_candle(cb: Callable[[str, dict], Awaitable]):
    _callbacks.append(cb)


async def _dispatch(symbol: str, candle: dict):
    _candle_store[symbol].append(candle)
    for cb in _callbacks:
        try:
            await cb(symbol, candle)
        except Exception as e:
            logger.error(f"Callback error: {e}")


# ── Binance Feed ──────────────────────────────────────────────────────────────

async def binance_feed(symbols: list[str], timeframe: str = "5m"):
    streams = "/".join(f"{s.lower()}@kline_{timeframe}" for s in symbols)
    url = f"wss://stream.binance.com:9443/stream?streams={streams}"

    while True:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(url, heartbeat=30) as ws:
                    logger.info(f"Binance WS connected: {len(symbols)} pairs")
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        data = json.loads(msg.data)
                        k = data.get("data", {}).get("k", {})
                        if not k or not k.get("x"):  # x=True means candle closed
                            continue
                        candle = {
                            "time":   k["t"],
                            "open":   float(k["o"]),
                            "high":   float(k["h"]),
                            "low":    float(k["l"]),
                            "close":  float(k["c"]),
                            "volume": float(k["v"]),
                            "source": "binance",
                        }
                        symbol = k["s"]
                        await _dispatch(symbol, candle)
        except Exception as e:
            logger.warning(f"Binance WS error: {e} — reconnecting in 5s")
            await asyncio.sleep(5)


# ── Bybit Feed ────────────────────────────────────────────────────────────────

async def bybit_feed(symbols: list[str], timeframe: str = "5"):
    url = "wss://stream.bybit.com/v5/public/linear"
    tf_map = {"1m": "1", "5m": "5", "15m": "15", "1h": "60"}
    tf = tf_map.get(timeframe, "5")

    while True:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(url, heartbeat=20) as ws:
                    # Subscribe to all symbols
                    await ws.send_json({
                        "op": "subscribe",
                        "args": [f"kline.{tf}.{s}" for s in symbols]
                    })
                    logger.info(f"Bybit WS connected: {len(symbols)} pairs")

                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        data = json.loads(msg.data)
                        if data.get("op") == "ping":
                            await ws.send_json({"op": "pong"})
                            continue
                        topic = data.get("topic", "")
                        if "kline" not in topic:
                            continue
                        for k in data.get("data", []):
                            if not k.get("confirm"):
                                continue
                            symbol = topic.split(".")[-1]
                            candle = {
                                "time":   k["start"],
                                "open":   float(k["open"]),
                                "high":   float(k["high"]),
                                "low":    float(k["low"]),
                                "close":  float(k["close"]),
                                "volume": float(k["volume"]),
                                "source": "bybit",
                            }
                            await _dispatch(symbol, candle)
        except Exception as e:
            logger.warning(f"Bybit WS error: {e} — reconnecting in 5s")
            await asyncio.sleep(5)


# ── Historical loader (for backtesting + ML warmup) ───────────────────────────

async def fetch_historical(symbol: str, timeframe: str = "5m",
                           limit: int = 500) -> list[dict]:
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": timeframe, "limit": limit}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params,
                                   timeout=aiohttp.ClientTimeout(total=15)) as r:
                raw = await r.json()
        candles = [{
            "time":   k[0],
            "open":   float(k[1]),
            "high":   float(k[2]),
            "low":    float(k[3]),
            "close":  float(k[4]),
            "volume": float(k[5]),
            "source": "binance_rest",
        } for k in raw]
        # Seed the candle store
        for c in candles:
            _candle_store[symbol].append(c)
        logger.info(f"Loaded {len(candles)} historical candles for {symbol}")
        return candles
    except Exception as e:
        logger.error(f"Historical fetch failed for {symbol}: {e}")
        return []


async def start_feeds(symbols: list[str], timeframe: str = "5m"):
    """Start both Binance + Bybit feeds concurrently"""
    # First warm up with historical data
    await asyncio.gather(*[fetch_historical(s, timeframe) for s in symbols])
    # Then start live feeds
    await asyncio.gather(
        binance_feed(symbols, timeframe),
        bybit_feed(symbols, timeframe),
    )
