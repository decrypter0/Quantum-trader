"""
Pair Selector
Scans Binance + Bybit for top USDT pairs by:
  - 24h volume (liquidity)
  - ATR% (volatility = opportunity)
  - Excludes stablecoins, leveraged tokens
Runs on startup and refreshes every 4 hours.
"""

import asyncio
import logging
import aiohttp
import time

logger = logging.getLogger("pairs")

BLACKLIST = {
    "USDCUSDT","BUSDUSDT","TUSDUSDT","USDPUSDT","FDUSDUSDT",
    "BTCDOMUSDT","DEFIUSDT",  # composite index tokens
}

# Leveraged token patterns
LEVERAGED = ["UP","DOWN","BULL","BEAR","3L","3S","2L","2S"]

def is_clean(symbol: str) -> bool:
    if symbol in BLACKLIST:
        return False
    for pat in LEVERAGED:
        if symbol.endswith(pat + "USDT"):
            return False
    return symbol.endswith("USDT")


async def get_binance_pairs(session: aiohttp.ClientSession, top_n=20) -> list[str]:
    try:
        async with session.get(
            "https://api.binance.com/api/v3/ticker/24hr",
            timeout=aiohttp.ClientTimeout(total=10)
        ) as r:
            data = await r.json()

        candidates = [
            d for d in data
            if is_clean(d["symbol"])
            and float(d["quoteVolume"]) > 50_000_000   # >$50M daily volume
            and float(d["priceChangePercent"]) != 0
        ]
        # Sort by quote volume descending
        candidates.sort(key=lambda x: float(x["quoteVolume"]), reverse=True)
        return [c["symbol"] for c in candidates[:top_n]]
    except Exception as e:
        logger.warning(f"Binance pair fetch failed: {e}")
        return ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]


async def get_bybit_pairs(session: aiohttp.ClientSession, top_n=20) -> list[str]:
    try:
        async with session.get(
            "https://api.bybit.com/v5/market/tickers?category=linear",
            timeout=aiohttp.ClientTimeout(total=10)
        ) as r:
            data = await r.json()

        tickers = data.get("result", {}).get("list", [])
        candidates = [
            t for t in tickers
            if is_clean(t["symbol"])
            and float(t.get("turnover24h", 0)) > 30_000_000
        ]
        candidates.sort(key=lambda x: float(x.get("turnover24h", 0)), reverse=True)
        return [c["symbol"] for c in candidates[:top_n]]
    except Exception as e:
        logger.warning(f"Bybit pair fetch failed: {e}")
        return ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


async def score_pairs(symbols: list[str], session: aiohttp.ClientSession) -> list[dict]:
    """
    Score pairs by ATR% (volatility) — more volatile = more opportunity.
    Uses last 24 klines to estimate ATR.
    """
    scored = []
    for sym in symbols[:15]:  # limit API calls
        try:
            async with session.get(
                f"https://api.binance.com/api/v3/klines",
                params={"symbol": sym, "interval": "1h", "limit": 24},
                timeout=aiohttp.ClientTimeout(total=8)
            ) as r:
                klines = await r.json()

            if not klines or isinstance(klines, dict):
                continue

            trs = []
            for i in range(1, len(klines)):
                h, l, pc = float(klines[i][2]), float(klines[i][3]), float(klines[i-1][4])
                tr = max(h - l, abs(h - pc), abs(l - pc))
                trs.append(tr)

            atr = sum(trs) / len(trs) if trs else 0
            price = float(klines[-1][4])
            atr_pct = (atr / price * 100) if price else 0

            scored.append({"symbol": sym, "atr_pct": round(atr_pct, 3), "price": price})
            await asyncio.sleep(0.1)  # rate limit

        except Exception as e:
            logger.debug(f"Scoring {sym} failed: {e}")

    # Sort by ATR% — sweet spot: 0.3% to 3% per hour
    scored = [s for s in scored if 0.2 < s["atr_pct"] < 5.0]
    scored.sort(key=lambda x: x["atr_pct"], reverse=True)
    return scored


async def select_best_pairs(max_pairs=5) -> list[str]:
    """
    Main entry: returns best trading pairs across Binance + Bybit.
    Called on startup and every 4 hours.
    """
    async with aiohttp.ClientSession() as session:
        binance_syms, bybit_syms = await asyncio.gather(
            get_binance_pairs(session),
            get_bybit_pairs(session),
        )

    # Combine unique symbols, prefer ones on both exchanges
    all_syms = list(dict.fromkeys(binance_syms + bybit_syms))
    on_both = [s for s in all_syms if s in binance_syms and s in bybit_syms]
    only_one = [s for s in all_syms if s not in on_both]
    ordered = on_both + only_one  # prioritise pairs available on both

    async with aiohttp.ClientSession() as session:
        scored = await score_pairs(ordered[:20], session)

    best = [s["symbol"] for s in scored[:max_pairs]]

    if not best:
        best = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

    logger.info(f"Selected pairs: {best}")
    for s in scored[:max_pairs]:
        logger.info(f"  {s['symbol']:12s} ATR%={s['atr_pct']:.3f}  price={s['price']}")

    return best
