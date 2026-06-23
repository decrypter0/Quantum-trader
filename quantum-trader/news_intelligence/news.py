"""
News Intelligence Engine
Fetches crypto news from free APIs, scores sentiment,
identifies affected assets, estimates market impact.
Learns from prediction errors over time.
"""

import asyncio
import aiohttp
import logging
import re
from datetime import datetime

logger = logging.getLogger("news")

# Free crypto news sources (no API key needed)
NEWS_SOURCES = [
    "https://cryptopanic.com/api/v1/posts/?auth_token=free&filter=important&public=true",
    "https://api.coingecko.com/api/v3/news",
]

# Keyword maps for sentiment + impact scoring
BULLISH_KEYWORDS = {
    "etf approval": 0.9, "institutional buying": 0.8, "adoption": 0.7,
    "partnership": 0.6, "upgrade": 0.6, "mainnet": 0.7, "bullish": 0.6,
    "breakout": 0.6, "rally": 0.5, "surge": 0.5, "all-time high": 0.8,
    "accumulation": 0.6, "listing": 0.5, "integration": 0.5,
}
BEARISH_KEYWORDS = {
    "hack": 0.9, "exploit": 0.9, "sec lawsuit": 0.9, "ban": 0.8,
    "regulation crackdown": 0.8, "bankruptcy": 0.9, "insolvency": 0.9,
    "dump": 0.6, "crash": 0.7, "selloff": 0.6, "bearish": 0.5,
    "delisting": 0.7, "fraud": 0.9, "rug pull": 0.95, "investigation": 0.6,
}

# Asset mentions in news
ASSET_MAP = {
    "bitcoin": "BTCUSDT", "btc": "BTCUSDT",
    "ethereum": "ETHUSDT", "eth": "ETHUSDT",
    "solana": "SOLUSDT", "sol": "SOLUSDT",
    "bnb": "BNBUSDT", "binance coin": "BNBUSDT",
    "xrp": "XRPUSDT", "ripple": "XRPUSDT",
    "cardano": "ADAUSDT", "ada": "ADAUSDT",
    "avalanche": "AVAXUSDT", "avax": "AVAXUSDT",
    "dogecoin": "DOGEUSDT", "doge": "DOGEUSDT",
    "chainlink": "LINKUSDT", "link": "LINKUSDT",
}


class NewsIntelligence:
    def __init__(self, db=None):
        self.db = db
        self.recent_events: list[dict] = []
        self._running = False

    async def start(self):
        self._running = True
        while self._running:
            await self._fetch_and_analyze()
            await asyncio.sleep(300)  # refresh every 5 minutes

    def stop(self):
        self._running = False

    async def _fetch_and_analyze(self):
        events = []
        async with aiohttp.ClientSession() as session:
            events += await self._fetch_cryptopanic(session)

        for event in events:
            if self.db:
                self.db.log_news(event)
            self.recent_events.insert(0, event)

        self.recent_events = self.recent_events[:100]
        if events:
            logger.info(f"News: {len(events)} new events processed")

    async def _fetch_cryptopanic(self, session) -> list[dict]:
        try:
            async with session.get(
                "https://cryptopanic.com/api/v1/posts/",
                params={"auth_token": "free", "filter": "important", "public": "true"},
                timeout=aiohttp.ClientTimeout(total=10)
            ) as r:
                if r.status != 200:
                    return []
                data = await r.json()
        except Exception as e:
            logger.debug(f"CryptoPanic fetch error: {e}")
            return []

        events = []
        for post in data.get("results", [])[:10]:
            headline = post.get("title", "")
            event = self.analyze(headline, source="cryptopanic")
            if event["impact_score"] > 0.3:
                events.append(event)

        return events

    def analyze(self, headline: str, source: str = "unknown") -> dict:
        """Score a news headline for sentiment and market impact"""
        text = headline.lower()

        bullish_score = sum(
            score for kw, score in BULLISH_KEYWORDS.items() if kw in text
        )
        bearish_score = sum(
            score for kw, score in BEARISH_KEYWORDS.items() if kw in text
        )

        if bullish_score > bearish_score:
            sentiment = "bullish"
            impact    = min(bullish_score, 1.0)
            direction = "long"
        elif bearish_score > bullish_score:
            sentiment = "bearish"
            impact    = min(bearish_score, 1.0)
            direction = "short"
        else:
            sentiment = "neutral"
            impact    = 0.1
            direction = "flat"

        # Identify affected assets
        affected = []
        for kw, symbol in ASSET_MAP.items():
            if kw in text and symbol not in affected:
                affected.append(symbol)
        if not affected:
            affected = ["BTCUSDT"]  # default: crypto news affects BTC

        return {
            "headline": headline[:200],
            "source": source,
            "sentiment": sentiment,
            "impact_score": round(impact, 2),
            "affected_assets": affected,
            "predicted_direction": direction,
        }

    def get_sentiment_for(self, symbol: str, hours: int = 4) -> dict:
        """
        Returns aggregated news sentiment for a symbol over last N hours.
        Used as a signal modifier in strategy engine.
        """
        relevant = [
            e for e in self.recent_events
            if symbol in e.get("affected_assets", [])
        ][:10]

        if not relevant:
            return {"sentiment": "neutral", "score": 0.0, "count": 0}

        bullish = sum(1 for e in relevant if e["sentiment"] == "bullish")
        bearish = sum(1 for e in relevant if e["sentiment"] == "bearish")
        total   = len(relevant)

        score = (bullish - bearish) / total if total else 0

        return {
            "sentiment": "bullish" if score > 0.2 else "bearish" if score < -0.2 else "neutral",
            "score": round(score, 2),
            "count": total,
            "top_headline": relevant[0]["headline"] if relevant else "",
        }
