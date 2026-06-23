"""
Market Regime Detector
Classifies current market into one of 4 regimes:
  - trending_up   : strong uptrend, favor longs
  - trending_down : strong downtrend, favor shorts
  - ranging       : sideways chop, reduce size or skip
  - volatile      : high ATR with no direction, skip entirely

Regime affects:
  - Which signals are valid
  - Position sizing multiplier
  - Stop loss distance
"""

import numpy as np
import logging

logger = logging.getLogger("regime")


class RegimeDetector:

    def detect(self, candles: list[dict]) -> dict:
        if len(candles) < 50:
            return {"regime": "unknown", "confidence": 0.0, "size_multiplier": 0.5}

        c = np.array([x["close"]  for x in candles], dtype=float)
        h = np.array([x["high"]   for x in candles], dtype=float)
        l = np.array([x["low"]    for x in candles], dtype=float)
        v = np.array([x["volume"] for x in candles], dtype=float)

        # ── ADX (trend strength) ──────────────────────────────────────────────
        adx = self._adx(h, l, c, period=14)

        # ── ATR % (volatility) ────────────────────────────────────────────────
        atr = self._atr(h, l, c, 14)
        atr_pct = atr / c[-1] * 100

        # Historical ATR for comparison
        hist_atr = self._atr(h[-60:], l[-60:], c[-60:], 14) if len(c) >= 60 else atr
        vol_ratio = atr / (hist_atr + 1e-9)

        # ── EMA direction ─────────────────────────────────────────────────────
        ema20 = self._ema(c, 20)
        ema50 = self._ema(c, 50)
        ema_bullish = ema20 > ema50
        ema_bearish = ema20 < ema50

        # ── Price position (Hurst exponent approximation) ─────────────────────
        # Simple: compare price range vs expected random walk
        price_range = (max(c[-20:]) - min(c[-20:])) / c[-20]
        random_walk_expected = atr_pct * np.sqrt(20) / 100
        hurst_proxy = price_range / (random_walk_expected + 1e-9)
        # >1.2 = trending, <0.8 = mean-reverting

        # ── Classify ──────────────────────────────────────────────────────────
        regime = "unknown"
        confidence = 0.0
        size_multiplier = 1.0

        if vol_ratio > 2.5 or atr_pct > 3.0:
            regime = "volatile"
            confidence = min(vol_ratio / 3.0, 1.0)
            size_multiplier = 0.3   # very small size in chaos

        elif adx > 25 and hurst_proxy > 1.1:
            if ema_bullish and c[-1] > ema20:
                regime = "trending_up"
                confidence = min(adx / 50, 1.0)
                size_multiplier = 1.0   # full size in clean trend
            elif ema_bearish and c[-1] < ema20:
                regime = "trending_down"
                confidence = min(adx / 50, 1.0)
                size_multiplier = 1.0
            else:
                regime = "ranging"
                confidence = 0.6
                size_multiplier = 0.6

        else:
            regime = "ranging"
            confidence = 0.7
            size_multiplier = 0.6   # smaller in sideways

        logger.debug(
            f"Regime={regime} ADX={adx:.1f} ATR%={atr_pct:.2f} "
            f"VolRatio={vol_ratio:.2f} Hurst={hurst_proxy:.2f}"
        )

        return {
            "regime": regime,
            "confidence": round(confidence, 2),
            "size_multiplier": size_multiplier,
            "adx": round(adx, 1),
            "atr_pct": round(atr_pct, 3),
            "vol_ratio": round(vol_ratio, 2),
            "ema_bullish": ema_bullish,
        }

    @staticmethod
    def is_tradeable(regime: str) -> bool:
        return regime in ("trending_up", "trending_down")

    # ── Indicator math ────────────────────────────────────────────────────────

    @staticmethod
    def _ema(arr, period):
        k = 2.0 / (period + 1)
        v = float(arr[0])
        for x in arr[1:]: v = float(x) * k + v * (1 - k)
        return v

    @staticmethod
    def _atr(h, l, c, period=14):
        trs = [max(h[i]-l[i], abs(h[i]-c[i-1]), abs(l[i]-c[i-1]))
               for i in range(1, len(c))]
        return float(np.mean(trs[-period:])) if trs else 0.0

    @staticmethod
    def _adx(h, l, c, period=14):
        """Average Directional Index — measures trend strength (0-100)"""
        if len(c) < period + 2:
            return 0.0
        plus_dm, minus_dm, trs = [], [], []
        for i in range(1, len(c)):
            up   = float(h[i]) - float(h[i-1])
            down = float(l[i-1]) - float(l[i])
            plus_dm.append(up   if up > down and up > 0   else 0)
            minus_dm.append(down if down > up and down > 0 else 0)
            trs.append(max(h[i]-l[i], abs(h[i]-c[i-1]), abs(l[i]-c[i-1])))

        def smooth(arr, p):
            s = sum(arr[:p])
            out = [s]
            for x in arr[p:]:
                s = s - s/p + x
                out.append(s)
            return out

        atr_s   = smooth(trs,      period)
        pdm_s   = smooth(plus_dm,  period)
        mdm_s   = smooth(minus_dm, period)

        di_plus  = [100 * p / (a + 1e-9) for p, a in zip(pdm_s, atr_s)]
        di_minus = [100 * m / (a + 1e-9) for m, a in zip(mdm_s, atr_s)]
        dx       = [100 * abs(p - m) / (p + m + 1e-9) for p, m in zip(di_plus, di_minus)]

        return float(np.mean(dx[-period:])) if dx else 0.0
