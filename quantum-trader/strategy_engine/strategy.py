"""Strategy engine wrapper — imports from core"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from collections import deque
import numpy as np
import logging

logger = logging.getLogger("strategy")
REQUIRED_CANDLES = 60


class StrategyEngine:
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.candles: deque = deque(maxlen=200)

    def add_candle(self, c: dict):
        self.candles.append(c)

    def ready(self) -> bool:
        return len(self.candles) >= REQUIRED_CANDLES

    def evaluate(self) -> dict:
        if not self.ready():
            return {"direction": "flat", "confidence": 0.0, "reasons": []}

        c = np.array([x["close"]  for x in self.candles], dtype=float)
        h = np.array([x["high"]   for x in self.candles], dtype=float)
        l = np.array([x["low"]    for x in self.candles], dtype=float)
        v = np.array([x["volume"] for x in self.candles], dtype=float)

        ema9  = _ema(c, 9);  ema21 = _ema(c, 21);  ema50 = _ema(c, 50)
        rsi   = _rsi(c, 14)
        macd, sig_line = _macd(c)
        atr   = _atr(h, l, c, 14)
        atr_pct = atr / c[-1] * 100

        avg_vol = float(np.mean(v[-20:]));  vol_spike = float(v[-1]) > avg_vol * 1.2

        lp, sp = 0, 0
        rl, rs = [], []

        if ema9 > ema21 > ema50:   lp += 2; rl.append("EMA uptrend")
        elif ema9 < ema21 < ema50: sp += 2; rs.append("EMA downtrend")

        if rsi < 35:              lp += 1; rl.append(f"RSI oversold {rsi:.0f}")
        elif 45 < rsi < 65:       lp += 1; rl.append(f"RSI bullish {rsi:.0f}")
        elif rsi > 65:            sp += 1; rs.append(f"RSI overbought {rsi:.0f}")
        elif 35 < rsi < 55:       sp += 1; rs.append(f"RSI bearish {rsi:.0f}")

        if macd > sig_line and macd > 0:   lp += 1; rl.append("MACD bullish")
        elif macd < sig_line and macd < 0: sp += 1; rs.append("MACD bearish")

        if vol_spike:
            if lp > sp: lp += 1; rl.append("Volume spike")
            elif sp > lp: sp += 1; rs.append("Volume spike")

        if atr_pct < 0.08:
            return {"direction": "flat", "confidence": 0.0, "reasons": ["ATR too low"]}

        if lp >= 3 and lp > sp:
            return {"direction": "long",  "confidence": round(lp/5, 2), "reasons": rl, "atr": round(atr,4), "atr_pct": round(atr_pct,3), "rsi": round(rsi,1)}
        if sp >= 3 and sp > lp:
            return {"direction": "short", "confidence": round(sp/5, 2), "reasons": rs, "atr": round(atr,4), "atr_pct": round(atr_pct,3), "rsi": round(rsi,1)}

        return {"direction": "flat", "confidence": 0.0, "reasons": []}


def _ema(arr, p):
    k = 2.0/(p+1); v = float(arr[0])
    for x in arr[1:]: v = float(x)*k + v*(1-k)
    return v

def _rsi(c, p=14):
    d = np.diff(c[-(p+1):])
    g = np.where(d>0,d,0).mean(); ls = np.where(d<0,-d,0).mean()
    return float(100 - 100/(1+g/ls)) if ls else 100.0

def _macd(c):
    if len(c) < 26: return 0.0, 0.0
    m = _ema(c,12) - _ema(c,26)
    ms = [_ema(c[:i],12)-_ema(c[:i],26) for i in range(max(26,len(c)-9),len(c)+1)]
    return m, _ema(np.array(ms), min(9,len(ms)))

def _atr(h,l,c,p=14):
    trs=[max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1])) for i in range(1,len(c))]
    return float(np.mean(trs[-p:])) if trs else 0.0
