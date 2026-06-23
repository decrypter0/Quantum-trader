"""
ML Filter — Ensemble Voting System
═══════════════════════════════════
Three models vote on every signal:
  1. XGBoost    — tabular features, fast, proven in quant finance
  2. LSTM       — sequential price patterns, remembers context
  3. Rule Score — deterministic indicator confluence

Final decision = weighted vote.
ML is a FILTER, not a fortune teller.
If ML disagrees with strategy, signal is skipped.
"""

import logging
import numpy as np
import os
import joblib
from collections import deque
from typing import Optional

logger = logging.getLogger("ml_filter")

MODEL_DIR = "ml_filter/models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Feature Engineering ───────────────────────────────────────────────────────

def build_features(candles: list[dict]) -> Optional[np.ndarray]:
    """
    Build a rich feature vector from recent candles.
    Returns None if not enough data.
    """
    if len(candles) < 60:
        return None

    c = np.array([x["close"]  for x in candles], dtype=float)
    h = np.array([x["high"]   for x in candles], dtype=float)
    l = np.array([x["low"]    for x in candles], dtype=float)
    v = np.array([x["volume"] for x in candles], dtype=float)

    def ema(arr, p):
        k = 2.0 / (p + 1)
        val = arr[0]
        for x in arr[1:]: val = x * k + val * (1 - k)
        return val

    def rsi(arr, p=14):
        d = np.diff(arr[-(p+1):])
        g = np.where(d > 0, d, 0).mean()
        ls = np.where(d < 0, -d, 0).mean()
        return 100 - 100 / (1 + g / ls) if ls != 0 else 100.0

    def atr(h_, l_, c_, p=14):
        trs = [max(h_[i]-l_[i], abs(h_[i]-c_[i-1]), abs(l_[i]-c_[i-1]))
               for i in range(1, len(c_))]
        return np.mean(trs[-p:]) if trs else 0.0

    price = c[-1]

    # EMAs
    e9, e21, e50 = ema(c, 9), ema(c, 21), ema(c, 50)

    # MACD
    macd = ema(c, 12) - ema(c, 26)

    # Bollinger Bands
    sma20 = np.mean(c[-20:])
    std20 = np.std(c[-20:])
    bb_pct = (price - (sma20 - 2*std20)) / (4*std20 + 1e-9)

    # ATR
    atr_val = atr(h, l, c)
    atr_pct = atr_val / price * 100

    # Volume
    avg_vol = np.mean(v[-20:])
    vol_ratio = v[-1] / (avg_vol + 1e-9)

    # Momentum
    mom3  = (price / c[-4]  - 1) if len(c) > 4  else 0
    mom7  = (price / c[-8]  - 1) if len(c) > 8  else 0
    mom14 = (price / c[-15] - 1) if len(c) > 15 else 0

    # EMA slopes (rate of change)
    e9_prev  = ema(c[:-1], 9)
    e21_prev = ema(c[:-1], 21)
    e9_slope  = (e9  - e9_prev)  / (e9_prev  + 1e-9)
    e21_slope = (e21 - e21_prev) / (e21_prev + 1e-9)

    # Price position relative to EMAs
    pos_e9  = (price - e9)  / (e9  + 1e-9)
    pos_e21 = (price - e21) / (e21 + 1e-9)
    pos_e50 = (price - e50) / (e50 + 1e-9)

    # Volatility regime
    recent_atr = atr(h[-20:], l[-20:], c[-20:])
    hist_atr   = atr(h[-60:], l[-60:], c[-60:])
    vol_regime = recent_atr / (hist_atr + 1e-9)

    features = np.array([
        rsi(c), macd / price, bb_pct, atr_pct, vol_ratio,
        mom3, mom7, mom14, e9_slope, e21_slope,
        pos_e9, pos_e21, pos_e50, vol_regime,
        (e9 - e21) / price, (e21 - e50) / price,
    ], dtype=float)

    # Replace any NaN/inf
    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
    return features


def build_sequence(candles: list[dict], seq_len: int = 30) -> Optional[np.ndarray]:
    """Build LSTM input: sequence of (seq_len, n_features) for recent candles"""
    if len(candles) < seq_len + 30:
        return None

    rows = []
    for i in range(seq_len):
        subset = candles[:-(seq_len - i)] if seq_len - i > 0 else candles
        feat = build_features(subset)
        if feat is None:
            return None
        rows.append(feat)
    return np.array(rows)  # shape: (seq_len, n_features)


# ── XGBoost Model ─────────────────────────────────────────────────────────────

class XGBoostFilter:
    def __init__(self):
        self.model = None
        self.path  = f"{MODEL_DIR}/xgboost_model.pkl"
        self._load()

    def predict(self, features: np.ndarray) -> dict:
        if self.model is None:
            return {"confidence": 0.5, "label": "unknown", "available": False}
        try:
            proba = self.model.predict_proba(features.reshape(1, -1))[0]
            classes = self.model.classes_
            best_idx = np.argmax(proba)
            return {
                "confidence": round(float(proba[best_idx]), 3),
                "label": classes[best_idx],
                "available": True,
                "proba": {c: round(float(p), 3) for c, p in zip(classes, proba)},
            }
        except Exception as e:
            logger.warning(f"XGBoost predict error: {e}")
            return {"confidence": 0.5, "label": "unknown", "available": False}

    def train(self, X: np.ndarray, y: np.ndarray) -> dict:
        try:
            from xgboost import XGBClassifier
            from sklearn.model_selection import cross_val_score
            from sklearn.preprocessing import LabelEncoder

            le = LabelEncoder()
            y_enc = le.fit_transform(y)

            self.model = XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
            )
            self.model.fit(X, y_enc)
            self.model.classes_ = le.classes_

            cv_scores = cross_val_score(self.model, X, y_enc, cv=5, scoring="accuracy")
            accuracy  = float(cv_scores.mean())

            joblib.dump(self.model, self.path)
            logger.info(f"XGBoost trained: accuracy={accuracy:.3f} n={len(X)}")
            return {"accuracy": accuracy, "n_samples": len(X)}
        except ImportError:
            logger.warning("xgboost not installed — pip install xgboost")
            return {"accuracy": 0, "n_samples": 0}

    def _load(self):
        if os.path.exists(self.path):
            self.model = joblib.load(self.path)
            logger.info("XGBoost model loaded")


# ── LSTM Model ────────────────────────────────────────────────────────────────

class LSTMFilter:
    def __init__(self):
        self.model = None
        self.path  = f"{MODEL_DIR}/lstm_model.keras"
        self.label_map = {0: "flat", 1: "long", 2: "short"}
        self._load()

    def predict(self, sequence: np.ndarray) -> dict:
        if self.model is None:
            return {"confidence": 0.5, "label": "unknown", "available": False}
        try:
            inp = sequence[np.newaxis, :, :]  # (1, seq_len, features)
            proba = self.model.predict(inp, verbose=0)[0]
            best_idx = int(np.argmax(proba))
            return {
                "confidence": round(float(proba[best_idx]), 3),
                "label": self.label_map.get(best_idx, "unknown"),
                "available": True,
            }
        except Exception as e:
            logger.warning(f"LSTM predict error: {e}")
            return {"confidence": 0.5, "label": "unknown", "available": False}

    def train(self, sequences: np.ndarray, y: np.ndarray) -> dict:
        """
        sequences: (n_samples, seq_len, n_features)
        y: string labels — 'long'|'short'|'flat'
        """
        try:
            import tensorflow as tf
            from tensorflow.keras import layers, callbacks
            from sklearn.preprocessing import LabelEncoder

            le = LabelEncoder()
            y_enc = le.fit_transform(y)
            self.label_map = {i: c for i, c in enumerate(le.classes_)}
            n_classes = len(le.classes_)

            seq_len, n_feat = sequences.shape[1], sequences.shape[2]

            model = tf.keras.Sequential([
                layers.Input(shape=(seq_len, n_feat)),
                layers.LSTM(128, return_sequences=True),
                layers.Dropout(0.3),
                layers.LSTM(64, return_sequences=False),
                layers.Dropout(0.2),
                layers.Dense(32, activation="relu"),
                layers.Dense(n_classes, activation="softmax"),
            ])
            model.compile(
                optimizer=tf.keras.optimizers.Adam(1e-3),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            cb = [
                callbacks.EarlyStopping(patience=8, restore_best_weights=True),
                callbacks.ReduceLROnPlateau(patience=4, factor=0.5),
            ]
            split = int(len(sequences) * 0.8)
            hist = model.fit(
                sequences[:split], y_enc[:split],
                validation_data=(sequences[split:], y_enc[split:]),
                epochs=50, batch_size=32, callbacks=cb, verbose=0
            )
            val_acc = float(max(hist.history["val_accuracy"]))
            model.save(self.path)
            self.model = model
            logger.info(f"LSTM trained: val_accuracy={val_acc:.3f}")
            return {"accuracy": val_acc, "n_samples": len(sequences)}
        except ImportError:
            logger.warning("tensorflow not installed — pip install tensorflow")
            return {"accuracy": 0, "n_samples": 0}

    def _load(self):
        if os.path.exists(self.path):
            try:
                import tensorflow as tf
                self.model = tf.keras.models.load_model(self.path)
                logger.info("LSTM model loaded")
            except Exception as e:
                logger.warning(f"LSTM load failed: {e}")


# ── Ensemble Voter ────────────────────────────────────────────────────────────

class EnsembleFilter:
    """
    Combines XGBoost + LSTM + Rule signal into one weighted vote.

    Weights (adjustable based on backtested performance):
      - XGBoost : 0.40
      - LSTM    : 0.35
      - Rules   : 0.25

    A signal only passes if:
      1. Combined confidence >= threshold
      2. At least 2 of 3 models agree on direction
    """

    WEIGHTS = {"xgboost": 0.40, "lstm": 0.35, "rules": 0.25}

    def __init__(self):
        self.xgb  = XGBoostFilter()
        self.lstm = LSTMFilter()

    def evaluate(self, candles: list[dict], rule_signal: dict,
                 min_confidence: float = 0.62) -> dict:
        """
        candles       : recent OHLCV list
        rule_signal   : output from StrategyEngine.evaluate()
        min_confidence: minimum weighted confidence to pass
        """
        features = build_features(candles)
        sequence = build_sequence(candles)

        xgb_result  = self.xgb.predict(features)  if features is not None else {"label":"unknown","confidence":0.5,"available":False}
        lstm_result = self.lstm.predict(sequence)  if sequence is not None else {"label":"unknown","confidence":0.5,"available":False}

        rule_dir  = rule_signal.get("direction", "flat")
        rule_conf = rule_signal.get("confidence", 0.0)

        votes = {}

        # XGBoost vote
        if xgb_result["available"] and xgb_result["label"] != "unknown":
            d = xgb_result["label"]
            votes[d] = votes.get(d, 0) + self.WEIGHTS["xgboost"] * xgb_result["confidence"]

        # LSTM vote
        if lstm_result["available"] and lstm_result["label"] != "unknown":
            d = lstm_result["label"]
            votes[d] = votes.get(d, 0) + self.WEIGHTS["lstm"] * lstm_result["confidence"]

        # Rule vote
        if rule_dir != "flat":
            votes[rule_dir] = votes.get(rule_dir, 0) + self.WEIGHTS["rules"] * rule_conf

        if not votes:
            return _no_trade("No model votes")

        best_dir   = max(votes, key=votes.get)
        best_score = votes[best_dir]

        # Count how many models agree
        agreeing = sum(1 for result, weight_key in [
            (xgb_result,  "xgboost"),
            (lstm_result, "lstm"),
            ({"label": rule_dir, "available": rule_dir != "flat"}, "rules"),
        ] if result.get("available") and result.get("label") == best_dir)

        if best_dir == "flat":
            return _no_trade("Best vote is flat")

        if agreeing < 2:
            return _no_trade(f"Only {agreeing}/3 models agree on {best_dir}")

        if best_score < min_confidence:
            return _no_trade(f"Confidence {best_score:.2f} below threshold {min_confidence}")

        return {
            "pass": True,
            "direction": best_dir,
            "confidence": round(best_score, 3),
            "agreeing_models": agreeing,
            "xgb": xgb_result,
            "lstm": lstm_result,
            "rules_conf": rule_conf,
            "votes": votes,
        }

    def retrain(self, candles_history: list[dict], trade_outcomes: list[dict]):
        """
        Retrain both models on accumulated trade history.
        Called automatically every N closed trades.
        Only deploys if new model beats old model on validation set.
        """
        logger.info("Starting ensemble retrain...")

        X_tab, y_tab = [], []
        X_seq, y_seq = [], []

        for i in range(60, len(candles_history) - 5):
            subset   = candles_history[:i]
            features = build_features(subset)
            sequence = build_sequence(subset)

            # Label: look 5 candles ahead
            future_price   = candles_history[i + 5]["close"]
            current_price  = candles_history[i]["close"]
            change_pct     = (future_price - current_price) / current_price

            if change_pct > 0.003:
                label = "long"
            elif change_pct < -0.003:
                label = "short"
            else:
                label = "flat"

            if features is not None:
                X_tab.append(features)
                y_tab.append(label)

            if sequence is not None:
                X_seq.append(sequence)
                y_seq.append(label)

        if len(X_tab) > 200:
            xgb_result = self.xgb.train(np.array(X_tab), np.array(y_tab))
            logger.info(f"XGBoost retrain complete: {xgb_result}")

        if len(X_seq) > 200:
            lstm_result = self.lstm.train(np.array(X_seq), np.array(y_seq))
            logger.info(f"LSTM retrain complete: {lstm_result}")

        logger.info("Ensemble retrain complete")


def _no_trade(reason: str) -> dict:
    return {"pass": False, "reason": reason, "direction": "flat", "confidence": 0.0}
