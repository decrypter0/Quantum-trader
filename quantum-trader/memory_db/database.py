"""
Memory Database
SQLite-backed persistent memory for Quantum Trader.
Stores: trades, signals, regimes, news events, ML model versions.
Survives restarts. Feeds continuous learning loop.
"""

import sqlite3
import json
import logging
from datetime import datetime, timedelta
from contextlib import contextmanager
from typing import Optional

logger = logging.getLogger("memory")


class MemoryDB:
    def __init__(self, db_path: str = "quantum_trader.db"):
        self.db_path = db_path
        self._init_schema()
        logger.info(f"MemoryDB initialized: {db_path}")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self):
        with self._conn() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS trades (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol      TEXT NOT NULL,
                exchange    TEXT NOT NULL,
                side        TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price  REAL,
                size        REAL NOT NULL,
                sl          REAL NOT NULL,
                tp          REAL NOT NULL,
                pnl         REAL,
                pnl_pct     REAL,
                status      TEXT DEFAULT 'open',   -- open | closed | cancelled
                close_reason TEXT,                 -- TP | SL | MANUAL | REGIME
                signal_confidence REAL,
                ml_confidence REAL,
                signal_reasons TEXT,               -- JSON array
                regime      TEXT,
                opened_at   TEXT NOT NULL,
                closed_at   TEXT,
                duration_mins INTEGER
            );

            CREATE TABLE IF NOT EXISTS signals (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol      TEXT NOT NULL,
                direction   TEXT NOT NULL,
                confidence  REAL NOT NULL,
                ml_confidence REAL,
                reasons     TEXT,
                regime      TEXT,
                acted_on    INTEGER DEFAULT 0,
                outcome     TEXT,
                created_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS regimes (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol      TEXT NOT NULL,
                regime      TEXT NOT NULL,   -- trending_up | trending_down | ranging | volatile
                atr_pct     REAL,
                detected_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS news_events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                headline    TEXT NOT NULL,
                source      TEXT,
                sentiment   TEXT,             -- bullish | bearish | neutral
                impact_score REAL,
                affected_assets TEXT,         -- JSON array
                predicted_direction TEXT,
                actual_direction TEXT,        -- filled in after event
                prediction_correct INTEGER,
                created_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                model_type  TEXT NOT NULL,    -- xgboost | lstm | ensemble
                trained_at  TEXT NOT NULL,
                n_samples   INTEGER,
                accuracy    REAL,
                precision   REAL,
                recall      REAL,
                sharpe      REAL,
                deployed    INTEGER DEFAULT 0,
                notes       TEXT
            );

            CREATE TABLE IF NOT EXISTS performance_daily (
                date        TEXT PRIMARY KEY,
                trades      INTEGER DEFAULT 0,
                wins        INTEGER DEFAULT 0,
                losses      INTEGER DEFAULT 0,
                pnl         REAL DEFAULT 0,
                capital_end REAL,
                win_rate    REAL,
                sharpe      REAL
            );

            CREATE INDEX IF NOT EXISTS idx_trades_symbol   ON trades(symbol);
            CREATE INDEX IF NOT EXISTS idx_trades_status   ON trades(status);
            CREATE INDEX IF NOT EXISTS idx_signals_symbol  ON signals(symbol);
            CREATE INDEX IF NOT EXISTS idx_news_created    ON news_events(created_at);
            """)

    # ── Trades ─────────────────────────────────────────────────────────────────

    def open_trade(self, trade: dict) -> int:
        with self._conn() as conn:
            cur = conn.execute("""
                INSERT INTO trades
                (symbol,exchange,side,entry_price,size,sl,tp,
                 signal_confidence,ml_confidence,signal_reasons,regime,status,opened_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,'open',?)
            """, (
                trade["symbol"], trade["exchange"], trade["side"],
                trade["entry_price"], trade["size"], trade["sl"], trade["tp"],
                trade.get("signal_confidence"), trade.get("ml_confidence"),
                json.dumps(trade.get("reasons", [])),
                trade.get("regime"), trade.get("opened_at", _now())
            ))
            return cur.lastrowid

    def close_trade(self, trade_id: int, exit_price: float,
                    pnl: float, pnl_pct: float, reason: str):
        closed_at = _now()
        with self._conn() as conn:
            conn.execute("""
                UPDATE trades SET
                    exit_price=?, pnl=?, pnl_pct=?,
                    status='closed', close_reason=?, closed_at=?,
                    duration_mins = CAST(
                        (julianday(?) - julianday(opened_at)) * 1440 AS INTEGER
                    )
                WHERE id=?
            """, (exit_price, pnl, pnl_pct, reason, closed_at, closed_at, trade_id))
        self._update_daily_performance()

    def get_open_trades(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM trades WHERE status='open' ORDER BY opened_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_trades(self, n: int = 50) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM trades WHERE status='closed' ORDER BY closed_at DESC LIMIT ?", (n,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_trade_stats(self) -> dict:
        with self._conn() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                    SUM(CASE WHEN pnl <= 0 THEN 1 ELSE 0 END) as losses,
                    SUM(pnl) as total_pnl,
                    AVG(pnl) as avg_pnl,
                    MAX(pnl) as best_trade,
                    MIN(pnl) as worst_trade,
                    AVG(CASE WHEN pnl > 0 THEN pnl END) as avg_win,
                    AVG(CASE WHEN pnl <= 0 THEN pnl END) as avg_loss,
                    AVG(duration_mins) as avg_duration_mins
                FROM trades WHERE status='closed'
            """).fetchone()
        d = dict(row)
        total = d["total"] or 0
        wins  = d["wins"]  or 0
        d["win_rate"] = round(wins / total * 100, 1) if total else 0
        avg_win  = abs(d["avg_win"]  or 1)
        avg_loss = abs(d["avg_loss"] or 1)
        d["profit_factor"] = round(avg_win / avg_loss, 2) if avg_loss else 0
        return d

    # ── Signals ────────────────────────────────────────────────────────────────

    def log_signal(self, signal: dict) -> int:
        with self._conn() as conn:
            cur = conn.execute("""
                INSERT INTO signals (symbol,direction,confidence,ml_confidence,
                                     reasons,regime,acted_on,created_at)
                VALUES (?,?,?,?,?,?,?,?)
            """, (
                signal["symbol"], signal["direction"], signal["confidence"],
                signal.get("ml_confidence"),
                json.dumps(signal.get("reasons", [])),
                signal.get("regime"), int(signal.get("acted_on", False)), _now()
            ))
            return cur.lastrowid

    # ── Regimes ────────────────────────────────────────────────────────────────

    def log_regime(self, symbol: str, regime: str, atr_pct: float):
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO regimes (symbol,regime,atr_pct,detected_at) VALUES (?,?,?,?)",
                (symbol, regime, atr_pct, _now())
            )

    def get_latest_regime(self, symbol: str) -> Optional[str]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT regime FROM regimes WHERE symbol=? ORDER BY detected_at DESC LIMIT 1",
                (symbol,)
            ).fetchone()
        return row["regime"] if row else "unknown"

    # ── News ───────────────────────────────────────────────────────────────────

    def log_news(self, event: dict) -> int:
        with self._conn() as conn:
            cur = conn.execute("""
                INSERT INTO news_events
                (headline,source,sentiment,impact_score,affected_assets,
                 predicted_direction,created_at)
                VALUES (?,?,?,?,?,?,?)
            """, (
                event["headline"], event.get("source"),
                event.get("sentiment"), event.get("impact_score"),
                json.dumps(event.get("affected_assets", [])),
                event.get("predicted_direction"), _now()
            ))
            return cur.lastrowid

    def update_news_outcome(self, news_id: int, actual_direction: str):
        with self._conn() as conn:
            row = conn.execute(
                "SELECT predicted_direction FROM news_events WHERE id=?", (news_id,)
            ).fetchone()
            if row:
                correct = int(row["predicted_direction"] == actual_direction)
                conn.execute("""
                    UPDATE news_events SET actual_direction=?, prediction_correct=?
                    WHERE id=?
                """, (actual_direction, correct, news_id))

    def get_recent_news(self, hours: int = 4) -> list[dict]:
        cutoff = (datetime.utcnow() - timedelta(hours=hours)).isoformat()
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM news_events WHERE created_at > ? ORDER BY impact_score DESC",
                (cutoff,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Model versioning ───────────────────────────────────────────────────────

    def save_model_version(self, model_type: str, n_samples: int,
                            accuracy: float, sharpe: float, deploy: bool = False) -> int:
        with self._conn() as conn:
            if deploy:
                conn.execute(
                    "UPDATE model_versions SET deployed=0 WHERE model_type=?", (model_type,)
                )
            cur = conn.execute("""
                INSERT INTO model_versions
                (model_type,trained_at,n_samples,accuracy,sharpe,deployed)
                VALUES (?,?,?,?,?,?)
            """, (model_type, _now(), n_samples, accuracy, sharpe, int(deploy)))
            return cur.lastrowid

    # ── Learning analysis ─────────────────────────────────────────────────────

    def analyze_what_works(self) -> dict:
        """Periodic self-analysis: which conditions correlate with winning trades"""
        with self._conn() as conn:
            # Best performing regimes
            regimes = conn.execute("""
                SELECT regime,
                       COUNT(*) as n,
                       AVG(pnl) as avg_pnl,
                       SUM(CASE WHEN pnl>0 THEN 1 ELSE 0 END)*1.0/COUNT(*) as win_rate
                FROM trades WHERE status='closed' AND regime IS NOT NULL
                GROUP BY regime ORDER BY avg_pnl DESC
            """).fetchall()

            # Best performing symbols
            symbols = conn.execute("""
                SELECT symbol, COUNT(*) as n, AVG(pnl) as avg_pnl,
                       SUM(CASE WHEN pnl>0 THEN 1 ELSE 0 END)*1.0/COUNT(*) as win_rate
                FROM trades WHERE status='closed'
                GROUP BY symbol ORDER BY avg_pnl DESC
            """).fetchall()

            # Signal confidence vs outcome
            confidence_bins = conn.execute("""
                SELECT
                    CASE
                        WHEN signal_confidence >= 0.8 THEN 'high (>=0.8)'
                        WHEN signal_confidence >= 0.6 THEN 'medium (0.6-0.8)'
                        ELSE 'low (<0.6)'
                    END as conf_bucket,
                    COUNT(*) as n,
                    AVG(pnl) as avg_pnl,
                    SUM(CASE WHEN pnl>0 THEN 1 ELSE 0 END)*1.0/COUNT(*) as win_rate
                FROM trades WHERE status='closed'
                GROUP BY conf_bucket
            """).fetchall()

        return {
            "best_regimes": [dict(r) for r in regimes],
            "best_symbols": [dict(r) for r in symbols],
            "confidence_analysis": [dict(r) for r in confidence_bins],
        }

    def _update_daily_performance(self):
        today = datetime.utcnow().date().isoformat()
        with self._conn() as conn:
            row = conn.execute("""
                SELECT COUNT(*) as t,
                       SUM(CASE WHEN pnl>0 THEN 1 ELSE 0 END) as w,
                       SUM(CASE WHEN pnl<=0 THEN 1 ELSE 0 END) as l,
                       SUM(pnl) as p
                FROM trades WHERE status='closed' AND DATE(closed_at)=?
            """, (today,)).fetchone()
            t, w, l, p = row["t"] or 0, row["w"] or 0, row["l"] or 0, row["p"] or 0
            conn.execute("""
                INSERT INTO performance_daily (date,trades,wins,losses,pnl,win_rate)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(date) DO UPDATE SET
                    trades=excluded.trades, wins=excluded.wins,
                    losses=excluded.losses, pnl=excluded.pnl,
                    win_rate=excluded.win_rate
            """, (today, t, w, l, round(p, 4), round(w/t*100, 1) if t else 0))

    def get_daily_performance(self, days: int = 30) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM performance_daily ORDER BY date DESC LIMIT ?", (days,)
            ).fetchall()
        return [dict(r) for r in rows]


def _now() -> str:
    return datetime.utcnow().isoformat()
