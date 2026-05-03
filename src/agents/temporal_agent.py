"""Temporal agent - scores bursty / off-hour / sudden-shift transactions per sender."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TemporalAgent:
    name = "temporal"

    def score(self, tx: pd.DataFrame) -> pd.DataFrame:
        if tx.empty:
            return pd.DataFrame(columns=["transaction_id", "temporal_score", "temporal_reasons"])
        df = tx.sort_values(["sender_id", "timestamp"]).reset_index(drop=True)
        scores = np.zeros(len(df), dtype=float)
        reasons_all: list[str] = []

        hours_history: dict[str, list[int]] = {}
        last_ts: dict[str, pd.Timestamp] = {}
        rolling_count: dict[str, list[pd.Timestamp]] = {}

        for idx, row in df.iterrows():
            sender = row["sender_id"] or ""
            ts = row["timestamp"]
            reasons: list[str] = []
            score = 0.0
            if pd.isna(ts):
                reasons_all.append("")
                continue

            hour = ts.hour
            hist_hours = hours_history.setdefault(sender, [])
            if hist_hours and len(hist_hours) >= 5:
                hist_arr = np.asarray(hist_hours)
                hour_freq = float(np.mean(np.abs(hist_arr - hour) <= 2))
                if hour_freq < 0.05:
                    score += 0.30
                    reasons.append("off_hour_shift")
                elif hour_freq < 0.15:
                    score += 0.15
                    reasons.append("unusual_hour")
            if hour >= 23 or hour <= 4:
                score += 0.10
                reasons.append("late_night")

            prev = last_ts.get(sender)
            if prev is not None:
                delta = (ts - prev).total_seconds()
                if 0 <= delta <= 60:
                    score += 0.25
                    reasons.append("rapid_succession")

            window = rolling_count.setdefault(sender, [])
            window.append(ts)
            cutoff = ts - pd.Timedelta(hours=24)
            window[:] = [t for t in window if t >= cutoff]
            if len(window) >= 5:
                score += 0.20
                reasons.append("burst_24h")

            scores[idx] = min(score, 1.0)
            reasons_all.append(";".join(reasons))
            hist_hours.append(hour)
            last_ts[sender] = ts

        df_out = df[["transaction_id"]].copy()
        df_out["temporal_score"] = scores
        df_out["temporal_reasons"] = reasons_all
        return df_out
