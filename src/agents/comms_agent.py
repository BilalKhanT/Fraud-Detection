"""Communications agent - phishing exposure + user susceptibility.

Signal strength decays with distance between phishing message and transaction,
so messages in the last few days weigh more than month-old ones.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.io.loaders import ScenarioData

PHISH_PATTERNS = [
    r"\bpaypa1\b",
    r"\bamaz0n\b",
    r"\bg00gle\b",
    r"\bverify\b",
    r"\bsuspend(ed)?\b",
    r"\burgent\b",
    r"\bimmediate action\b",
    r"\bwire\s+transfer\b",
    r"\bgift\s*card\b",
    r"\baccount\s+locked\b",
    r"\bconfirm\s+identity\b",
    r"\bclick\s+here\b",
    r"\brefund\b",
    r"bit\.ly",
    r"tinyurl",
    r"secure[-\.]?login",
    r"password\s+reset",
    r"\bcrypto\b",
    r"bitcoin",
    r"\bavoid\s+suspension\b",
    r"\bimmediate\s+action\s+required\b",
    r"\brenewal\s+notice\b",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in PHISH_PATTERNS]

SUSPICIOUS_SENDER_PATTERNS = [
    r"paypa1",
    r"amaz0n",
    r"secure[^@]*@",
    r"verify[^@]*@",
    r"\.xyz>",
    r"\.top>",
    r"\.click>",
]
_COMPILED_SENDERS = [re.compile(p, re.IGNORECASE) for p in SUSPICIOUS_SENDER_PATTERNS]

SUSCEPTIBILITY_CUES = [
    "confiance vis-à-vis des messages",
    "tendance à faire confiance",
    "clicks on links",
    "falls for",
    "vulnerable",
    "trusts messages",
    "naive",
    "fiducia nei messaggi",
    "susceptible",
]


def _count_phishing_hits(text) -> int:
    if text is None:
        return 0
    try:
        s = str(text)
    except Exception:
        return 0
    if not s or s.lower() == "nan":
        return 0
    hits = 0
    for pat in _COMPILED:
        if pat.search(s):
            hits += 1
    for pat in _COMPILED_SENDERS:
        if pat.search(s):
            hits += 1
    return hits


def _user_susceptibility(description: str) -> float:
    if not description:
        return 0.0
    lower = description.lower()
    score = 0.0
    for cue in SUSCEPTIBILITY_CUES:
        if cue.lower() in lower:
            score += 0.35
    return min(score, 0.7)


class CommsAgent:
    name = "communication"

    def score(self, data: ScenarioData, lookback_days: int = 60) -> pd.DataFrame:
        tx = data.transactions
        if tx.empty:
            return pd.DataFrame(columns=["transaction_id", "communication_score", "communication_reasons"])

        phishing_events = self._precompute_events(data)
        susceptibility = {u.user_id: _user_susceptibility(u.description) for u in data.users}

        rows: list[dict] = []
        for _, row in tx.iterrows():
            sender_id = row["sender_id"] or ""
            sender_iban = row["sender_iban"] or ""
            user = data.user_by_biotag.get(sender_id) or data.user_by_iban.get(sender_iban)

            score = 0.0
            reasons: list[str] = []
            if user is not None:
                events = phishing_events.get(user.user_id, [])
                ts = row["timestamp"]
                window_scores = self._window_score(events, ts, lookback_days)
                has_phish_context = False
                if window_scores["recent_hits"] >= 2:
                    score += 0.55
                    reasons.append("recent_multiple_phishing")
                    has_phish_context = True
                elif window_scores["recent_hits"] >= 1:
                    score += 0.40
                    reasons.append("recent_phishing")
                    has_phish_context = True
                elif window_scores["window_hits"] >= 2:
                    score += 0.30
                    reasons.append("phishing_context")
                    has_phish_context = True
                elif window_scores["window_hits"] >= 1:
                    score += 0.15
                    reasons.append("phishing_context_weak")
                    has_phish_context = True

                sus = susceptibility.get(user.user_id, 0.0)
                # Susceptibility should amplify *existing* phishing context,
                # not inflate every transaction by itself.
                if sus > 0 and has_phish_context:
                    score += sus * 0.35
                    reasons.append("user_high_susceptibility")

            rows.append(
                {
                    "transaction_id": row["transaction_id"],
                    "communication_score": float(min(score, 1.0)),
                    "communication_reasons": ";".join(reasons),
                }
            )
        return pd.DataFrame(rows)

    def _precompute_events(self, data: ScenarioData) -> dict[str, list[tuple[pd.Timestamp, int]]]:
        events: dict[str, list[tuple[pd.Timestamp, int]]] = {u.user_id: [] for u in data.users}
        for user in data.users:
            msgs = data.messages_by_user.get(user.user_id, pd.DataFrame())
            if msgs.empty or "timestamp" not in msgs.columns:
                continue
            for _, row in msgs.iterrows():
                ts = row.get("timestamp")
                if pd.isna(ts):
                    continue
                hits = _count_phishing_hits(row.get("text", ""))
                if hits > 0:
                    events[user.user_id].append((ts, hits))
            events[user.user_id].sort(key=lambda x: x[0])
        return events

    def _window_score(
        self,
        events: list[tuple[pd.Timestamp, int]],
        when: pd.Timestamp,
        lookback_days: int,
    ) -> dict[str, int]:
        if pd.isna(when) or not events:
            return {"recent_hits": 0, "window_hits": 0}
        recent_cut = when - pd.Timedelta(days=7)
        window_cut = when - pd.Timedelta(days=lookback_days)
        recent_hits = 0
        window_hits = 0
        for ts, hits in events:
            if ts > when:
                continue
            if ts >= recent_cut:
                recent_hits += hits
            if ts >= window_cut:
                window_hits += hits
        return {"recent_hits": recent_hits, "window_hits": window_hits}
