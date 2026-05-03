"""Behavior agent - scores per-sender anomalies based on historical activity.

Designed to be noise-resistant on tiny histories (only fires strong penalties
once the sender has enough observations) and aware of entity recipient codes
(EMP, ABIT, ACC*, RES, INS, UTL) that typically represent recurring
counterparts.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


ENTITY_RECIPIENT_RE = re.compile(
    r"^(EMP|ABIT|ACCRN|ACCST|ACC|RES|UTL|INS|GOV|TAX|PAY|SUB|SRV)\d+$",
    re.IGNORECASE,
)
BENIGN_DESC_RE = re.compile(
    r"\b(salary|payroll|rent|bill|invoice|subscription|tax|utility|insurance|"
    r"electric|internet|gas\s|water\s|municipal|refund\s*receipt|loan\s+payment)\b",
    re.IGNORECASE,
)


def _looks_like_entity(recipient_id: str) -> bool:
    return bool(ENTITY_RECIPIENT_RE.match(recipient_id or ""))


def _looks_benign_description(desc: str) -> bool:
    return bool(BENIGN_DESC_RE.search(desc or ""))


class BehaviorAgent:
    name = "behavior"

    def score(self, tx: pd.DataFrame) -> pd.DataFrame:
        if tx.empty:
            return pd.DataFrame(columns=["transaction_id", "behavior_score", "behavior_reasons"])

        df = tx.sort_values(["sender_id", "timestamp"]).reset_index(drop=True)
        out_scores = np.zeros(len(df), dtype=float)
        out_reasons: list[str] = []

        seen_recipients: dict[str, set[str]] = {}
        amount_history: dict[str, list[float]] = {}
        type_history: dict[str, dict[str, int]] = {}

        for idx, row in df.iterrows():
            sender = row["sender_id"] or ""
            recipient = row["recipient_id"] or ""
            amt = float(row["amount"] or 0.0)
            ttype = row["transaction_type"] or ""
            desc = row.get("description") or ""

            sender_seen = seen_recipients.setdefault(sender, set())
            hist_amounts = amount_history.setdefault(sender, [])
            type_counts = type_history.setdefault(sender, {})

            score = 0.0
            reasons: list[str] = []
            benign = _looks_benign_description(desc)
            entity_recipient = _looks_like_entity(recipient)

            if recipient and recipient not in sender_seen:
                if len(sender_seen) >= 3 and not entity_recipient and not benign:
                    score += 0.35
                    reasons.append("first_seen_recipient")
                elif len(sender_seen) >= 3 and entity_recipient:
                    score += 0.05
                    reasons.append("first_seen_entity_recipient")

            if len(hist_amounts) >= 5:
                med = float(np.median(hist_amounts))
                mad = float(np.median(np.abs(np.asarray(hist_amounts) - med))) or 1.0
                z = abs(amt - med) / (1.4826 * mad)
                ratio = amt / max(med, 1.0)
                if z >= 8 or ratio >= 8.0:
                    score += 0.45
                    reasons.append("extreme_amount")
                elif z >= 4 or ratio >= 4.0:
                    score += 0.25
                    reasons.append("amount_outlier")
            elif len(hist_amounts) >= 2:
                prior_max = max(hist_amounts) if hist_amounts else 0.0
                if amt >= max(prior_max * 5, 3000):
                    score += 0.25
                    reasons.append("early_history_large_amount")

            total_types = sum(type_counts.values())
            if total_types >= 5:
                share = type_counts.get(ttype, 0) / max(total_types, 1)
                if share == 0:
                    score += 0.25
                    reasons.append("new_transaction_type")

            balance_after = row.get("balance_after")
            if pd.notna(balance_after) and balance_after < -500:
                score += 0.20
                reasons.append("negative_balance")
            if pd.notna(balance_after) and amt > 0 and (balance_after + amt) > 0:
                drain_ratio = amt / max(balance_after + amt, 1.0)
                if drain_ratio >= 0.85 and amt >= 1000:
                    score += 0.15
                    reasons.append("high_balance_drain")

            if not desc.strip() and ttype in {"e-commerce", "direct debit"} and amt >= 200:
                score += 0.15
                reasons.append("empty_description")

            if benign:
                score -= 0.10
                reasons.append("benign_description_keyword")
            if entity_recipient and recipient in sender_seen:
                score -= 0.05
                reasons.append("recurring_entity_recipient")

            out_scores[idx] = float(np.clip(score, 0.0, 1.0))
            out_reasons.append(";".join(reasons))

            sender_seen.add(recipient)
            hist_amounts.append(amt)
            type_counts[ttype] = type_counts.get(ttype, 0) + 1

        df_out = df[["transaction_id"]].copy()
        df_out["behavior_score"] = out_scores
        df_out["behavior_reasons"] = out_reasons
        return df_out
