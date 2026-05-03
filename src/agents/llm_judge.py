"""LLM judge agent - adjudicates borderline/high-risk transactions.

The actual API call is decorated with @observe(as_type="generation") so Langfuse
captures model, input/output, and usage automatically (see LANGFUSE_BLUEPRINT.md).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import pandas as pd

from langfuse import observe

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore

from src.io.loaders import ScenarioData


@dataclass
class LLMConfig:
    model: str
    temperature: float
    max_tokens: int
    batch_size: int
    request_timeout_s: float = 25.0
    max_retries: int = 1


def _compact_user_profile(user) -> dict[str, Any] | None:
    if user is None:
        return None
    return {
        "name": f"{user.first_name} {user.last_name}".strip(),
        "city": user.city,
        "job": user.job,
        "birth_year": user.birth_year,
        "salary": user.salary,
        "iban": user.iban,
        "biotag": user.biotag,
        "profile_excerpt": (user.description or "")[:400],
    }


def _compact_messages(messages_df: pd.DataFrame, when: pd.Timestamp, lookback_days: int = 60) -> list[dict[str, Any]]:
    if messages_df is None or messages_df.empty:
        return []
    frame = messages_df.dropna(subset=["timestamp"]).copy()
    if frame.empty:
        return []
    window = frame[
        (frame["timestamp"] >= when - pd.Timedelta(days=lookback_days))
        & (frame["timestamp"] <= when)
    ].sort_values("timestamp")
    snippets: list[dict[str, Any]] = []
    for _, row in window.tail(6).iterrows():
        snippets.append(
            {
                "channel": row.get("channel", ""),
                "ts": str(row.get("timestamp", "")),
                "subject": row.get("subject", "")[:120],
                "sender_header": row.get("sender_header", "")[:120],
                "body": str(row.get("text", ""))[:500],
            }
        )
    return snippets


def _build_candidate(
    tx_row: pd.Series,
    score_row: pd.Series,
    data: ScenarioData,
) -> dict[str, Any]:
    user = data.user_by_biotag.get(tx_row["sender_id"] or "") or data.user_by_iban.get(tx_row["sender_iban"] or "")
    messages = data.messages_by_user.get(user.user_id, pd.DataFrame()) if user else pd.DataFrame()
    return {
        "transaction_id": tx_row["transaction_id"],
        "timestamp": str(tx_row["timestamp"]),
        "sender_id": tx_row["sender_id"],
        "recipient_id": tx_row["recipient_id"],
        "transaction_type": tx_row["transaction_type"],
        "amount": float(tx_row["amount"] or 0.0),
        "balance_after": float(tx_row.get("balance_after", 0) or 0.0),
        "location": tx_row.get("location", ""),
        "payment_method": tx_row.get("payment_method", ""),
        "sender_iban": tx_row.get("sender_iban", ""),
        "recipient_iban": tx_row.get("recipient_iban", ""),
        "description": tx_row.get("description", ""),
        "agent_signals": {
            "behavior": float(score_row.get("behavior_score", 0.0) or 0.0),
            "geo": float(score_row.get("geo_score", 0.0) or 0.0),
            "temporal": float(score_row.get("temporal_score", 0.0) or 0.0),
            "communication": float(score_row.get("communication_score", 0.0) or 0.0),
            "base_risk": float(score_row.get("base_risk", 0.0) or 0.0),
            "behavior_reasons": score_row.get("behavior_reasons", "") or "",
            "geo_reasons": score_row.get("geo_reasons", "") or "",
            "temporal_reasons": score_row.get("temporal_reasons", "") or "",
            "communication_reasons": score_row.get("communication_reasons", "") or "",
        },
        "user_profile": _compact_user_profile(user),
        "recent_messages": _compact_messages(messages, tx_row["timestamp"]),
    }


SYSTEM_PROMPT = (
    "You are 'The Eye' - a senior fraud investigator for MirrorPay in 2087.\n"
    "You adjudicate transactions flagged by upstream heuristic agents.\n"
    "Use an asymmetric cost model: blocking legitimate activity is costly, "
    "but missing fraud is much worse. Be confident: calibrate in [0,1] and do\n"
    "NOT cluster around 0.5. Legit recurring bills (salary, rent, utility, "
    "subscription, tax) should usually be <= 0.15. Probable fraud (multiple "
    "corroborating signals: first-seen risky recipient, extreme amount, "
    "off-hours, phishing context, geo mismatch, empty description) should be "
    ">= 0.75. Return STRICT JSON only."
)

USER_INSTRUCTIONS = (
    "For each candidate emit one object with: transaction_id, llm_fraud_score "
    "(float in 0..1), short_reason (<=200 chars citing the strongest evidence).\n"
    "Scoring rubric:\n"
    "- >= 0.80 : strong fraud. Triggered when >=3 independent agent signals\n"
    "  fire (e.g. extreme_amount + new_transaction_type + phishing context, or\n"
    "  geo mismatch + extreme amount + new recipient).\n"
    "- 0.55..0.79 : likely fraud. Multiple signals but not fully corroborated.\n"
    "- 0.25..0.54 : suspicious but could be legitimate; needs monitoring.\n"
    "- <= 0.15 : clearly legitimate (recurring salary/rent/utility/subscription\n"
    "  to a known entity recipient like EMP*, ABIT*, ACCRN*, ACCST*, RES*,\n"
    "  UTL*, INS* with a benign description).\n"
    "Hard rules:\n"
    "- Do NOT rationalise away red flags with speculative benign explanations\n"
    "  (e.g. 'probably a phone plan'). Rely on the evidence in the payload.\n"
    "- If agent_signals.base_risk >= 0.5, score >= 0.55 unless the recipient\n"
    "  code matches an entity pattern AND description is clearly benign.\n"
    "- Recent phishing messages (within 7 days of the tx) received by the\n"
    "  sender materially raise fraud risk for any outbound transfer to a\n"
    "  first-seen recipient.\n"
    "- In-person payment far from residence is strong fraud even for small\n"
    "  amounts; GPS >500km from home is near-certain fraud.\n"
    "Return exactly: {\"results\":[{\"transaction_id\":\"<id>\","
    "\"llm_fraud_score\":0.0,\"short_reason\":\"<text>\"}]}"
)


class LLMJudge:
    name = "llm_judge"

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.api_key = os.getenv("OPENROUTER_API_KEY", "")
        self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.site_url = os.getenv("OPENROUTER_SITE_URL", "http://localhost")
        self.app_name = os.getenv("OPENROUTER_APP_NAME", "fraud-detect")
        self._client = None
        if self.api_key and OpenAI is not None:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.cfg.request_timeout_s,
                max_retries=self.cfg.max_retries,
                default_headers={
                    "HTTP-Referer": self.site_url,
                    "X-Title": self.app_name,
                },
            )

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @observe(as_type="generation", name="fraud_judge_llm_call")
    def _call(self, payload: list[dict[str, Any]]) -> str:
        assert self._client is not None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_INSTRUCTIONS + "\nCandidates:\n" + json.dumps(payload, ensure_ascii=False)},
        ]
        resp = self._client.chat.completions.create(
            model=self.cfg.model,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
            response_format={"type": "json_object"},
            messages=messages,
            timeout=self.cfg.request_timeout_s,
        )
        return resp.choices[0].message.content or ""

    def _parse(self, raw: str) -> dict[str, dict[str, Any]]:
        if not raw:
            return {}
        text = raw.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        try:
            data = json.loads(text)
        except Exception:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end < 0:
                return {}
            try:
                data = json.loads(text[start : end + 1])
            except Exception:
                return {}
        out: dict[str, dict[str, Any]] = {}
        for item in data.get("results", []) or []:
            tx_id = str(item.get("transaction_id", ""))
            if not tx_id:
                continue
            out[tx_id] = {
                "llm_score": float(item.get("llm_fraud_score", 0.0) or 0.0),
                "llm_reason": str(item.get("short_reason", ""))[:300],
            }
        return out

    def judge(
        self,
        scored: pd.DataFrame,
        routed: pd.DataFrame,
        data: ScenarioData,
    ) -> pd.DataFrame:
        default = scored[["transaction_id"]].copy()
        default["llm_score"] = 0.0
        default["llm_reason"] = ""
        if not self.enabled:
            return default
        review_ids = set(routed[routed["route"] == "llm_review"]["transaction_id"].tolist())
        if not review_ids:
            return default

        merged = scored.merge(data.transactions, on="transaction_id", how="left")
        candidates = merged[merged["transaction_id"].isin(review_ids)].copy()
        if candidates.empty:
            return default
        candidates = candidates.sort_values("base_risk", ascending=False).reset_index(drop=True)

        verdicts: dict[str, dict[str, Any]] = {}
        total_batches = (len(candidates) + self.cfg.batch_size - 1) // self.cfg.batch_size
        for start in range(0, len(candidates), self.cfg.batch_size):
            batch = candidates.iloc[start : start + self.cfg.batch_size]
            payload = [_build_candidate(row, row, data) for _, row in batch.iterrows()]
            batch_idx = (start // self.cfg.batch_size) + 1
            print(
                f"[llm_judge] batch {batch_idx}/{total_batches} "
                f"(size={len(payload)})"
            )
            try:
                raw = self._call(payload)
                verdicts.update(self._parse(raw))
            except Exception as exc:  # pragma: no cover - network/logging path
                print(f"[llm_judge] batch failed: {type(exc).__name__}: {exc}")

        rows = []
        for tx_id in default["transaction_id"].tolist():
            v = verdicts.get(tx_id)
            if v is None:
                rows.append({"transaction_id": tx_id, "llm_score": 0.0, "llm_reason": ""})
            else:
                rows.append({"transaction_id": tx_id, **v})
        return pd.DataFrame(rows)
