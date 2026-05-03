"""Orchestrator agent - decides which transactions get LLM review (cost control)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class OrchestrationPolicy:
    auto_clear_cutoff: float
    llm_review_cutoff: float
    max_llm_candidates: int
    llm_candidate_frac: float = 0.0


class Orchestrator:
    name = "orchestrator"

    def __init__(self, policy: OrchestrationPolicy):
        self.policy = policy

    def route(self, scored: pd.DataFrame) -> pd.DataFrame:
        df = scored.copy()
        if df.empty:
            df["route"] = []
            return df

        def _label(val: float) -> str:
            if val < self.policy.auto_clear_cutoff:
                return "auto_clear"
            if val < self.policy.llm_review_cutoff:
                return "monitor"
            return "llm_review"

        df["route"] = df["base_risk"].map(_label)

        # Escalate "monitor" transactions that have >=3 independent agent
        # signals firing - those are worth an LLM look even if the weighted
        # base_risk is moderate.
        signal_count = (
            (df.get("behavior_score", 0.0) >= 0.3).astype(int)
            + (df.get("geo_score", 0.0) >= 0.3).astype(int)
            + (df.get("temporal_score", 0.0) >= 0.3).astype(int)
            + (df.get("communication_score", 0.0) >= 0.4).astype(int)
        )
        escalate_mask = (df["route"] == "monitor") & (signal_count >= 3)
        df.loc[escalate_mask, "route"] = "llm_review"

        cap = self.policy.max_llm_candidates
        if self.policy.llm_candidate_frac > 0:
            cap = max(cap, int(len(df) * self.policy.llm_candidate_frac))
        if (df["route"] == "llm_review").sum() > cap:
            top = (
                df[df["route"] == "llm_review"]
                .sort_values("base_risk", ascending=False)
                .head(cap)["transaction_id"]
            )
            df.loc[~df["transaction_id"].isin(set(top)) & (df["route"] == "llm_review"), "route"] = "monitor"
        return df
