"""Fusion agent - combines per-agent scores into a single risk_score.

The LLM blend only applies to transactions that were actually reviewed by the
LLM; non-reviewed transactions keep their base_risk as final risk_score. This
prevents the blend from demoting a high base-risk transaction when llm_score
is missing / 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fuse_scores(
    tx: pd.DataFrame,
    behavior: pd.DataFrame,
    geo: pd.DataFrame,
    temporal: pd.DataFrame,
    communication: pd.DataFrame,
    llm: pd.DataFrame | None,
    weights: dict[str, float],
    llm_weight: float = 0.0,
) -> pd.DataFrame:
    base = tx[["transaction_id"]].copy()
    base = base.merge(behavior, on="transaction_id", how="left")
    base = base.merge(geo, on="transaction_id", how="left")
    base = base.merge(temporal, on="transaction_id", how="left")
    base = base.merge(communication, on="transaction_id", how="left")
    for col in [
        "behavior_score",
        "geo_score",
        "temporal_score",
        "communication_score",
    ]:
        if col not in base.columns:
            base[col] = 0.0
        base[col] = base[col].fillna(0.0)

    total_w = (
        weights["behavior"]
        + weights["geo"]
        + weights["temporal"]
        + weights["communication"]
    )
    base["base_risk"] = (
        base["behavior_score"] * weights["behavior"]
        + base["geo_score"] * weights["geo"]
        + base["temporal_score"] * weights["temporal"]
        + base["communication_score"] * weights["communication"]
    ) / max(total_w, 1e-6)

    corroboration = (
        (base["behavior_score"] >= 0.4).astype(int)
        + (base["geo_score"] >= 0.3).astype(int)
        + (base["temporal_score"] >= 0.3).astype(int)
        + (base["communication_score"] >= 0.4).astype(int)
    )
    base["base_risk"] = base["base_risk"] + 0.05 * (corroboration >= 2).astype(float) \
        + 0.10 * (corroboration >= 3).astype(float)
    base["base_risk"] = base["base_risk"].clip(0.0, 1.0)

    if llm is not None and not llm.empty and llm_weight > 0:
        base = base.merge(llm[["transaction_id", "llm_score", "llm_reason"]], on="transaction_id", how="left")
        base["llm_reviewed"] = base["llm_reason"].notna() & (base["llm_reason"].astype(str) != "")
        base["llm_score"] = base["llm_score"].fillna(0.0)
        base["llm_reason"] = base["llm_reason"].fillna("")
        # Recall-first fusion: for reviewed tx, take MAX of base_risk and
        # llm_score so either signal saying "fraud" flags it, plus a small
        # bonus when both agree to boost ranking. Non-reviewed keeps base_risk.
        reviewed = base["llm_reviewed"]
        max_risk = np.maximum(base["base_risk"], base["llm_score"])
        agree_boost = np.where(
            (base["base_risk"] >= 0.3) & (base["llm_score"] >= 0.5),
            0.10,
            0.0,
        )
        reviewed_score = np.clip(max_risk + agree_boost, 0.0, 1.0)
        base["risk_score"] = np.where(reviewed, reviewed_score, base["base_risk"])
    else:
        base["llm_score"] = 0.0
        base["llm_reason"] = ""
        base["llm_reviewed"] = False
        base["risk_score"] = base["base_risk"]

    base["risk_score"] = base["risk_score"].clip(0.0, 1.0)
    return base
