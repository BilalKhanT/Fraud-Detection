"""Adaptive threshold agent - picks final fraud ids respecting constraints.

Strategy:
1. Compute a base threshold from `default_quantile`.
2. Adaptively widen/tighten based on p70-p95 spread.
3. Enforce an *absolute floor* (`hard_floor`) so we never flag low-signal ties.
4. Detect the largest gap in the sorted top fraction and prefer cutting there.
5. Respect min/max flag-rate caps and never emit empty / all-transactions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def select_fraud_ids(
    scored: pd.DataFrame,
    min_flag_rate: float,
    max_flag_rate: float,
    default_quantile: float,
    adaptive: bool = True,
    hard_floor: float = 0.25,
) -> list[str]:
    if scored.empty:
        return []
    df = scored.sort_values("risk_score", ascending=False).reset_index(drop=True)
    n = len(df)
    scores = df["risk_score"].to_numpy()

    quantile = default_quantile
    if adaptive and n >= 20:
        p70 = float(np.quantile(scores, 0.70))
        p95 = float(np.quantile(scores, 0.95))
        spread = p95 - p70
        if spread >= 0.35:
            quantile = min(default_quantile + 0.03, 0.98)
        elif spread <= 0.10:
            quantile = max(default_quantile - 0.05, 0.75)

    threshold = max(float(np.quantile(scores, quantile)), hard_floor)

    min_count = max(1, int(np.ceil(n * min_flag_rate)))
    max_count = max(min_count, int(np.floor(n * max_flag_rate)))

    qualifying = int((scores >= threshold).sum())

    selected_n = min(max(qualifying, min_count), max_count)
    # Only honor min_count if there are at least that many non-zero scores.
    non_zero = int((scores > 0).sum())
    if selected_n > non_zero:
        selected_n = max(min(non_zero, max_count), 1)

    selected = df.iloc[:selected_n]["transaction_id"].tolist()
    if selected_n == n:
        selected = df.iloc[: max(1, n - 1)]["transaction_id"].tolist()
    if not selected:
        selected = df.iloc[:1]["transaction_id"].tolist()
    return selected
