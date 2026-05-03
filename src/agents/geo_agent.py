"""Geo agent - scores location inconsistency using GPS pings and residence."""

from __future__ import annotations

from math import asin, cos, radians, sin, sqrt

import numpy as np
import pandas as pd

from src.io.loaders import ScenarioData


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    phi1, phi2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlam = radians(lng2 - lng1)
    a = sin(dphi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(dlam / 2) ** 2
    return 2 * r * asin(sqrt(a))


class GeoAgent:
    name = "geo"

    def __init__(self, nearby_km: float = 50.0, far_km: float = 500.0):
        self._nearby_km = nearby_km
        self._far_km = far_km

    def _nearest_ping(
        self, locations: pd.DataFrame, biotag: str, when: pd.Timestamp, max_hours: float
    ) -> tuple[float | None, float | None, float | None]:
        if locations.empty or not biotag:
            return None, None, None
        sub = locations[locations["biotag"] == biotag]
        if sub.empty:
            return None, None, None
        deltas = (sub["timestamp"] - when).abs()
        window = sub[deltas <= pd.Timedelta(hours=max_hours)]
        if window.empty:
            return None, None, None
        nearest_idx = (window["timestamp"] - when).abs().idxmin()
        nearest = window.loc[nearest_idx]
        return float(nearest["lat"]), float(nearest["lng"]), float(
            abs((nearest["timestamp"] - when).total_seconds()) / 3600.0
        )

    def score(self, data: ScenarioData, geo_max_hours_delta: float = 72.0) -> pd.DataFrame:
        tx = data.transactions
        if tx.empty:
            return pd.DataFrame(columns=["transaction_id", "geo_score", "geo_reasons"])

        rows = []
        for _, row in tx.iterrows():
            score = 0.0
            reasons: list[str] = []
            sender_id = row["sender_id"] or ""
            sender_iban = row["sender_iban"] or ""
            user = data.user_by_biotag.get(sender_id) or data.user_by_iban.get(sender_iban)

            if user is not None and user.residence_lat is not None and user.residence_lng is not None:
                ping_lat, ping_lng, hours_away = self._nearest_ping(
                    data.locations, user.biotag or "", row["timestamp"], geo_max_hours_delta
                )
                if ping_lat is not None:
                    dist = haversine_km(
                        ping_lat, ping_lng, user.residence_lat, user.residence_lng
                    )
                    # Distance-from-home should only strongly affect
                    # transactions that imply physical presence.
                    tx_type = (row["transaction_type"] or "").strip().lower()
                    if tx_type in {"in-person payment", "withdrawal"}:
                        if dist >= self._far_km:
                            score += 0.50
                            reasons.append(f"gps_far_from_home_{int(dist)}km")
                        elif dist >= self._nearby_km:
                            score += 0.20
                            reasons.append(f"gps_away_from_home_{int(dist)}km")
                    elif dist >= 8000:
                        # Very weak anomaly for fully remote channels.
                        score += 0.05
                        reasons.append(f"gps_extremely_far_remote_{int(dist)}km")

                location = (row["location"] or "").strip()
                if location and row["transaction_type"] == "in-person payment":
                    if user.city and location.lower() != user.city.lower():
                        score += 0.35
                        reasons.append("inperson_off_home_city")

            if (
                row["transaction_type"] == "in-person payment"
                and not (row["location"] or "").strip()
            ):
                score += 0.15
                reasons.append("inperson_missing_location")

            rows.append(
                {
                    "transaction_id": row["transaction_id"],
                    "geo_score": float(min(score, 1.0)),
                    "geo_reasons": ";".join(reasons),
                }
            )
        return pd.DataFrame(rows)
