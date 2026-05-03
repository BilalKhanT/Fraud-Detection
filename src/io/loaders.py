"""Load scenario data and build an identity mapping layer.

Every scenario folder contains:
- transactions.csv  (sender_id / recipient_id / ibans / etc.)
- users.json        (first_name, last_name, iban, residence, description)
- locations.json    (biotag, timestamp, lat, lng, city)
- sms.json          (list of {"sms": "...text..."})
- mails.json        (list of {"mail": "...text..."})

SMS/mail entries have no explicit user_id; we link them by first-name
mention inside the message text. biotag <-> user is resolved via
residence city (unique per user in these datasets) and reinforced by
name-consonant prefix matching when possible.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _strip_accents(text: str) -> str:
    if not text:
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def _canon(text: str) -> str:
    return "".join(ch for ch in _strip_accents(str(text)).upper() if ch.isalnum())


def _consonant_prefix(name: str, n: int = 4) -> str:
    base = _canon(name)
    cons = "".join(ch for ch in base if ch not in "AEIOU")
    return (cons or base)[:n]


@dataclass
class UserRecord:
    user_id: str
    first_name: str
    last_name: str
    iban: str
    city: str
    residence_lat: float | None
    residence_lng: float | None
    birth_year: int | None
    salary: float | None
    job: str
    description: str
    biotag: str | None = None


@dataclass
class ScenarioData:
    scenario_dir: Path
    transactions: pd.DataFrame
    users: list[UserRecord]
    locations: pd.DataFrame
    sms: pd.DataFrame
    mails: pd.DataFrame
    user_by_id: dict[str, UserRecord] = field(default_factory=dict)
    user_by_biotag: dict[str, UserRecord] = field(default_factory=dict)
    user_by_iban: dict[str, UserRecord] = field(default_factory=dict)
    messages_by_user: dict[str, pd.DataFrame] = field(default_factory=dict)


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _to_float(value: Any) -> float | None:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return float(value)
    except Exception:
        return None


def _parse_users(raw: list[dict[str, Any]]) -> list[UserRecord]:
    users: list[UserRecord] = []
    for idx, u in enumerate(raw):
        res = u.get("residence", {}) or {}
        users.append(
            UserRecord(
                user_id=f"USR{idx:03d}",
                first_name=str(u.get("first_name", "")).strip(),
                last_name=str(u.get("last_name", "")).strip(),
                iban=str(u.get("iban", "")).strip(),
                city=str(res.get("city", "")).strip(),
                residence_lat=_to_float(res.get("lat")),
                residence_lng=_to_float(res.get("lng")),
                birth_year=int(u["birth_year"]) if u.get("birth_year") else None,
                salary=_to_float(u.get("salary")),
                job=str(u.get("job", "")).strip(),
                description=str(u.get("description", "")).strip(),
            )
        )
    return users


def _parse_locations(raw: list[dict[str, Any]]) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(
            columns=["biotag", "timestamp", "lat", "lng", "city"]
        )
    df = pd.DataFrame(raw)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["lat"] = pd.to_numeric(df.get("lat"), errors="coerce")
    df["lng"] = pd.to_numeric(df.get("lng"), errors="coerce")
    df["city"] = df.get("city", pd.Series([""] * len(df))).astype(str)
    df["biotag"] = df["biotag"].astype(str)
    return df.dropna(subset=["timestamp", "lat", "lng"]).reset_index(drop=True)


_MSG_DATE_RE = re.compile(
    r"Date:\s*(?P<date>[^\r\n]+)",
    re.IGNORECASE,
)
_SUBJECT_RE = re.compile(r"Subject:\s*(?P<s>[^\r\n]+)", re.IGNORECASE)
_FROM_RE = re.compile(r"From:\s*(?P<s>[^\r\n]+)", re.IGNORECASE)


def _extract_header(text: str, pattern: re.Pattern[str]) -> str:
    m = pattern.search(text or "")
    return m.group(1).strip() if m else ""


def _parse_msg_timestamp(text: str) -> pd.Timestamp | None:
    raw = _extract_header(text, _MSG_DATE_RE)
    if not raw:
        return None
    try:
        return pd.to_datetime(raw, errors="coerce", utc=False).tz_localize(None)
    except Exception:
        try:
            return pd.to_datetime(raw, errors="coerce", utc=True).tz_convert(None)
        except Exception:
            return None


def _parse_messages(raw: list[dict[str, Any]], key: str) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(columns=["text", "timestamp", "subject", "sender_header"])
    records: list[dict[str, Any]] = []
    for item in raw:
        text = str(item.get(key, "") or "")
        ts = _parse_msg_timestamp(text)
        records.append(
            {
                "text": text,
                "timestamp": ts,
                "subject": _extract_header(text, _SUBJECT_RE),
                "sender_header": _extract_header(text, _FROM_RE),
            }
        )
    return pd.DataFrame(records)


def _normalise_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    expected = [
        "transaction_id",
        "sender_id",
        "recipient_id",
        "transaction_type",
        "amount",
        "location",
        "payment_method",
        "sender_iban",
        "recipient_iban",
        "balance_after",
        "description",
        "timestamp",
    ]
    for col in expected:
        if col not in df.columns:
            df[col] = np.nan
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["balance_after"] = pd.to_numeric(df["balance_after"], errors="coerce")
    for col in [
        "transaction_id",
        "sender_id",
        "recipient_id",
        "transaction_type",
        "location",
        "payment_method",
        "sender_iban",
        "recipient_iban",
        "description",
    ]:
        df[col] = df[col].astype(str).replace({"nan": "", "NaN": ""}).fillna("")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df[expected]


def _link_biotags(users: list[UserRecord], locations: pd.DataFrame) -> None:
    """Populate user.biotag using (1) city match and (2) name-consonant prefix."""
    if locations.empty:
        return
    biotag_to_city = (
        locations.groupby("biotag")["city"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
    )
    city_to_biotags: dict[str, list[str]] = {}
    for bt, city in biotag_to_city.items():
        city_to_biotags.setdefault(_canon(city), []).append(bt)

    for user in users:
        candidates = city_to_biotags.get(_canon(user.city), [])
        if not candidates:
            continue
        if len(candidates) == 1:
            user.biotag = candidates[0]
            continue
        last_prefix = _consonant_prefix(user.last_name, 4)
        match = next((bt for bt in candidates if bt.startswith(last_prefix)), None)
        user.biotag = match or candidates[0]


def _assign_messages(
    users: list[UserRecord], sms_df: pd.DataFrame, mails_df: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Assign each SMS/mail to the user whose first name appears in the text."""
    per_user: dict[str, list[pd.Series]] = {u.user_id: [] for u in users}
    if sms_df.empty and mails_df.empty:
        return {uid: pd.DataFrame(columns=["text", "timestamp", "subject", "sender_header", "channel"]) for uid in per_user}

    name_to_user: list[tuple[str, UserRecord]] = [
        (_canon(u.first_name), u) for u in users if u.first_name
    ]

    def _assign(frame: pd.DataFrame, channel: str) -> None:
        if frame.empty:
            return
        for _, row in frame.iterrows():
            text = _canon(str(row.get("text", "")))
            hits = [u for name, u in name_to_user if name and name in text]
            target = hits[0] if hits else (users[0] if len(users) == 1 else None)
            if target is None:
                continue
            entry = row.to_dict()
            entry["channel"] = channel
            per_user.setdefault(target.user_id, []).append(pd.Series(entry))

    _assign(sms_df, "sms")
    _assign(mails_df, "mail")

    out: dict[str, pd.DataFrame] = {}
    for uid, items in per_user.items():
        if not items:
            out[uid] = pd.DataFrame(columns=["text", "timestamp", "subject", "sender_header", "channel"])
        else:
            out[uid] = pd.DataFrame(items).reset_index(drop=True)
    return out


def load_scenario(scenario_dir: str | Path) -> ScenarioData:
    base = Path(scenario_dir)
    transactions = _normalise_transactions(pd.read_csv(base / "transactions.csv"))
    users = _parse_users(_read_json(base / "users.json"))
    locations = _parse_locations(_read_json(base / "locations.json"))
    sms_df = _parse_messages(_read_json(base / "sms.json"), "sms")
    mails_df = _parse_messages(_read_json(base / "mails.json"), "mail")

    _link_biotags(users, locations)
    user_by_id = {u.user_id: u for u in users}
    user_by_biotag = {u.biotag: u for u in users if u.biotag}
    user_by_iban = {u.iban: u for u in users if u.iban}
    messages_by_user = _assign_messages(users, sms_df, mails_df)

    return ScenarioData(
        scenario_dir=base,
        transactions=transactions,
        users=users,
        locations=locations,
        sms=sms_df,
        mails=mails_df,
        user_by_id=user_by_id,
        user_by_biotag=user_by_biotag,
        user_by_iban=user_by_iban,
        messages_by_user=messages_by_user,
    )


def resolve_user(data: ScenarioData, sender_or_recipient_id: str, iban: str = "") -> UserRecord | None:
    if sender_or_recipient_id and sender_or_recipient_id in data.user_by_biotag:
        return data.user_by_biotag[sender_or_recipient_id]
    if iban and iban in data.user_by_iban:
        return data.user_by_iban[iban]
    return None
