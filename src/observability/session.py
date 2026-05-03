"""Session ID helpers for Langfuse tracing."""

from __future__ import annotations

import os

import ulid


def generate_session_id() -> str:
    team = os.getenv("TEAM_NAME", "Team").replace(" ", "-")
    return f"{team}-{ulid.new().str}"
