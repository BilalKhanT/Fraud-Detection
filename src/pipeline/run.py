"""End-to-end fraud-detection pipeline with Langfuse v4 tracing.

Follows LANGFUSE_BLUEPRINT.md exactly:
1. `load_dotenv()` before any langfuse import.
2. `@observe()` wraps the pipeline so every child span is captured.
3. `propagate_attributes(session_id=..., user_id=...)` binds all traces to one
   dashboard session.
4. LLM calls are decorated with `@observe(as_type="generation")` in llm_judge.
5. `get_client().flush()` is called at the very end so nothing is dropped.
"""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()  # MUST run before importing langfuse per blueprint

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from langfuse import get_client, observe, propagate_attributes

from src.agents.behavior_agent import BehaviorAgent
from src.agents.comms_agent import CommsAgent
from src.agents.fusion import fuse_scores
from src.agents.geo_agent import GeoAgent
from src.agents.llm_judge import LLMConfig, LLMJudge
from src.agents.orchestrator import OrchestrationPolicy, Orchestrator
from src.agents.temporal_agent import TemporalAgent
from src.agents.threshold import select_fraud_ids
from src.io.loaders import ScenarioData, load_scenario
from src.observability.session import generate_session_id


def _load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *_args):
        return False


@observe(name="score_agents")
def _score_agents(data: ScenarioData, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    return {
        "behavior": BehaviorAgent().score(data.transactions),
        "geo": GeoAgent().score(data, geo_max_hours_delta=config["windows"]["geo_max_hours_delta"]),
        "temporal": TemporalAgent().score(data.transactions),
        "communication": CommsAgent().score(data, lookback_days=config["windows"]["phishing_lookback_days"]),
    }


@observe(name="llm_adjudicate")
def _run_llm(
    data: ScenarioData,
    fused: pd.DataFrame,
    routed: pd.DataFrame,
    llm_cfg: dict[str, Any],
) -> pd.DataFrame | None:
    if not llm_cfg.get("enabled", False):
        return None
    judge = LLMJudge(
        LLMConfig(
            model=llm_cfg.get("model", "openai/gpt-4o-mini"),
            temperature=float(llm_cfg.get("temperature", 0.0)),
            max_tokens=int(llm_cfg.get("max_tokens", 900)),
            batch_size=int(llm_cfg.get("batch_size", 8)),
            request_timeout_s=float(llm_cfg.get("request_timeout_s", 25.0)),
            max_retries=int(llm_cfg.get("max_retries", 1)),
        )
    )
    if not judge.enabled:
        print("[pipeline] LLM judge disabled (no OPENROUTER_API_KEY). Skipping.")
        return None
    return judge.judge(fused, routed, data)


def _preflight(flagged: list[str], tx: pd.DataFrame) -> None:
    if not flagged:
        raise ValueError("Preflight failed: no transactions flagged (invalid submission).")
    if len(flagged) == len(tx):
        raise ValueError("Preflight failed: all transactions flagged (invalid submission).")
    tx_ids = set(tx["transaction_id"].tolist())
    unknown = [t for t in flagged if t not in tx_ids]
    if unknown:
        raise ValueError(f"Preflight failed: unknown transaction ids: {unknown[:5]}...")
    if len(set(flagged)) != len(flagged):
        raise ValueError("Preflight failed: duplicate transaction ids in output.")


@observe(name="run_pipeline")
def run_pipeline(
    scenario_dir: str,
    config_path: str = "configs/default.yaml",
    output_path: str | None = None,
) -> Path:
    config = _load_config(config_path)
    observability_on = bool(config.get("observability", {}).get("enabled", True))

    session_id = generate_session_id() if observability_on else ""
    team_name = os.getenv("TEAM_NAME", "Team")
    ctx = (
        propagate_attributes(session_id=session_id, user_id=team_name)
        if observability_on
        else _NullCtx()
    )

    with ctx:
        print(f"[pipeline] scenario={scenario_dir}")
        if observability_on:
            print(f"[pipeline] Langfuse session_id={session_id}")

        data = load_scenario(scenario_dir)
        print(
            f"[pipeline] transactions={len(data.transactions)} users={len(data.users)} "
            f"locations={len(data.locations)} sms={len(data.sms)} mails={len(data.mails)}"
        )

        agent_scores = _score_agents(data, config)
        fused = fuse_scores(
            data.transactions,
            agent_scores["behavior"],
            agent_scores["geo"],
            agent_scores["temporal"],
            agent_scores["communication"],
            llm=None,
            weights=config["weights"],
            llm_weight=0.0,
        )

        orch = Orchestrator(
            OrchestrationPolicy(
                auto_clear_cutoff=float(config["orchestration"]["auto_clear_cutoff"]),
                llm_review_cutoff=float(config["orchestration"]["llm_review_cutoff"]),
                max_llm_candidates=int(config["orchestration"]["max_llm_candidates"]),
                llm_candidate_frac=float(config["orchestration"].get("llm_candidate_frac", 0.0)),
            )
        )
        routed = orch.route(fused)
        print(
            "[pipeline] routing: "
            + ", ".join(f"{k}={v}" for k, v in routed["route"].value_counts().items())
        )

        llm_scores = _run_llm(data, fused, routed, config.get("llm", {}))
        llm_weight = float(config["weights"].get("llm", 0.0)) if llm_scores is not None else 0.0

        final = fuse_scores(
            data.transactions,
            agent_scores["behavior"],
            agent_scores["geo"],
            agent_scores["temporal"],
            agent_scores["communication"],
            llm=llm_scores,
            weights=config["weights"],
            llm_weight=llm_weight,
        )

        flagged = select_fraud_ids(
            final,
            min_flag_rate=float(config["thresholding"]["min_flag_rate"]),
            max_flag_rate=float(config["thresholding"]["max_flag_rate"]),
            default_quantile=float(config["thresholding"]["default_quantile"]),
            adaptive=bool(config["thresholding"]["adaptive"]),
            hard_floor=float(config["thresholding"].get("hard_floor", 0.25)),
        )
        _preflight(flagged, data.transactions)

        out_dir = Path(config["outputs"]["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        scenario_name = Path(scenario_dir).name.replace(" ", "_")
        submission = Path(output_path) if output_path else out_dir / f"{scenario_name}_suspected_fraud.txt"
        trace_path = submission.with_name(submission.stem + "_decision_trace.csv")

        with submission.open("w", encoding="utf-8", newline="\n") as f:
            for tx_id in flagged:
                f.write(f"{tx_id}\n")

        trace = final.merge(routed[["transaction_id", "route"]], on="transaction_id", how="left")
        trace["is_flagged"] = trace["transaction_id"].isin(set(flagged))
        trace.to_csv(trace_path, index=False)

        print(f"[pipeline] flagged={len(flagged)}/{len(data.transactions)}")
        print(f"[pipeline] wrote submission: {submission}")
        print(f"[pipeline] wrote trace: {trace_path}")
        if observability_on:
            print(f"[pipeline] Langfuse session_id (use for submission upload): {session_id}")
        return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Reply Mirror agentic fraud detection.")
    parser.add_argument("--scenario-dir", required=True, help="Path to a scenario folder with transactions.csv + jsons.")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML path.")
    parser.add_argument("--output", default=None, help="Optional output txt path.")
    args = parser.parse_args()
    try:
        run_pipeline(args.scenario_dir, args.config, args.output)
    finally:
        try:
            get_client().flush()
        except Exception as exc:  # pragma: no cover
            print(f"[pipeline] Langfuse flush failed: {exc}")


if __name__ == "__main__":
    main()
