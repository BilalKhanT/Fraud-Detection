# Reply Mirror - Agentic Fraud Detection (The Eye)

Agent-based fraud detection for the Reply Mirror challenge. The system is a
cooperative pipeline of specialised agents that reason over transactions, user
profiles, GPS traces, and communication threads, with an LLM judge arbitrating
borderline cases. Every run is fully traced in Langfuse with a stable session ID.

## 1. Architecture

```
                 +------------------+
 transactions -->|  Data + Identity |
 users.json  --->|      Loader      |----+
 locations   --->|                  |    |
 sms/mails   --->+------------------+    |
                                         v
                +-----------------------------------+
                |           Agent Suite             |
                |   Behavior - Geo - Temporal -     |
                |   Communications (heuristic)      |
                +-----------------------------------+
                                 |
                                 v
                     +------------------------+
                     |   Fusion (weighted)    |  -- base_risk
                     +------------------------+
                                 |
                                 v
                     +------------------------+
                     |   Orchestrator         |  routes transactions
                     | auto_clear / monitor / |  to the LLM only when
                     |      llm_review        |  necessary (cost aware)
                     +------------------------+
                                 |
                                 v
                     +------------------------+
                     |   LLM Judge (Langfuse  |  generation span per batch
                     |   `@observe` gen)      |
                     +------------------------+
                                 |
                                 v
                     +------------------------+
                     |   Fusion + Adaptive    |  final risk_score
                     |   Threshold Agent      |
                     +------------------------+
                                 |
                                 v
                   submission .txt + decision trace .csv
```

The pipeline entrypoint is wrapped by `@observe()` and everything inside runs
within `propagate_attributes(session_id=..., user_id=TEAM_NAME)` so every span
(agents, LLM generations) is attached to the same Langfuse session.

## 2. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`.env` must contain:

```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://challenges.reply.com/langfuse
TEAM_NAME=Bilal Khan a7ed Team
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

## 3. Run a level

```bash
source .venv/bin/activate
PYTHONPATH=. python -m src.pipeline.run \
  --scenario-dir "data/The Truman Show - train" \
  --config configs/default.yaml
```

Output:
- `outputs/<scenario>_suspected_fraud.txt` — submission file (one tx id per line)
- `outputs/<scenario>_suspected_fraud_decision_trace.csv` — full per-transaction
  rationale, agent scores, final risk, and routing decision.
- Console prints `Langfuse session_id (use for submission upload): <id>`. Use
  that exact id when uploading on the challenge portal.

Repeat for every scenario under `data/`:

```
data/The Truman Show - train
data/The Truman Show - validation
data/Deus Ex - train
data/Deus Ex - validation
data/Brave New World - train
data/Brave New World - validation
```

## 4. Agents

| Agent          | Signal                                                                  |
| -------------- | ----------------------------------------------------------------------- |
| Behavior       | first-seen recipients, amount outliers (robust z), new tx type, desc    |
| Geo            | GPS ping vs residence, in-person off home city, missing location        |
| Temporal       | hour-of-day shift, rapid succession, 24h burst, late-night activity     |
| Communications | phishing cues in SMS/email within window, user susceptibility           |
| LLM Judge      | OpenRouter `openai/gpt-4o-mini`, Langfuse-traced generation             |

Weights and thresholds live in `configs/default.yaml` and can be tuned per
level. The threshold agent is adaptive: it widens/narrows the quantile based on
the spread between p70 and p95 risk and enforces min/max flag rates to avoid
invalid submissions.

## 5. Reproducibility

- Deterministic agents seeded via `seed` in config.
- Pipeline deterministic given fixed LLM temperature (default `0.0`).
- Every run writes a complete decision trace CSV for audit.
- Requirements pinned to minimum versions; see `requirements.txt`.

## 6. Langfuse verification

After a successful run:

1. Copy the `session_id` printed at the end.
2. Open the Langfuse dashboard (challenges host) and search that id.
3. You should see one `run_pipeline` trace with child spans
   `score_agents`, `llm_adjudicate` and one or more `fraud_judge_llm_call`
   generations with full input/output and token usage.

If the dashboard shows no traces, double-check `.env` keys and that
`LANGFUSE_HOST` has no trailing slash (see `LANGFUSE_BLUEPRINT.md`).
