# Technical Blueprint: Langfuse v4 Tracing & Connection

If you are running the pipeline but seeing **0 traces** in the dashboard, follow this checklist to verify your configuration.

## 1. Environment Verification
Your `.env` file **must** contain these exact keys. Note the specific host URL for the Reply challenge.

```env
# Required for Langfuse Connection
LANGFUSE_PUBLIC_KEY=pk-lf-6bc91977-90d6-4553-af88-d5c6abbc3fa7
LANGFUSE_SECRET_KEY=sk-lf-a1d88c45-e85d-4292-abe0-50f06d8e2f5f
LANGFUSE_HOST=https://challenges.reply.com/langfuse

# Required for ID formatting
TEAM_NAME=Bilal Khan a7ed Team
```

## 2. The Implementation Pattern (v4.x SDK)
In Langfuse v4, the `observe` decorator and `propagate_attributes` are at the top level.

### A. Initialization
Ensure you call `load_dotenv()` **before** any other imports or logic.

```python
import os
from dotenv import load_dotenv
load_dotenv()

from langfuse import observe, propagate_attributes
import ulid
```

### B. Global Session Wrapper
The Session ID must be set in a context manager to ensure all child functions (LLM calls) find it.

```python
@observe()
def run_pipeline():
    # 1. Generate ID
    team_name = os.getenv("TEAM_NAME", "Team").replace(" ", "-")
    session_id = f"{team_name}-{ulid.new().str}"
    
    print(f"Starting pipeline run. Session ID: {session_id}")

    # 2. Open the Context Manager
    with propagate_attributes(session_id=session_id, user_id=os.getenv("TEAM_NAME")):
        # EVERYTHING inside this block will be linked to the session
        process_transactions()
```

### C. Specific LLM Instrumentation
The actual API call must be decorated as a `generation`.

```python
@observe(as_type="generation")
def call_llm(context):
    # Triggers automatic logging of input/output/usage
    # All inputs/outputs will be captured in Langfuse
    ...
    return decision
```

## 3. Top 3 Debugging Tips
1.  **Host URL**: Ensure `LANGFUSE_HOST` does **not** have a trailing slash (e.g., use `.../langfuse`, not `.../langfuse/`).
2.  **SDK Version**: Run `pip install langfuse --upgrade`. This blueprint requires version `4.0.0` or higher.
3.  **Client Flushing**: If the script exits too quickly, Langfuse might not have time to upload. Add this at the very end of your script:
```python
from langfuse import get_client
get_client().flush()
```
