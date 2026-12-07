# AgentEval

AgentEval is a small research project that focuses on **evaluating an AI agent with [DeepEval](https://github.com/confident-ai/deepeval)**.

The repo contains a working customer-support agent for product refunds and a set of DeepEval-based checks that measure how well that agent behaves. The goal is to treat agent quality as something measurable: not just "did the answer look right?", but *did the agent pick the right tools, pass the right arguments, follow the refund policy, plan efficiently, and actually complete the task?*

---

## What gets evaluated

The agent under test lives in `agent/` and handles refund requests. It can look up a user's purchase history, check today's date, calculate refund eligibility (with a 0–30 day window), and issue a refund ticket. A policy middleware blocks refunds for ineligible items.

The evaluation suite in `eval/` checks the agent in two complementary ways:

| Evaluation | File | Metrics |
| --- | --- | --- |
| **Single-turn correctness** | `eval/single_turn_evals.py` | `ArgumentCorrectnessMetric`, `ToolCorrectnessMetric`, `GEval` (custom "Answer Correctness") |
| **Trace / agentic behavior** | `eval/trace_eval.py` | `PlanAdherenceMetric`, `PlanQualityMetric`, `StepEfficiencyMetric`, `TaskCompletionMetric` |

- **Argument correctness** verifies the agent passed the right inputs to its tools.
- **Tool correctness** verifies the right tools were called, with the right parameters and outputs.
- **Answer correctness** is a custom `GEval` that compares the response against the expected output and checks policy rules (e.g. no ticket issued for out-of-window items, no refund calculated before resolving an ambiguous purchase date).
- **Trace metrics** use DeepEval's LangChain `CallbackHandler` to score the agent's plan, plan quality, step efficiency, and overall task completion from the actual execution trace.

## The dataset

`eval/dataset.py` defines an `EvaluationDataset` of `Golden` cases covering:

- Refunding one or more items for a valid user
- Listing purchases without triggering a refund
- Unknown users
- Items outside the 30-day refund window
- Mixed eligible/ineligible items where confirmation must be requested
- Products that were never purchased

Each golden includes the user input, the expected output, and the expected tool calls. The evaluation date is frozen (`EVALUATION_DATE`) so results stay deterministic.

---

## Project structure

```
.
├── agent/
│   ├── agent.py           # LangChain/LangGraph agent + interactive CLI
│   ├── models.py          # Chat model configuration
│   ├── objects.py         # Pydantic response and tool schemas
│   ├── prompts.py         # System prompt
│   ├── refund_policy.py   # Middleware enforcing refund policy
│   └── tools.py           # Purchase history, date, refund calculation, ticket tools
├── eval/
│   ├── constant.py        # Eval model + task completion description
│   ├── dataset.py         # DeepEval goldens
│   ├── single_turn_evals.py
│   └── trace_eval.py
├── main.py                # Run the interactive refund agent
├── refund_agent.db        # SQLite purchase data
└── pyproject.toml
```

---

## Setup

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file (see `.env.example`) with the model endpoint and credentials:

```env
OPENAI_BASE_URL="<your-openai-compatible-endpoint>"
OPENAI_API_KEY="<your-api-key>"
OPENAI_MODEL="<your-model-name>"
```

The same variables configure both the agent and the judge model used by DeepEval.

## Usage

Run the refund agent interactively:

```bash
uv run main.py
```

Run the single-turn evaluation suite:

```bash
uv run python eval/single_turn_evals.py
```

Run the trace-based evaluation suite:

```bash
uv run python eval/trace_eval.py
```

DeepEval writes results to the local `.deepeval/` directory (ignored by git). You can also inspect results in the DeepEval dashboard if your account is configured.

---

## Adding your own cases

1. Add a `Golden(...)` entry to `dataset = EvaluationDataset(...)` in `eval/dataset.py`, including the input, expected output, and expected tool calls.
2. If the case needs new behavior, extend the metrics or evaluation steps in `eval/single_turn_evals.py` or `eval/trace_eval.py`.
3. Re-run the relevant suite.

## Notes

- The refund database is SQLite (`refund_agent.db`) with a `purchases` table.
- "Today" is resolved through `agent.tools.get_current_date`, which the single-turn eval patches to `EVALUATION_DATE` for reproducible results.
- Refund issuance is guarded by a short-lived in-memory token so the same refund cannot be issued twice in one process.

## Why DeepEval?

DeepEval provides LLM-as-a-judge metrics, tool-call and argument checks, dataset management, and trace-level agent metrics in a single framework. That makes it a good fit for evaluating an agent end to end — from the final answer down to the individual tool calls and planning steps.
