import asyncio
import sys
from pathlib import Path
from uuid import uuid4

# Allow running this script directly from the project root or eval directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import agent
from deepeval.evaluate.configs import AsyncConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
)

from eval.constant import EVAL_MODEL, TASK_COMPLETION_DESCRIPTION
from eval.dataset import EVALUATION_DATE, dataset

metrics = [
    PlanAdherenceMetric(
        threshold=0.9,
        model=EVAL_MODEL,
        include_reason=True,
    ),
    PlanQualityMetric(
        threshold=0.9,
        model=EVAL_MODEL,
        include_reason=True,
    ),
    StepEfficiencyMetric(
        threshold=0.9,
        model=EVAL_MODEL,
        include_reason=True,
    ),
    TaskCompletionMetric(
        threshold=0.9,
        task=TASK_COMPLETION_DESCRIPTION,
        model=EVAL_MODEL,
        include_reason=True,
    ),
]


async def main() -> None:
    # Freeze the agent's notion of "today" so the 30-day window is stable.
    import agent.tools as tools_module

    tools_module.get_current_date = lambda: EVALUATION_DATE

    for golden in dataset.evals_iterator(
        metrics=metrics,
        async_config=AsyncConfig(run_async=True),
    ):
        await agent.ainvoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={
                "configurable": {"thread_id": str(uuid4())},
                "callbacks": [CallbackHandler()],
            },
        )


if __name__ == "__main__":
    asyncio.run(main())
