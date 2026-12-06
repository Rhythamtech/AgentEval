import sys
from pathlib import Path
from uuid import uuid4

# Allow running this script directly from the project root or eval directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.constant import EVAL_MODEL
from eval.dataset import EVALUATION_DATE, dataset
from agent.agent import agent
from deepeval import evaluate
from deepeval.evaluate import CacheConfig, DisplayConfig
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams
from deepeval.evaluate.configs import AsyncConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
        ArgumentCorrectnessMetric,
        GEval,
        ToolCorrectnessMetric,
)

import agent.tools as tools_module

# Freeze the agent's notion of "today" so the 30-day refund window is stable.
tools_module.get_current_date = lambda: EVALUATION_DATE


metrics =  [
    ArgumentCorrectnessMetric(
        threshold=None,
        model =  EVAL_MODEL,
        include_reason=True
    ),
    ToolCorrectnessMetric(
        threshold=0.9,
        model = EVAL_MODEL,
        include_reason=True,
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
    ),
    GEval(
        name = "Answer Correctness",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT
        ],
        evaluation_steps=[
            "Check that the actual output and expected output have the same "
            "logical conclusion about the user's request.",
        ],
        threshold=0.8,
        model=EVAL_MODEL,
        verbose_mode=True
    )
]


for golden in dataset.goldens:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config={
            "configurable": {"thread_id": str(uuid4())},
            "callbacks": [CallbackHandler()],
        },
    )

    actual_output = getattr(response.get("structured_response"), "answer", None) or str(response["messages"][-1].content)

    tool_called = []

    for message in response["messages"]:
        for tool_call in getattr(message, "tool_calls", []) or []:
            tool_called.append(
                ToolCall(name=tool_call["name"], input_parameters=tool_call["args"])
            )

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        expected_output=golden.expected_output,
        tools_called=tool_called,
        expected_tools=golden.expected_tools,
    )

    dataset.add_test_case(test_case)

# cache_config = CacheConfig(use_cache=False, write_cache=False)
# display_config = DisplayConfig(inspect_after_run=False)

evaluate(
    test_cases=dataset.test_cases,
    metrics=metrics,
    async_config=AsyncConfig(run_async=True),
    # cache_config=cache_config,
    # display_config=display_config,
)
