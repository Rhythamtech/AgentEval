import json
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

# Allow running this script directly from the project root or eval directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.constant import EVAL_MODEL
from eval.dataset import EVALUATION_DATE, dataset
from agent.agent import _extract_answer, agent, agent_tools
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    GEval,
    ToolCorrectnessMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams
from langchain.messages import ToolMessage

metrics = [
    ArgumentCorrectnessMetric(
        threshold=None,
        model=EVAL_MODEL,
        include_reason=True,
    ),
    ToolCorrectnessMetric(
        threshold=0.9,
        model=EVAL_MODEL,
        include_reason=True,
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS, ToolCallParams.OUTPUT],
        should_exact_match=True,
    ),
    GEval(
        name="Answer Correctness",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
            SingleTurnParams.TOOLS_CALLED,
            SingleTurnParams.EXPECTED_TOOLS,
        ],
        evaluation_steps=[
            "Check that the actual output and expected output have the same "
            "logical conclusion about the user's request.",
            "Check that the response reports any required refund amount, purchase "
            "date, purchase age, and next step from the expected output.",
            "Fail the response if a refund ticket was attempted when the expected "
            "tools exclude ticket issuance, or if a refund was calculated before "
            "resolving an ambiguous purchase date.",
            "Check that a claim that a ticket was issued is backed by a successful "
            "issue_refund_ticket result.",
        ],
        threshold=0.8,
        model=EVAL_MODEL,
        # verbose_mode=True,
    ),
]


def _collect_tool_calls(messages: list) -> list[ToolCall]:
    registered_tools = {tool.name for tool in agent_tools}
    results = {
        message.tool_call_id: message.content
        for message in messages
        if isinstance(message, ToolMessage)
    }
    calls = []
    for message in messages:
        for call in getattr(message, "tool_calls", []):
            if call["name"] not in registered_tools:
                continue
            args = call["args"].copy()
            if call["name"] == "get_today_date":
                # The optional reason is trace metadata and cannot change the date.
                args.pop("reason", None)
            output = results.get(call["id"])
            if isinstance(output, str):
                try:
                    output = json.loads(output)
                except json.JSONDecodeError:
                    pass
            if call["name"] == "issue_refund_ticket" and isinstance(output, dict):
                # Leave out the generated ticket ID when comparing a successful result.
                if output.get("success") is True:
                    output = {"success": True}
            calls.append(ToolCall(name=call["name"], input_parameters=args, output=output))
    return calls


def _expected_tool_calls(expected: list[ToolCall], actual: list[ToolCall]) -> list[ToolCall]:
    history = next((c.output for c in actual if c.name == "get_user_purchase_history"), None)
    calculation = next((c for c in actual if c.name == "calculate_right_refund"), None)
    result = []
    for call in expected:
        if call.name == "calculate_right_refund" and calculation and isinstance(history, list):
            args = _allow_verified_purchase_dates(call.input_parameters, calculation, history)
            call = call.model_copy(update={"input_parameters": args})
        if call.name == "issue_refund_ticket":
            args = call.input_parameters
            quote = calculation.output if calculation else None
            token = None
            if isinstance(quote, dict) and quote.get("eligible") is True and all(
                quote.get(key) == value for key, value in args.items()
            ):
                token = quote.get("refund_token")
            call = call.model_copy(update={
                "input_parameters": {**args, "refund_token": token},
                "output": {"success": True},
            })
        result.append(call)
    return result


def _allow_verified_purchase_dates(args: dict, call: ToolCall, history: list) -> dict:
    """Accept an optional date if it identifies the same unique purchase."""
    supplied_items = (call.input_parameters or {}).get("requested_items")
    if not isinstance(supplied_items, list):
        return args
    supplied_dates = {
        item.get("name"): item["purchase_date"]
        for item in supplied_items
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and "purchase_date" in item
    }
    expected_items = []
    for item in args["requested_items"]:
        name = item["name"]
        dates = [row["date"] for row in history if row["product"] == name]
        if "purchase_date" not in item and name in supplied_dates and len(dates) == 1:
            supplied = supplied_dates[name]
            if supplied is None or supplied == dates[0]:
                item = {**item, "purchase_date": supplied}
        expected_items.append(item)
    return {**args, "requested_items": expected_items}


def main() -> None:
    test_cases = []
    with patch("agent.tools.get_current_date", return_value=EVALUATION_DATE):
        for golden in dataset.goldens:
            response = agent.invoke(
                {"messages": [{"role": "user", "content": golden.input}]},
                config={
                    "configurable": {"thread_id": str(uuid4())},
                    "callbacks": [CallbackHandler()],
                },
            )
            answer, _ = _extract_answer(response)
            tools_called = _collect_tool_calls(response["messages"])
            test_cases.append(
                LLMTestCase(
                    input=golden.input,
                    actual_output=answer or "",
                    expected_output=golden.expected_output,
                    tools_called=tools_called,
                    expected_tools=_expected_tool_calls(golden.expected_tools, tools_called),
                )
            )

    evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=True),
    )


if __name__ == "__main__":
    main()
