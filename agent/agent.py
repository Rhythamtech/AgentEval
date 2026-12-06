import asyncio
import logging
from uuid import uuid4

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.models import model
from agent.objects import Answer
from agent.prompts import agent_system_prompt
from agent.refund_policy import RefundPolicyMiddleware
from agent.tools import (
    calculate_right_refund,
    get_today_date,
    get_user_purchase_history,
    issue_refund_ticket,
)

load_dotenv()

logger = logging.getLogger(__name__)

MAX_TURNS = 20

agent_tools = [
    get_user_purchase_history,
    get_today_date,
    calculate_right_refund,
    issue_refund_ticket,
]

agent = create_agent(
    model=model,
    tools=agent_tools,
    system_prompt=agent_system_prompt,
    response_format=Answer,
    checkpointer=InMemorySaver(),
    middleware=[RefundPolicyMiddleware()],
)


def _extract_answer(result: dict) -> tuple[str | None, bool]:
    """Return (answer_text, continue_conversation) from an agent result."""
    answer = result.get("structured_response")

    if isinstance(answer, dict):
        try:
            answer = Answer(**answer)
        except Exception:
            logger.warning("Malformed structured response, falling back", exc_info=True)
            answer = None

    if isinstance(answer, Answer):
        return answer.answer, bool(answer.conversation)

    if isinstance(answer, str):
        return answer, True

    messages = result.get("messages") or []
    if messages:
        content = messages[-1].content
        return (content if isinstance(content, str) else str(content)), True

    return None, True


async def run_conversation_async(thread_id: str | None = None) -> str:
    """Run an interactive refund support conversation for one session (async).

    Uses ``agent.ainvoke`` so LangGraph can execute independent tool calls in
    parallel when the model requests multiple tools in the same step.
    """
    thread_id = thread_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    logger.info("Starting conversation with thread_id %s", thread_id)

    print("Refund Support Agent: Hello! How can I help with your refund?")
    print("Type 'exit' or 'quit' to end the conversation.")

    turns = 0
    while True:
        try:
            user_input = (await asyncio.to_thread(input, "\nYou: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAgent: Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Agent: Goodbye!")
            break

        turns += 1
        if turns > MAX_TURNS:
            print("Agent: This session has reached its turn limit. Goodbye!")
            break

        try:
            result = await agent.ainvoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
            )
        except Exception:
            logger.exception("Agent invocation failed")
            print("Agent: Sorry, I couldn't process that request. Please try again.")
            continue

        try:
            answer_text, should_continue = _extract_answer(result)
        except Exception:
            logger.exception("Failed to interpret agent response")
            print("Agent: Sorry, I couldn't generate a response.")
            continue

        if answer_text is not None:
            print(f"\nAgent: {answer_text}")
            if not should_continue:
                break
        else:
            print("\nAgent: Sorry, I couldn't generate a response.")

    return thread_id


def run_conversation(thread_id: str | None = None) -> str:
    """Run an interactive refund support conversation for one session."""
    return asyncio.run(run_conversation_async(thread_id))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_conversation()
