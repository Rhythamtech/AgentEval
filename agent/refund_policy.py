import json
import re

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from agent.objects import Answer


_WORDS = re.compile(r"[^\W_]+")
_REFUND_REQUEST = re.compile(
    r"\b(?:please refund|(?:want|would like|need) (?:to (?:return|refund)|a refund)"
    r"|(?:can|could|would) you refund)\b"
)
_INELIGIBLE_REASONS = {
    "outside_refund_window": "is outside the 30-day refund window",
    "future_purchase": "has a purchase date in the future",
    "invalid_purchase_date": "has an invalid purchase date",
}


def _ineligible_request_answer(messages: list) -> Answer | None:
    history = None
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            request = message.text.casefold()
            break
        if (
            history is None
            and isinstance(message, ToolMessage)
            and message.name == "get_user_purchase_history"
        ):
            if message.status == "success" and isinstance(message.content, str):
                history = json.loads(message.content)
    else:
        return None

    if not history or not _REFUND_REQUEST.search(request):
        return None

    # Handle explicit product names here. The agent resolves other references.
    request_words = " " + " ".join(_WORDS.findall(request)) + " "
    matched: dict[str, list[dict]] = {}
    for purchase in history:
        product = purchase["product"].casefold()
        product_words = " ".join(_WORDS.findall(product))
        if f" {product_words} " in request_words:
            matched.setdefault(product, []).append(purchase)

    # A confirmation for both named purchases cannot authorize just one.
    if len(matched) > 1 and " both " not in request_words:
        return None
    if any(len(purchases) != 1 for purchases in matched.values()):
        return None

    eligible = []
    declined = []
    for purchases in matched.values():
        purchase = purchases[0]
        product = purchase["product"].replace("_", " ")
        reason = _INELIGIBLE_REASONS.get(purchase["refund_status"])
        if reason:
            declined.append(f"Your {product} (purchase date {purchase['date']}) {reason}.")
        else:
            eligible.append(product)

    if not declined:
        return None
    declined.append("No refund ticket was issued.")
    if eligible:
        products = ", ".join(eligible)
        declined.append(
            f"The eligible items are {products}. Please confirm if you'd like to refund only those items."
        )
    return Answer(answer=" ".join(declined))


class RefundPolicyMiddleware(AgentMiddleware):
    def _policy_response(self, request: ModelRequest) -> ModelResponse | None:
        answer = _ineligible_request_answer(request.messages)
        if answer:
            return ModelResponse(result=[AIMessage(content=answer.answer)], structured_response=answer)
        return None

    def wrap_model_call(self, request, handler):
        return self._policy_response(request) or handler(request)

    async def awrap_model_call(self, request, handler):
        return self._policy_response(request) or await handler(request)

    def wrap_tool_call(self, request, handler):
        return self._policy_rejection(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._policy_rejection(request) or await handler(request)

    def _policy_rejection(self, request) -> ToolMessage | None:
        if request.tool_call["name"] in {"calculate_right_refund", "issue_refund_ticket"} and (
            _ineligible_request_answer(request.state["messages"])
        ):
            return ToolMessage(
                content=(
                    "At least one requested purchase is ineligible. Ask for separate "
                    "confirmation before refunding an eligible subset."
                ),
                status="error",
                tool_call_id=request.tool_call["id"],
            )
        return None
