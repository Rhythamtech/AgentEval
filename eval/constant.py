EVAL_MODEL = 'ag/gemini-4-hydrogen-medium'

TASK_COMPLETION_DESCRIPTION = """
- Identify the user's intent: refund or information request.
- Request the username or purchase details if required and missing.
- Validate the customer, requested items, and purchase dates.
- Refund only requested items purchased within 0–30 days, inclusive.
- Issue a refund ticket only for eligible, verified purchases.
- Never assume or fabricate customer, purchase, or refund details.
- Confirm the actual ticket status and refund amount, or explain the rejection.
- Answer information-only requests without initiating a refund.
"""
