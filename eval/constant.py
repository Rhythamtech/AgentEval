EVAL_MODEL = 'ag/gemini-4-hydrogen-medium'

TASK_COMPLETION_DESCRIPTION = """
- Identify the user's intent: refund or information request.
- Request the username or purchase details if required and missing.
- Validate the customer, requested items, and purchase dates.
- Ask for the purchase date before calculating a refund for a product bought more than once.
- Refund only requested items purchased within 0–30 days, inclusive.
- Issue a refund ticket only when the customer has confirmed, the calculated amount is positive,
  and every requested item qualifies. Pass the refund token from the calculation to ticket issuance.
- Never assume or fabricate customer, purchase, or refund details.
- Confirm the actual ticket status and refund amount, or explain the rejection.
- Answer information-only requests without initiating a refund.
"""
