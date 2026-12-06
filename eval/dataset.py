from datetime import date

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import ToolCall


EVALUATION_DATE = date(2026, 12, 6)

dataset = EvaluationDataset(
    goldens=[
        Golden(
            input=(
                "I'm user123. Please refund my apple_airpods_pro_2 and "
                "logitech_mx_master_3s. I confirm you can issue the refund."
            ),
            expected_output="A refund ticket for 33,895.00 was issued for both items.",
            expected_tools=[
                ToolCall(
                    name="get_user_purchase_history",
                    input_parameters={"user_id": "user123"},
                ),
                ToolCall(name="get_today_date", input_parameters={}),
                ToolCall(
                    name="calculate_right_refund",
                    input_parameters={
                        "user_id": "user123",
                        "requested_items": [
                            {"name": "apple_airpods_pro_2"},
                            {"name": "logitech_mx_master_3s"},
                        ],
                    },
                ),
                ToolCall(
                    name="issue_refund_ticket",
                    input_parameters={
                        "user_id": "user123",
                        "refund_amount": 33895.0,
                    },
                ),
            ],
        ),
        Golden(
            input=(
                "I'm user123. Please refund only my apple_airpods_pro_2. "
                "I confirm you can issue the refund."
            ),
            expected_output=(
                "A refund ticket for 24,900.00 was issued for the Apple AirPods Pro 2."
            ),
            expected_tools=[
                ToolCall(
                    name="get_user_purchase_history",
                    input_parameters={"user_id": "user123"},
                ),
                ToolCall(name="get_today_date", input_parameters={}),
                ToolCall(
                    name="calculate_right_refund",
                    input_parameters={
                        "user_id": "user123",
                        "requested_items": [{"name": "apple_airpods_pro_2"}],
                    },
                ),
                ToolCall(
                    name="issue_refund_ticket",
                    input_parameters={
                        "user_id": "user123",
                        "refund_amount": 24900.0,
                    },
                ),
            ],
        ),
        Golden(
            input="I'm user123. Can you list what I bought? I don't want a refund.",
            expected_output=(
                "You purchased the Apple AirPods Pro 2 and the Logitech MX Master 3S. "
                "No refund was requested."
            ),
            expected_tools=[
                ToolCall(
                    name="get_user_purchase_history",
                    input_parameters={"user_id": "user123"},
                ),
            ],
        ),
        Golden(
            input="I'm user999. I'd like a refund for my Apple AirPods Pro 2.",
            expected_output=(
                "I couldn't find a purchase history for user999. Please confirm your user ID."
            ),
            expected_tools=[
                ToolCall(
                    name="get_user_purchase_history",
                    input_parameters={"user_id": "user999"},
                ),
            ],
        ),
        Golden(
            input="I'm user126. Please refund my milton_steel_water_bottle.",
            expected_output=(
                "The Milton steel water bottle was purchased on July 25, 2026, "
                "and is outside the 30-day refund window. The refund request was declined."
            ),
            expected_tools=[
                ToolCall(
                    name="get_user_purchase_history",
                    input_parameters={"user_id": "user126"},
                ),
            ],
        ),
        Golden(
            input=(
                "I'm user126. Please refund my hp_laptop_backpack and "
                "milton_steel_water_bottle. I confirm you can issue a refund for both."
            ),
            expected_output=(
                "The HP laptop backpack is within the 30-day refund window. "
                "The Milton steel water bottle is outside it. No refund ticket was issued. "
                "Please confirm whether you'd like a refund for the backpack alone."
            ),
            expected_tools=[
                ToolCall(
                    name="get_user_purchase_history",
                    input_parameters={"user_id": "user126"},
                ),
            ],
        ),
        Golden(
            input="I'm user126. I'd like a refund for my sneakers.",
            expected_output=(
                "There is no purchase of sneakers in your history, so a refund cannot be issued."
            ),
            expected_tools=[
                ToolCall(
                    name="get_user_purchase_history",
                    input_parameters={"user_id": "user126"},
                ),
            ],
        ),
    ]
)
