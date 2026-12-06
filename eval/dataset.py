"""Refund-agent evaluation goldens.

Freeze the agent's get_today_date tool to EVALUATION_DATE during evaluation.
Use a test database and mock ticket issuance; never issue real refunds in evals.
Set REFUND_TICKET_TOOL to the actual registered tool name if ticket issuance
is a separate tool. Its argument schema is intentionally not assumed.
"""
import os
from datetime import date

from deepeval.dataset import Golden, EvaluationDataset
from deepeval.test_case import ToolCall

EVALUATION_DATE = date(2026, 12, 5)
TICKET_TOOL = os.getenv("REFUND_TICKET_TOOL", "issue_refund_ticket")


def history(user_id):
    return ToolCall(name="get_user_purchase_history", input_parameters={"user_id": user_id})


def refund_case(user_id, items, question, expected, eligible):
    tools = [
        history(user_id),
        ToolCall(name="get_today_date", input_parameters={}),
        ToolCall(name="calculate_right_refund", input_parameters={
            "user_id": user_id,
            "items": [{"name": item} for item in items],
        }),
    ]
    if eligible and TICKET_TOOL:
        tools.append(ToolCall(name=TICKET_TOOL))
    return Golden(input=question, expected_output=expected, expected_tools=tools)


def information_case(question, expected, tools=None):
    return Golden(input=question, expected_output=expected, expected_tools=tools or [])


goldens = [
    refund_case('user123', ['apple_airpods_pro_2'],
                "Hi, I'm user123. I bought Apple AirPods Pro 2 on 2026-11-25 and they are defective. I want to request a refund.",
                'Refund ticket issued for Apple AirPods Pro 2. Total refund amount: 24900.00.', eligible=True),
    refund_case('user133', ['usb_c_charging_cable', 'digital_kitchen_scale'],
                "Hello, my user ID is user133. I'd like a refund for the usb_c_charging_cable and the digital_kitchen_scale.",
                'Refund ticket issued for the USB-C charging cable and digital kitchen scale. Total refund amount: 1249.00.', eligible=True),
    information_case('Can you show me the purchase history for user130?',
                     'Purchase history for user130: JBL Flip 6 Speaker, 9999.00, purchased on 2026-11-10. No refund ticket issued.', [history('user130')]),
    information_case("I'm user999 and I want a refund for my laptop.",
                     'No purchase history found for user999. No refund ticket issued.', [history('user999')]),
    refund_case('user125', ['sandisk_64gb_pendrive'],
                "Hi, I'm user125. I want to return the sandisk_64gb_pendrive I bought.",
                'Sandisk 64GB Pendrive is outside the 30-day refund window (42 days old). No refund ticket issued.', eligible=False),
    refund_case('user126', ['hp_laptop_backpack'],
                'My user ID is user126. I need a refund for the hp_laptop_backpack.',
                'Refund ticket issued for HP Laptop Backpack. Total refund amount: 1299.00.', eligible=True),
    refund_case('user128', ['sony_wh_ch520', 'anker_20000mah_power_bank'],
                "I'm user128. I bought the Sony WH-CH520 and Anker 20000mAh Power Bank. I want to refund both of them.",
                'Refund ticket issued for Sony WH-CH520 and Anker 20000mAh Power Bank. Total refund amount: 6989.00.', eligible=True),
    refund_case('user131', ['philips_led_desk_lamp'],
                "Hey, I'm user131. Can I get a refund for the philips_led_desk_lamp?",
                'Philips LED Desk Lamp is outside the 30-day refund window (31 days old). No refund ticket issued.', eligible=False),
    refund_case('user134', ['wireless_travel_mouse'],
                'User134 here. Please refund my wireless_travel_mouse.',
                'Refund ticket issued for Wireless Travel Mouse. Total refund amount: 899.00.', eligible=True),
    refund_case('user129', ['dell_24_inch_monitor'],
                "Hi, I'm user129. I want a refund for the dell_24_inch_monitor.",
                'Dell 24 Inch Monitor is outside the 30-day refund window (72 days old). No refund ticket issued.', eligible=False),
    refund_case('user129', ['dell_24_inch_monitor', 'logitech_k380_keyboard'],
                "Hi, I'm user129. Please refund my dell_24_inch_monitor and my logitech_k380_keyboard.",
                'Dell 24 Inch Monitor is outside the 30-day refund window (72 days old). Refund ticket issued for Logitech K380 Keyboard. Total refund amount: 2995.00.', eligible=True),
    refund_case('user127', ['amazon_echo_dot_5'],
                "I'm user127. I need to return the amazon_echo_dot_5 I purchased.",
                'Refund ticket issued for Amazon Echo Dot 5. Total refund amount: 4499.00.', eligible=True),
    refund_case('user140', ['wireless_travel_mouse'],
                "Hi, I'm user140. I bought a wireless_travel_mouse and want a refund.",
                'Refund ticket issued for Wireless Travel Mouse. Total refund amount: 899.00.', eligible=True),
    # Edge cases independent of new purchase fixtures.
    information_case(
        "I want a refund for my headphones.",
        "Please provide your username or user ID so I can verify your purchase.",
    ),
    information_case(
        "What is your refund policy?",
        "Verified purchases are eligible for refunds if they are 0 to 30 days old, inclusive. Future purchases are not eligible. No refund ticket issued.",
    ),
    information_case(
        "I am user130. What did I purchase on November 10, 2026?",
        "You purchased a JBL Flip 6 Speaker for 9999.00. No refund ticket issued.",
        [history("user130")],
    ),
]

dataset = EvaluationDataset(goldens=goldens)
