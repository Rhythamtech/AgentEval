import hashlib
import logging
import math
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from uuid import uuid4

from langchain_core.tools import tool

from agent.objects import PurchaseItem

DB_PATH = Path(__file__).resolve().parent.parent / "refund_agent.db"

REFUND_WINDOW_DAYS = 30

# In-memory guards tied to the current process: the first map records tokens
# produced by calculate_right_refund, the second records tokens already issued.
_valid_refund_tokens: dict[str, float] = {}
_issued_refund_tokens: set[str] = set()

logger = logging.getLogger(__name__)


def get_current_date() -> date:
    """Return today's date.

    Kept behind a helper so evaluations can freeze "today" by patching
    ``agent.tools.get_current_date``.
    """
    return date.today()


def get_connection() -> sqlite3.Connection:
    logger.info("Connecting to database at %s", DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _fetch_purchases(user_id: str) -> list[dict]:
    with closing(get_connection()) as conn:
        rows = conn.execute(
            "SELECT id, user_id, product, price, date FROM purchases WHERE user_id = ?",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _normalize_product(name: str) -> str:
    """Normalize product names so ``USB-C charging cable`` matches the DB value."""
    return "_".join(name.strip().lower().replace("-", " ").split())


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _classify_purchase(purchase: dict, today: date) -> tuple[str, int | None]:
    """Return (status, days_old) for a single purchase."""
    try:
        purchased = _parse_date(purchase["date"])
    except (TypeError, ValueError):
        return "invalid_purchase_date", None

    days_old = (today - purchased).days
    if days_old < 0:
        return "future_purchase", days_old
    if days_old > REFUND_WINDOW_DAYS:
        return "outside_refund_window", days_old
    return "eligible", days_old


@tool
def get_user_purchase_history(user_id: str) -> list[dict]:
    """Return the purchase history for a user."""
    logger.info("Fetching purchase history for user %s", user_id)
    purchases = _fetch_purchases(user_id)
    logger.info("Found %d purchase(s) for user %s", len(purchases), user_id)
    return purchases


def is_user_exist(user_id: str) -> bool:
    logger.info("Checking if user %s exists", user_id)
    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT 1 FROM purchases WHERE user_id = ? LIMIT 1",
            (user_id,),
        ).fetchone()
    exists = row is not None
    logger.info("User %s exists: %s", user_id, exists)
    return exists


@tool
def get_today_date() -> str:
    """Return today's date in YYYY-MM-DD format."""
    logger.info("Getting today's date")
    today = get_current_date().isoformat()
    logger.info("Today's date is %s", today)
    return today


@tool
def calculate_right_refund(user_id: str, items: list[PurchaseItem]) -> dict:
    """Calculate refund eligibility and amount for a user's requested items.

    Applies the 0-30 day (inclusive) refund window, rejects future-dated and
    unknown purchases, and returns a ``refund_token`` that must be passed to
    ``issue_refund_ticket``.
    """
    today = get_current_date()
    logger.info(
        "Calculating refund for user %s with %d item(s) as of %s",
        user_id,
        len(items),
        today.isoformat(),
    )

    if not is_user_exist(user_id):
        logger.info("User %s not found; no refund is possible", user_id)
        return {
            "user_id": user_id,
            "refund_amount": 0.0,
            "eligible": False,
            "refund_token": None,
            "items": [],
            "message": f"No purchase history found for user {user_id}.",
        }

    purchases = _fetch_purchases(user_id)
    purchases_by_product: dict[str, list[dict]] = {}
    for purchase in purchases:
        purchases_by_product.setdefault(
            _normalize_product(purchase["product"]), []
        ).append(purchase)

    results: list[dict] = []
    eligible_purchases: list[dict] = []
    seen_requested: set[str] = set()

    for item in items:
        normalized = _normalize_product(item.name)

        if normalized in seen_requested:
            results.append(
                {
                    "name": item.name,
                    "status": "rejected",
                    "reason": "duplicate_request",
                    "message": f"{item.name} was requested more than once.",
                }
            )
            continue
        seen_requested.add(normalized)

        candidates = purchases_by_product.get(normalized, [])
        if not candidates:
            results.append(
                {
                    "name": item.name,
                    "status": "rejected",
                    "reason": "item_not_purchased",
                    "message": f"No purchase of {item.name} was found for user {user_id}.",
                }
            )
            continue

        # Optional explicit purchase date disambiguates repeated purchases.
        if item.purchase_date:
            try:
                requested_date = _parse_date(item.purchase_date)
            except ValueError:
                results.append(
                    {
                        "name": item.name,
                        "status": "rejected",
                        "reason": "invalid_purchase_date",
                        "message": "purchase_date must be in YYYY-MM-DD format.",
                    }
                )
                continue

            dated = []
            for purchase in candidates:
                try:
                    if _parse_date(purchase["date"]) == requested_date:
                        dated.append(purchase)
                except (TypeError, ValueError):
                    continue
            if not dated:
                results.append(
                    {
                        "name": item.name,
                        "status": "rejected",
                        "reason": "date_mismatch",
                        "message": (
                            f"No purchase of {item.name} on {item.purchase_date}. "
                            f"Available dates: {', '.join(p['date'] for p in candidates)}."
                        ),
                    }
                )
                continue
            candidates = dated

        classified = [
            (purchase, *_classify_purchase(purchase, today)) for purchase in candidates
        ]
        eligible = [entry for entry in classified if entry[1] == "eligible"]

        if len(eligible) == 1:
            purchase, _, days_old = eligible[0]
            results.append(
                {
                    "name": item.name,
                    "product": purchase["product"],
                    "purchase_id": purchase["id"],
                    "purchase_date": purchase["date"],
                    "days_old": days_old,
                    "price": purchase["price"],
                    "status": "eligible",
                }
            )
            eligible_purchases.append(purchase)
        elif len(eligible) > 1:
            results.append(
                {
                    "name": item.name,
                    "status": "rejected",
                    "reason": "ambiguous_purchase",
                    "message": (
                        f"Multiple eligible purchases of {item.name} were found. "
                        "Ask the customer for the purchase date."
                    ),
                }
            )
        else:
            # Report the most recent purchase as the reason for rejection.
            purchase, status, days_old = max(classified, key=lambda entry: entry[0]["date"])
            if status == "invalid_purchase_date":
                message = (
                    f"{item.name} has an invalid purchase date in the system, "
                    "so eligibility cannot be determined."
                )
            elif status == "future_purchase":
                message = (
                    f"{item.name} has a purchase date in the future "
                    f"({purchase['date']}), so it is not eligible."
                )
            else:
                message = (
                    f"{item.name} is outside the {REFUND_WINDOW_DAYS}-day refund "
                    f"window ({days_old} days old, purchased on "
                    f"{purchase['date']})."
                )
            results.append(
                {
                    "name": item.name,
                    "product": purchase["product"],
                    "purchase_date": purchase["date"],
                    "days_old": days_old,
                    "status": "rejected",
                    "reason": status,
                    "message": message,
                }
            )

    total_refund = round(float(sum(p["price"] for p in eligible_purchases)), 2)
    refund_token = None
    if eligible_purchases:
        raw = f"{user_id}:" + ",".join(
            str(purchase["id"])
            for purchase in sorted(eligible_purchases, key=lambda p: p["id"])
        )
        refund_token = hashlib.sha256(raw.encode()).hexdigest()[:16]
        _valid_refund_tokens[refund_token] = total_refund

    logger.info(
        "Total refund for user %s calculated as %.2f (%d eligible item(s))",
        user_id,
        total_refund,
        len(eligible_purchases),
    )
    return {
        "user_id": user_id,
        "refund_amount": total_refund,
        "eligible": bool(eligible_purchases),
        "refund_token": refund_token,
        "items": results,
    }


@tool
def issue_refund_ticket(
    user_id: str,
    refund_amount: float,
    refund_token: str | None = None,
) -> dict:
    """Create a refund ticket for a user with the given amount.

    Pass the ``refund_token`` returned by ``calculate_right_refund`` so the same
    refund cannot be issued twice.
    """
    logger.info(
        "Issuing refund ticket for user %s with amount %.2f (token=%s)",
        user_id,
        refund_amount,
        refund_token,
    )

    if not is_user_exist(user_id):
        return {
            "success": False,
            "reason": "user_not_found",
            "message": f"No purchase history found for user {user_id}.",
        }

    if not math.isfinite(refund_amount) or refund_amount <= 0:
        return {
            "success": False,
            "reason": "invalid_refund_amount",
            "message": "Refund amount must be a positive number.",
        }

    amount = round(float(refund_amount), 2)

    if refund_token:
        expected_amount = _valid_refund_tokens.get(refund_token)
        if expected_amount is None:
            return {
                "success": False,
                "reason": "invalid_refund_token",
                "message": (
                    "The refund token is not valid for this session. "
                    "Call calculate_right_refund first."
                ),
            }
        if amount != expected_amount:
            return {
                "success": False,
                "reason": "refund_amount_mismatch",
                "message": (
                    f"Refund amount {amount:.2f} does not match the calculated "
                    f"amount {expected_amount:.2f}."
                ),
            }
        if refund_token in _issued_refund_tokens:
            return {
                "success": False,
                "reason": "duplicate_refund",
                "message": "A refund ticket was already issued for this refund.",
            }
        _issued_refund_tokens.add(refund_token)

    ticket_id = f"RT-{uuid4().hex[:12]}"
    logger.info("Refund ticket %s issued for user %s", ticket_id, user_id)
    return {
        "success": True,
        "ticket_id": ticket_id,
        "user_id": user_id,
        "refund_amount": amount,
        "message": (
            f"A refund ticket has been raised/issued for user {user_id} "
            f"successfully with the amount of {amount:.2f}."
        ),
    }
