"""Tiny JSON-file "databases" standing in for a real CRM/ticketing backend."""

import json
import threading
import uuid
from datetime import datetime, timezone
from typing import Optional

from src.config import CUSTOMERS_PATH, TICKETS_PATH

_lock = threading.Lock()

PLAN_ORDER = ["Free", "Pro", "Business"]


def _read_json(path) -> list:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, data: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_customer(email: str) -> Optional[dict]:
    email = email.strip().lower()
    for customer in _read_json(CUSTOMERS_PATH):
        if customer["email"].lower() == email:
            return customer
    return None


def change_customer_plan(email: str, new_plan: str) -> Optional[dict]:
    """Upgrade (immediate) or downgrade (scheduled for next renewal) a
    customer's plan, per the rules in data/kb/subscription-plans.md.

    Returns a dict with keys: customer (updated record), change_type
    ("upgrade" | "downgrade" | "none"), old_plan, new_plan. Returns None if
    the customer or plan name doesn't exist.
    """
    if new_plan not in PLAN_ORDER:
        return None

    email = email.strip().lower()
    with _lock:
        customers = _read_json(CUSTOMERS_PATH)
        for customer in customers:
            if customer["email"].lower() != email:
                continue

            old_plan = customer["plan"]
            if old_plan == new_plan:
                change_type = "none"
            elif PLAN_ORDER.index(new_plan) > PLAN_ORDER.index(old_plan):
                change_type = "upgrade"
                customer["plan"] = new_plan
                customer.pop("pending_plan", None)
            else:
                change_type = "downgrade"
                customer["pending_plan"] = new_plan

            _write_json(CUSTOMERS_PATH, customers)
            return {
                "customer": customer,
                "change_type": change_type,
                "old_plan": old_plan,
                "new_plan": new_plan,
            }
    return None


def cancel_customer_subscription(email: str) -> Optional[dict]:
    """Mark a subscription as canceling (access continues until renewal_date,
    no future auto-renewal). Returns the updated customer record, or None if
    not found.
    """
    email = email.strip().lower()
    with _lock:
        customers = _read_json(CUSTOMERS_PATH)
        for customer in customers:
            if customer["email"].lower() == email:
                customer["status"] = "canceling"
                _write_json(CUSTOMERS_PATH, customers)
                return customer
    return None


def create_ticket(
    customer_email: str,
    subject: str,
    description: str,
    priority: str = "normal",
) -> dict:
    with _lock:
        tickets = _read_json(TICKETS_PATH)
        ticket = {
            "id": f"TCK-{uuid.uuid4().hex[:8].upper()}",
            "customer_email": customer_email.strip().lower(),
            "subject": subject,
            "description": description,
            "priority": priority,
            "status": "open",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        tickets.append(ticket)
        _write_json(TICKETS_PATH, tickets)
        return ticket


def list_tickets() -> list:
    return _read_json(TICKETS_PATH)


def list_customers() -> list:
    return _read_json(CUSTOMERS_PATH)
