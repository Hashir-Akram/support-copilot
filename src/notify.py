"""Email notifications: to the support team when a ticket is created, and to
customers themselves when the agent takes an account action on their behalf
(plan change, cancellation).

Fails soft: if SMTP isn't configured (e.g. local dev without a mail account),
we log a warning and move on instead of crashing the chat turn that triggered
the action. The underlying action (ticket/plan change/cancellation) already
happened in the mock DB regardless — the email is a convenience on top of
that, never the source of truth.
"""

import logging
import smtplib
from email.message import EmailMessage

from src.config import (
    NOTIFICATION_FROM_EMAIL,
    SMTP_HOST,
    SMTP_PASSWORD,
    SMTP_PORT,
    SMTP_USE_TLS,
    SMTP_USERNAME,
    SUPPORT_TEAM_EMAIL,
)

logger = logging.getLogger(__name__)


def is_configured() -> bool:
    return bool(SMTP_HOST and NOTIFICATION_FROM_EMAIL and SUPPORT_TEAM_EMAIL)


def _send_email(to: str, subject: str, body: str, context: str) -> bool:
    """Shared send path. Returns True on success, False if skipped (not
    configured) or on failure — never raises, so a notification problem can't
    break the chat response that triggered it.
    """
    if not is_configured():
        logger.warning(
            "%s but email notifications aren't configured "
            "(set SMTP_HOST / NOTIFICATION_FROM_EMAIL / SUPPORT_TEAM_EMAIL in .env).",
            context,
        )
        return False

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = NOTIFICATION_FROM_EMAIL
    message["To"] = to
    message.set_content(body)

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
            if SMTP_USE_TLS:
                server.starttls()
            if SMTP_USERNAME:
                server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.send_message(message)
        return True
    except Exception:
        logger.exception("Failed to send email (%s) to %s", context, to)
        return False


def send_ticket_notification(ticket: dict) -> bool:
    """Email the support team about a newly created ticket."""
    return _send_email(
        to=SUPPORT_TEAM_EMAIL,
        subject=f"[{ticket['priority'].upper()}] New support ticket {ticket['id']}",
        body=(
            f"Ticket: {ticket['id']}\n"
            f"Priority: {ticket['priority']}\n"
            f"Customer: {ticket['customer_email']}\n"
            f"Subject: {ticket['subject']}\n\n"
            f"{ticket['description']}\n\n"
            f"Created at: {ticket['created_at']}"
        ),
        context=f"Ticket {ticket['id']} created",
    )


def send_plan_change_notification(customer: dict, change: dict) -> bool:
    """Email the customer confirming a plan upgrade/downgrade the agent made
    on their behalf, per src.db.change_customer_plan.
    """
    if change["change_type"] == "upgrade":
        body = (
            f"Hi {customer['name']},\n\n"
            f"Your plan has been upgraded from {change['old_plan']} to {change['new_plan']}, "
            "effective immediately. You'll be billed pro-rata for the remainder of your "
            "current billing cycle.\n\n"
            f"Seats: {customer['seats']}\n"
            f"Next renewal: {customer.get('renewal_date') or 'N/A'}"
        )
        subject = f"Your plan has been upgraded to {change['new_plan']}"
    else:
        body = (
            f"Hi {customer['name']},\n\n"
            f"We've scheduled your downgrade from {change['old_plan']} to {change['new_plan']}. "
            f"You'll keep {change['old_plan']} features until your next renewal on "
            f"{customer.get('renewal_date') or 'N/A'}, when the new plan takes effect.\n\n"
            "You can change your mind any time before then."
        )
        subject = f"Your plan change to {change['new_plan']} is scheduled"

    return _send_email(
        to=customer["email"],
        subject=subject,
        body=body,
        context=f"Plan change for {customer['email']}",
    )


def send_cancellation_notification(customer: dict) -> bool:
    """Email the customer confirming their subscription cancellation."""
    return _send_email(
        to=customer["email"],
        subject="Your subscription cancellation is confirmed",
        body=(
            f"Hi {customer['name']},\n\n"
            "We've canceled auto-renewal on your subscription. You'll keep full access to "
            f"your {customer['plan']} plan until the end of your current paid period"
            f"{' (' + customer['renewal_date'] + ')' if customer.get('renewal_date') else ''}, "
            "and you won't be charged again after that.\n\n"
            "If this was a mistake, just reply and we can undo it before the period ends."
        ),
        context=f"Cancellation for {customer['email']}",
    )
