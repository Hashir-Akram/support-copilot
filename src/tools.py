"""Tools the agent can call: RAG search over the help center, plus the two
"take actions, not just chat" capabilities — checking subscription status
and creating a support ticket for human escalation.
"""

from langchain_core.tools import tool
from langchain_core.vectorstores import VectorStore

from src import db, notify
from src.config import RETRIEVAL_CONFIDENCE_THRESHOLD


def build_tools(vectorstore: VectorStore):
    @tool
    def search_help_center(query: str) -> str:
        """Search the company's help center / knowledge base for articles relevant
        to the user's question. Always try this before answering a product,
        billing, or account question, and before deciding to escalate — the
        knowledge base covers password resets, billing/invoice questions,
        data export, and subscription plans, among other topics.
        """
        # similarity_search_with_score returns squared L2 distance (FAISS's native
        # metric). OpenAI embeddings are unit-normalized, so for unit vectors
        # squared_L2 = 2 - 2*cos_sim  =>  cos_sim = 1 - squared_L2 / 2. We compute
        # this ourselves rather than using LangChain's built-in
        # similarity_search_with_relevance_scores, whose cosine/euclidean score
        # functions don't match this index's actual output and produce scores
        # outside [0, 1] (sometimes badly negative).
        raw_results = vectorstore.similarity_search_with_score(query, k=4)
        if not raw_results:
            return "No relevant help center articles were found. Do not guess — tell the customer you don't have an answer, and consider escalating."

        results = [(doc, 1 - squared_l2 / 2) for doc, squared_l2 in raw_results]
        best_score = results[0][1]
        chunks = "\n\n---\n\n".join(
            f"Source: {doc.metadata.get('source', 'unknown')} (relevance: {score:.2f})\n{doc.page_content}"
            for doc, score in results
        )

        if best_score < RETRIEVAL_CONFIDENCE_THRESHOLD:
            return (
                f"LOW CONFIDENCE — the best match scored {best_score:.2f}, below the "
                f"{RETRIEVAL_CONFIDENCE_THRESHOLD} threshold. These articles may not "
                "actually answer the question. Treat them as background only, and "
                "prefer escalating to a human over presenting this as a confident "
                f"answer.\n\n{chunks}"
            )
        return chunks

    @tool
    def check_subscription_status(customer_email: str) -> str:
        """Look up a customer's subscription/account status by email address.
        Returns their plan, billing status (active/past_due/canceled), renewal
        date, and seat count. Use this whenever a customer asks about their own
        plan, billing status, or account details rather than guessing.
        """
        customer = db.get_customer(customer_email)
        if not customer:
            return (
                f"No account found for '{customer_email}'. Ask the customer to "
                "confirm the email address on their account, or escalate if they "
                "insist it's correct."
            )
        lines = [
            f"Name: {customer['name']}",
            f"Plan: {customer['plan']}",
            f"Status: {customer['status']}",
            f"Renewal date: {customer.get('renewal_date') or 'N/A (Free plan)'}",
            f"Seats: {customer['seats']}",
        ]
        if customer.get("pending_plan"):
            lines.append(
                f"Scheduled downgrade to {customer['pending_plan']} at next renewal."
            )
        return "\n".join(lines)

    @tool
    def change_subscription_plan(customer_email: str, new_plan: str) -> str:
        """Upgrade or downgrade a customer's subscription plan. new_plan must be
        one of "Free", "Pro", or "Business". Upgrades take effect immediately
        and are billed pro-rata; downgrades are scheduled for the customer's
        next renewal date and they keep current-plan features until then — per
        data/kb/subscription-plans.md. Only call this after the customer has
        clearly stated which plan they want; don't guess. Sends the customer a
        confirmation email.
        """
        result = db.change_customer_plan(customer_email, new_plan)
        if not result:
            return (
                f"Could not change plan — either no account found for "
                f"'{customer_email}', or '{new_plan}' isn't a valid plan "
                "(must be Free, Pro, or Business)."
            )

        if result["change_type"] == "none":
            return f"Customer is already on the {new_plan} plan — no change made."

        notify.send_plan_change_notification(result["customer"], result)

        if result["change_type"] == "upgrade":
            return (
                f"Upgraded {customer_email} from {result['old_plan']} to {new_plan}, "
                "effective immediately (billed pro-rata for the rest of this cycle). "
                "A confirmation email has been sent."
            )
        return (
            f"Scheduled a downgrade for {customer_email} from {result['old_plan']} to "
            f"{new_plan}, effective at their next renewal date. They keep "
            f"{result['old_plan']} features until then. A confirmation email has been sent."
        )

    @tool
    def cancel_subscription(customer_email: str) -> str:
        """Cancel a customer's subscription (stops future auto-renewal; does not
        refund the current period — per data/kb/subscription-plans.md). The
        customer keeps access until their current paid period ends.

        This is a high-stakes, hard-to-reverse action: only call it after the
        customer has explicitly confirmed in this conversation that they want
        to cancel (e.g. they said "yes, cancel it" after you asked them to
        confirm) — never on a first ambiguous mention of canceling. Sends the
        customer a confirmation email.
        """
        customer = db.cancel_customer_subscription(customer_email)
        if not customer:
            return f"No account found for '{customer_email}'."

        notify.send_cancellation_notification(customer)
        renewal = customer.get("renewal_date")
        return (
            f"Subscription canceled for {customer_email}. They'll keep access until "
            f"{renewal or 'the end of their current period'}, with no further charges. "
            "A confirmation email has been sent."
        )

    @tool
    def create_support_ticket(
        customer_email: str,
        subject: str,
        description: str,
        priority: str = "normal",
    ) -> str:
        """Escalate the conversation to a human support agent by creating a
        support ticket. Use this when: the knowledge base does not confidently
        answer the question, the request needs identity verification or a
        refund/billing exception, the customer explicitly asks for a human, or
        the customer is upset/frustrated. priority must be one of "low",
        "normal", "high", or "urgent". Always tell the customer you've created
        the ticket and give them the ticket ID after calling this.
        """
        if priority not in {"low", "normal", "high", "urgent"}:
            priority = "normal"
        ticket = db.create_ticket(customer_email, subject, description, priority)
        notify.send_ticket_notification(ticket)
        return (
            f"Ticket {ticket['id']} created (priority: {priority}). "
            "A human support agent will follow up by email."
        )

    return [
        search_help_center,
        check_subscription_status,
        change_subscription_plan,
        cancel_subscription,
        create_support_ticket,
    ]
