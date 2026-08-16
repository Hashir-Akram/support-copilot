# Support Assistant

A LangChain + Streamlit customer-support chatbot: answers questions from the
company's own help-center articles (RAG), checks a customer's subscription
status, and escalates to a human by creating a support ticket when it can't
confidently help — instead of just chatting.

## Architecture

```
Streamlit UI (app.py)
        │
        ▼
LangChain tool-calling agent (src/agent.py)  ──uses──▶ gpt-4o-mini (langchain-openai)
        │
        ├── search_help_center        (RAG over data/kb/*.md via FAISS, confidence-scored)
        ├── check_subscription_status (mock CRM lookup, data/customers.json)
        ├── change_subscription_plan  (upgrade/downgrade → data/customers.json + email)
        ├── cancel_subscription       (confirm-gated cancellation → data/customers.json + email)
        └── create_support_ticket     (escalation → data/tickets.json + email via src/notify.py)
```

- **Knowledge base**: `data/kb/*.md` stands in for the 500+ Notion/Confluence
  articles — swap the loader in `src/ingest.py` for the Notion/Confluence API
  when you're ready to point this at the real thing.
- **RAG embeddings**: OpenAI `text-embedding-3-small` — billed per token like
  any other OpenAI call, but the model is configurable via `EMBEDDING_MODEL`
  in `.env` if you want to swap it (e.g. `text-embedding-3-large`).
- **"Take actions" tools**: `check_subscription_status`,
  `change_subscription_plan`, `cancel_subscription`, and
  `create_support_ticket` are mock implementations against local JSON files;
  swap them for calls to your real CRM/ticketing API (Zendesk, Intercom,
  Salesforce, etc.) without touching the agent logic.
  - `change_subscription_plan` follows the upgrade/downgrade rules in
    `data/kb/subscription-plans.md`: upgrades apply immediately, downgrades
    are scheduled for the next renewal (stored as `pending_plan` until then).
  - `cancel_subscription` is confirmation-gated in the system prompt — the
    agent is instructed to explain the consequences and get an explicit
    "yes" from the customer before calling it, since it's a hard-to-reverse
    action. Both actions email the customer a confirmation via
    `src/notify.py`.
- **Escalation**: the system prompt instructs the model to create a ticket
  whenever the knowledge base doesn't confidently answer, the request needs
  identity verification or a billing exception, or the customer asks for a
  human — see `data/kb/*.md`, several articles explicitly say "escalate" for
  edge cases (lost account access, GDPR requests, refund disputes).
- **Confidence gating**: `search_help_center` scores its own results
  (`similarity_search_with_relevance_scores`) and marks the response
  `LOW CONFIDENCE` when nothing clears `RETRIEVAL_CONFIDENCE_THRESHOLD`
  (default `0.3`) — the agent is instructed to treat that as a signal to
  escalate rather than present a weak match as a real answer.
- **Email notifications**: `src/notify.py` emails the support team via SMTP
  whenever `create_support_ticket` runs. It fails soft — if SMTP isn't
  configured, the ticket is still created (that's the source of truth), you
  just don't get emailed about it; a warning is logged instead.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env        # then paste your OPENAI_API_KEY
streamlit run app.py
```

The first run embeds the KB articles via the OpenAI embeddings API and builds
the FAISS index in memory — subsequent runs reuse the cached vector store for
the lifetime of the Streamlit process.

Email notifications on escalation are optional — leave the `SMTP_*` vars in
`.env` blank to skip them (tickets are still created either way).

## Trying it out

Use the sidebar "Simulated login" dropdown to pick a mock customer, then ask
things like:

- "How do I reset my password?" → answered from the KB
- "Why was I charged twice?" → answered from the KB, or escalated if it
  actually looks like a duplicate charge
- "What's my current plan?" → looked up via `check_subscription_status`
- "I lost access to my account email" → escalated with a ticket, per the KB's
  own escalation guidance
- "I want to talk to a human" → escalated immediately

Created tickets show up in the sidebar's "Support tickets (admin view)"
panel.

## Notes / next steps for production

- Swap `data/customers.json` / `data/tickets.json` for real API calls in
  `src/db.py` — the tool signatures in `src/tools.py` don't need to change.
- Swap the KB loader in `src/ingest.py` for the Notion or Confluence API, and
  move `build_vectorstore()` to a scheduled job instead of building it at
  app startup, once the KB is large enough that indexing takes a while.
- Add real authentication instead of the sidebar dropdown so
  `check_subscription_status` uses the actual logged-in user's email.
- The default model is `gpt-4o-mini`; set `CHAT_MODEL=gpt-4o` in `.env` if you
  need stronger reasoning for more complex support volume.
