import threading

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src import db
from src.agent import build_agent
from src.config import CHAT_MODEL, OPENAI_API_KEY
from src.ingest import build_vectorstore
from src.streaming import QueueCallbackHandler

st.set_page_config(page_title="Support Assistant", page_icon="💬", layout="wide")

# Floats the launcher button and (when open) the chat panel over the page,
# bottom-right, like an embedded website widget. Relies on Streamlit's
# documented `key=` behavior, which adds a stable `st-key-<key>` class to a
# widget/container's wrapper element — safe to target, unlike undocumented
# internal class names that can change between Streamlit versions.
st.markdown(
    """
    <style>
    .st-key-chat_launcher button {
        position: fixed;
        bottom: 24px;
        right: 24px;
        width: 60px;
        height: 60px;
        border-radius: 50%;
        font-size: 1.5rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
        z-index: 1000;
    }
    .st-key-chat_widget_panel {
        position: fixed;
        bottom: 96px;
        right: 24px;
        width: 380px;
        max-width: 92vw;
        z-index: 999;
        border-radius: 16px !important;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.3);
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Indexing the knowledge base...")
def get_vectorstore():
    return build_vectorstore()


def get_agent(customer_email):
    # Rebuilt per selected customer (cheap — no I/O beyond the cached vectorstore)
    # so the agent's system prompt always reflects who's "logged in".
    return build_agent(get_vectorstore(), customer_email)


with st.sidebar:
    st.title("💬 Support Assistant")
    st.caption(f"Model: `{CHAT_MODEL}`")

    if not OPENAI_API_KEY:
        st.error("Set OPENAI_API_KEY in your .env file (see .env.example).")

    st.divider()
    st.subheader("Simulated login")
    st.caption("Stands in for real auth — picks which account tools look up.")
    customers = {c["email"]: c for c in db.list_customers()}
    options = ["(not logged in)"] + list(customers.keys())
    selected = st.selectbox("Logged in as", options)
    customer_email = None if selected == "(not logged in)" else selected
    if customer_email:
        c = customers[customer_email]
        st.caption(f"{c['name']} · {c['plan']} plan · {c['status']}")

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.pop("messages", None)
        st.session_state.pop("chat_history", None)
        st.rerun()

    st.divider()
    with st.expander("🎫 Support tickets (admin view)"):
        tickets = db.list_tickets()
        if not tickets:
            st.caption("No tickets yet.")
        for t in reversed(tickets):
            st.markdown(
                f"**{t['id']}** · `{t['priority']}` · {t['status']}\n\n"
                f"{t['customer_email']} — {t['subject']}"
            )
            st.caption(t["description"])
            st.divider()

# Stand-in for the site the widget would be embedded on.
st.title("Acme Inc.")
st.write(
    "This is a placeholder page standing in for your actual website — the support "
    "widget floats bottom-right over it, the way it would on a real product."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "widget_open" not in st.session_state:
    st.session_state.widget_open = False

if st.button("✕" if st.session_state.widget_open else "💬", key="chat_launcher"):
    st.session_state.widget_open = not st.session_state.widget_open
    st.rerun()

if st.session_state.widget_open:
    with st.container(key="chat_widget_panel", border=True):
        st.markdown("**💬 Support Assistant**")
        st.caption("Ask about your account, billing, or how something works.")

        messages_box = st.container(height=360, border=False)
        with messages_box:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        # Placed as a direct child of chat_widget_panel (not messages_box) so
        # it pins to the bottom of the floating card, not the whole page —
        # Streamlit sticks chat_input to the bottom of whichever container
        # it's a direct child of.
        user_input = st.chat_input("Type your question...", key="chat_widget_input")

        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})

            with messages_box:
                with st.chat_message("user"):
                    st.markdown(user_input)

                with st.chat_message("assistant"):
                    if not OPENAI_API_KEY:
                        reply = "I can't reach the model — OPENAI_API_KEY isn't configured."
                        st.markdown(reply)
                    else:
                        agent = get_agent(customer_email)
                        handler = QueueCallbackHandler()
                        inputs = {
                            "input": user_input,
                            "chat_history": st.session_state.chat_history,
                        }

                        def run_agent():
                            try:
                                agent.invoke(inputs, config={"callbacks": [handler]})
                            except Exception as exc:
                                handler.queue.put(f"\n\n_Something went wrong: {exc}_")
                                handler.end()

                        thread = threading.Thread(target=run_agent, daemon=True)
                        thread.start()
                        reply = st.write_stream(handler.tokens())
                        thread.join()

            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.session_state.chat_history.append(HumanMessage(content=user_input))
            st.session_state.chat_history.append(AIMessage(content=reply))
