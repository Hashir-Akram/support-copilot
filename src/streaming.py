"""Token-level streaming support for the Streamlit UI.

AgentExecutor's own `.stream()` only yields whole steps (a tool call, then
the whole final answer at once) — not individual tokens. To get real
token-by-token streaming we run the agent in a background thread with a
callback handler that pushes each token onto a queue as the model generates
it; the main thread reads the queue and feeds it to `st.write_stream`.
"""

import queue
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

_STREAM_END = object()


class QueueCallbackHandler(BaseCallbackHandler):
    """Puts each LLM token onto a queue as it's generated.

    Tool-call decision steps stream empty-content chunks (their payload is in
    `tool_call_chunks`, not `content`), so filtering out empty tokens here
    naturally streams only the final answer text, not intermediate tool-call
    JSON fragments.
    """

    def __init__(self):
        self.queue: "queue.Queue[Any]" = queue.Queue()

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        if token:
            self.queue.put(token)

    def on_chain_end(self, outputs: Any, **kwargs: Any) -> None:
        # The outermost AgentExecutor run has no parent_run_id; use that to
        # signal "the whole agent turn is done" rather than firing after
        # every internal tool-calling sub-chain.
        if kwargs.get("parent_run_id") is None:
            self.queue.put(_STREAM_END)

    def on_chain_error(self, error: BaseException, **kwargs: Any) -> None:
        if kwargs.get("parent_run_id") is None:
            self.queue.put(_STREAM_END)

    def end(self) -> None:
        """Manually signal completion — used when the agent call raises before
        LangChain's own callback machinery gets a chance to fire on_chain_error
        (e.g. an error outside the chain run, like a network failure)."""
        self.queue.put(_STREAM_END)

    def tokens(self):
        """Generator of tokens as they arrive; stops once the agent run ends."""
        while True:
            item = self.queue.get()
            if item is _STREAM_END:
                break
            yield item
