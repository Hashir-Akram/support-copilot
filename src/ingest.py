"""Load the help-center knowledge base and build a FAISS vector store.

In production this would sync from the real Notion/Confluence workspace via
their APIs; for this project the KB is a folder of markdown articles under
data/kb/, which is enough to demonstrate the RAG pipeline end to end.
"""

import json
import logging

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import MarkdownTextSplitter
from langchain_core.vectorstores import VectorStore

from src.config import EMBEDDING_MODEL, KB_DIR, OPENAI_API_KEY, VECTORSTORE_DIR

logger = logging.getLogger(__name__)

_MANIFEST_NAME = "manifest.json"


def load_kb_documents():
    loader = DirectoryLoader(
        str(KB_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()
    splitter = MarkdownTextSplitter(chunk_size=800, chunk_overlap=100)
    return splitter.split_documents(docs)


def _kb_fingerprint() -> dict:
    """Filename -> last-modified time for every KB article, so we can tell
    whether the on-disk index is stale without re-embedding anything."""
    return {
        str(path.relative_to(KB_DIR)): path.stat().st_mtime_ns
        for path in sorted(KB_DIR.glob("**/*.md"))
    }


def build_vectorstore(force_rebuild: bool = False) -> VectorStore:
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
    manifest_path = VECTORSTORE_DIR / _MANIFEST_NAME
    current_fingerprint = _kb_fingerprint()

    if not force_rebuild and manifest_path.exists():
        try:
            saved_fingerprint = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            saved_fingerprint = None

        if saved_fingerprint == current_fingerprint:
            try:
                return FAISS.load_local(
                    str(VECTORSTORE_DIR),
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
            except Exception:
                logger.exception(
                    "Failed to load cached vector store from %s; rebuilding.",
                    VECTORSTORE_DIR,
                )

    chunks = load_kb_documents()
    # Note: relevance/confidence scoring is done manually in src/tools.py rather
    # than via FAISS's built-in similarity_search_with_relevance_scores — that
    # helper's cosine/euclidean score functions don't match how the underlying
    # FAISS index actually reports distance and produce nonsense (out-of-range,
    # even negative) scores. See src/tools.py for the corrected math.
    vectorstore = FAISS.from_documents(chunks, embeddings)

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    manifest_path.write_text(json.dumps(current_fingerprint), encoding="utf-8")

    return vectorstore
