
"""
Multi-query retrieval for ServiceNow KB articles using FAISS.

Run from project root:
    python -m agents.kb_agent.retriever
"""

import logging
import os
from typing import Any

from dotenv import load_dotenv
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS

from agents.kb_agent.vector_loader import load_vector_store


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

DEFAULT_TOP_K = 4

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

# Display generated alternative queries in terminal.
logging.basicConfig(level=logging.INFO)

logging.getLogger(
    "langchain_classic.retrievers.multi_query"
).setLevel(logging.INFO)


# --------------------------------------------------
# CUSTOM EXCEPTIONS
# --------------------------------------------------

class RetrievalError(Exception):
    """Raised when multi-query retrieval fails."""


# --------------------------------------------------
# LLM INITIALIZATION
# --------------------------------------------------

def get_llm() -> ChatGroq:
    """Initialize Groq LLM for query generation."""

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is missing from .env")

    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
    )


# --------------------------------------------------
# MULTI-QUERY RETRIEVER
# --------------------------------------------------

def build_multi_query_retriever(
    vector_store: FAISS,
    llm: ChatGroq,
    k: int = DEFAULT_TOP_K,
) -> MultiQueryRetriever:
    """
    Build LangChain's prebuilt MultiQueryRetriever.

    The LLM generates alternative versions of the
    original question.

    FAISS searches each generated query.
    Duplicate documents are removed automatically.
    """

    if k < 1:
        raise ValueError("k must be at least 1.")

    if vector_store.index.ntotal == 0:
        raise RetrievalError("FAISS index is empty.")

    base_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k
        },
    )

    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
        include_original=True,
    )

    return multi_query_retriever


# --------------------------------------------------
# DOCUMENT RETRIEVAL
# --------------------------------------------------

def retrieve_documents(
    query: str,
    retriever: MultiQueryRetriever,
) -> list[dict[str, Any]]:
    """
    Retrieve unique KB documents using multiple queries.

    Returns a standardized list of dictionaries.
    """

    query = (query or "").strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    try:
        documents = retriever.invoke(query)

    except Exception as error:
        raise RetrievalError(
            f"Multi-query retrieval failed: {error}"
        ) from error

    results = []

    for rank, document in enumerate(documents, start=1):

        results.append({
            "rank": rank,
            "content": document.page_content,
            "metadata": document.metadata or {},
        })

    return results


# --------------------------------------------------
# FORMAT RESULTS
# --------------------------------------------------

def format_retrieved_results(
    results: list[dict[str, Any]],
) -> str:
    """Format retrieved documents for downstream RAG use."""

    if not results:
        return "No relevant KB articles were retrieved."

    sections = []

    for result in results:

        metadata = result["metadata"]

        section = (
            f"Rank: {result['rank']}\n"
            f"Article number: {metadata.get('number', '')}\n"
            f"Title: {metadata.get('title', '')}\n"
            f"Summary: {metadata.get('summary', '')}\n"
            f"URL: {metadata.get('url', '')}\n"
            f"Content:\n{result['content']}"
        )

        sections.append(section)

    return "\n\n" + (
        "\n\n" + "=" * 80 + "\n\n"
    ).join(sections)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

def print_results(results: list[dict[str, Any]]) -> None:
    """Print retrieved KB articles."""

    print("\n========== MULTI-QUERY RETRIEVAL RESULTS ==========")

    if not results:
        print("No matching KB articles found.")
        return

    print(f"Unique documents retrieved: {len(results)}")

    for result in results:

        metadata = result["metadata"]

        print(f"\nResult: {result['rank']}")
        print(f"Article: {metadata.get('number', '')}")
        print(f"Title: {metadata.get('title', '')}")
        print(f"Summary: {metadata.get('summary', '')}")
        print(f"URL: {metadata.get('url', '')}")
        print(f"Tags: {metadata.get('tags', '')}")

        print("\nContent preview:")
        print(result["content"][:500])

        print("-" * 80)


# --------------------------------------------------
# MAIN TEST
# --------------------------------------------------

def main() -> None:

    query = "How do I reset my password?"

    print("\n========== KB MULTI-QUERY RETRIEVER ==========")
    print(f"Original Query: {query}")

    # 1. Load FAISS
    vector_store = load_vector_store()

    # 2. Initialize LLM
    llm = get_llm()

    # 3. Build MultiQueryRetriever
    retriever = build_multi_query_retriever(
        vector_store=vector_store,
        llm=llm,
        k=DEFAULT_TOP_K,
    )

    # 4. Retrieve documents
    results = retrieve_documents(
        query=query,
        retriever=retriever,
    )

    # 5. Display results
    print_results(results)


if __name__ == "__main__":
    main()
