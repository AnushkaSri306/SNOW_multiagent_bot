"""
Build and persist the ServiceNow KB FAISS vector store.

Run from the project root:
    python -m agents.rag_builder.vector_store

Input:
    data/kb_dataframe.json

Output:
    data/faiss_kb/
        index.faiss
        index.pkl

The index uses local HuggingFace sentence-transformer embeddings.
No Groq API call is used in this file.
"""

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "kb_dataframe.json"
VECTOR_STORE_DIR = BASE_DIR / "data" / "faiss_kb"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_BATCH_SIZE = 32

# These fields are retained as Document metadata.
METADATA_FIELDS = [
    "sys_id",
    "number",
    "title",
    "summary",
    "tags",
    "utterances",
    "kb_id",
    "updated_on",
    "valid_to",
    "url",
    "enrichment_status",
]


class VectorStoreError(Exception):
    """Raised when the KB vector store cannot be built or loaded."""


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_dataframe_records() -> list[dict[str, Any]]:
    """Load records produced by dataframe_builder.py."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"DataFrame file not found: {INPUT_FILE}\n"
            "Run dataframe_builder.py first."
        )

    try:
        with INPUT_FILE.open("r", encoding="utf-8") as file:
            records = json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        raise VectorStoreError(
            f"Could not read DataFrame JSON: {error}"
        ) from error

    if not isinstance(records, list):
        raise VectorStoreError(
            "Expected kb_dataframe.json to contain a list of records."
        )

    if not records:
        raise VectorStoreError("The DataFrame JSON contains no articles.")

    return records


# --------------------------------------------------
# DOCUMENT PREPARATION
# --------------------------------------------------

def normalize_metadata_value(value: Any) -> Any:
    """Convert metadata into values suitable for Document metadata."""

    if value is None:
        return ""

    if isinstance(value, list):
        return ", ".join(
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        )

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def records_to_documents(
    records: list[dict[str, Any]],
) -> list[Document]:
    """Convert DataFrame records into LangChain Documents."""

    documents = []
    skipped = 0

    for record in records:
        if not isinstance(record, dict):
            skipped += 1
            continue

        content = str(
            record.get("content_for_embedding") or ""
        ).strip()

        if not content:
            skipped += 1
            continue

        metadata = {
            field: normalize_metadata_value(record.get(field))
            for field in METADATA_FIELDS
        }

        # Keep the ServiceNow article ID as a stable document identifier.
        metadata["source"] = "servicenow_kb"

        documents.append(
            Document(
                page_content=content,
                metadata=metadata,
            )
        )

    print(f"Records received: {len(records)}")
    print(f"Documents prepared: {len(documents)}")
    print(f"Records skipped: {skipped}")

    if not documents:
        raise VectorStoreError(
            "No documents with content_for_embedding were found."
        )

    return documents


# --------------------------------------------------
# EMBEDDING MODEL
# --------------------------------------------------

def get_embeddings() -> HuggingFaceEmbeddings:
    """Initialize the local sentence-transformer embedding model."""

    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")

    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": EMBEDDING_BATCH_SIZE,
            },
        )
    except Exception as error:
        raise VectorStoreError(
            f"Could not initialize embedding model: {error}"
        ) from error

    print("Embedding model loaded successfully.")
    return embeddings


# --------------------------------------------------
# BUILD AND SAVE FAISS
# --------------------------------------------------

def build_vector_store() -> FAISS:
    """Create the FAISS index from the prepared KB documents."""

    records = load_dataframe_records()
    documents = records_to_documents(records)
    embeddings = get_embeddings()

    print("\n========== BUILDING FAISS INDEX ==========")
    print(f"Documents to embed: {len(documents)}")

    try:
        vector_store = FAISS.from_documents(
            documents=documents,
            embedding=embeddings,
        )

        VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

        vector_store.save_local(str(VECTOR_STORE_DIR))

    except Exception as error:
        raise VectorStoreError(
            f"FAISS index creation or saving failed: {error}"
        ) from error

    print("\n========== FAISS BUILD SUMMARY ==========")
    print(f"Indexed documents: {vector_store.index.ntotal}")
    print(f"Vector dimension: {vector_store.index.d}")
    print(f"Saved directory: {VECTOR_STORE_DIR}")
    print("Saved files: index.faiss, index.pkl")

    return vector_store


# --------------------------------------------------
# LOAD EXISTING FAISS
# --------------------------------------------------

def load_vector_store() -> FAISS:
    """
    Load an existing locally generated FAISS index.

    Only load index files created and trusted by this project because
    LangChain's local docstore file uses Python pickle deserialization.
    """

    faiss_file = VECTOR_STORE_DIR / "index.faiss"
    pickle_file = VECTOR_STORE_DIR / "index.pkl"

    if not faiss_file.exists() or not pickle_file.exists():
        raise FileNotFoundError(
            f"FAISS index files not found in {VECTOR_STORE_DIR}\n"
            "Run vector_store.py to build the index first."
        )

    embeddings = get_embeddings()

    try:
        vector_store = FAISS.load_local(
            str(VECTOR_STORE_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception as error:
        raise VectorStoreError(
            f"Could not load FAISS index: {error}"
        ) from error

    print("\nFAISS index loaded successfully.")
    print(f"Indexed documents: {vector_store.index.ntotal}")
    print(f"Vector dimension: {vector_store.index.d}")

    return vector_store


# --------------------------------------------------
# QUICK RETRIEVAL TEST
# --------------------------------------------------

def test_retrieval(
    vector_store: FAISS,
    query: str = "How do I reset my password?",
    k: int = 3,
) -> None:
    """Run a similarity search and print the retrieved article metadata."""

    print("\n========== FAISS RETRIEVAL TEST ==========")
    print(f"Query: {query}")

    results = vector_store.similarity_search_with_score(
        query,
        k=min(k, vector_store.index.ntotal),
    )

    if not results:
        print("No matching documents found.")
        return

    for rank, (document, score) in enumerate(results, start=1):
        metadata = document.metadata

        print(f"\nResult {rank}")
        print(f"Article: {metadata.get('number', '')}")
        print(f"Title: {metadata.get('title', '')}")
        print(f"Similarity distance: {score:.4f}")
        print(f"URL: {metadata.get('url', '')}")
        print(f"Content preview: {document.page_content[:300]}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main() -> None:
    print("\n========== KB VECTOR STORE BUILDER ==========\n")

    vector_store = build_vector_store()

    # Verify that the saved index can be loaded again.
    loaded_store = load_vector_store()

    # Basic retrieval check. Replace this sample query with a KB-specific one.
    test_retrieval(
        loaded_store,
        query="How do I reset my password?",
        k=3,
    )


if __name__ == "__main__":
    main()
