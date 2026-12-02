
"""
Prepare retrieved KB documents as context for the LLM.
"""

from typing import Any


def build_context(
    documents: list[dict[str, Any]]
) -> str:
    """Combine retrieved documents into LLM-ready context."""

    if not documents:
        return "No relevant knowledge base articles found."

    context = []

    for doc in documents:
        metadata = doc.get("metadata", {})

        context.append(
            f"""
Article: {metadata.get('number', '')}
Title: {metadata.get('title', '')}
Summary: {metadata.get('summary', '')}
Content:
{doc.get('content', '')}
Source: {metadata.get('url', '')}
"""
        )

    return "\n\n".join(context)
