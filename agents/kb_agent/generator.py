
"""
Generate answers using retrieved KB context and Groq LLM.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def get_llm() -> ChatGroq:
    """Initialize Groq LLM."""

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
    )


def generate_answer(
    question: str,
    context: str,
) -> str:
    """Generate an answer grounded in retrieved KB documents."""

    if not context or context.startswith(
        "No relevant knowledge base articles"
    ):
        return "I couldn't find relevant information in the knowledge base."

    prompt = f"""
You are an enterprise IT knowledge base assistant.

Answer the user's question using ONLY the provided context.

Instructions:
- Give clear and simple answers.
- Use step-by-step instructions when applicable.
- Do not invent information.
- If the context does not contain the answer, say so.
- Mention the KB article number when available.
- Include the source URL when available.

Context:
{context}

User Question:
{question}

Answer:
"""

    try:
        llm = get_llm()
        response = llm.invoke(prompt)

        return response.content.strip()

    except Exception as error:
        raise RuntimeError(
            f"Answer generation failed: {error}"
        ) from error
