
"""
ServiceNow KB RAG Agent - End-to-End Execution

Run:
    python -m agents.kb_agent.main
"""

from agents.kb_agent.vector_loader import load_vector_store
from agents.kb_agent.retriever import (
    get_llm,
    build_multi_query_retriever,
    retrieve_documents,
)
from agents.kb_agent.context_builder import build_context
from agents.kb_agent.generator import generate_answer


def run_query(question: str) -> str:

    if not question or not question.strip():
        return "Please enter a valid question."

    # 1. Load FAISS
    vector_store = load_vector_store()

    # 2. Initialize Groq LLM
    llm = get_llm()

    # 3. Build retriever
    retriever = build_multi_query_retriever(
        vector_store=vector_store,
        llm=llm,
    )

    # 4. Retrieve documents
    documents = retrieve_documents(
        query=question,
        retriever=retriever,
    )

    print(f"\nRetrieved documents: {len(documents)}")

    # 5. Build context
    context = build_context(documents)

    # 6. Generate answer
    answer = generate_answer(
        question=question,
        context=context,
    )

    return answer


def main():

    print("\n========== SERVICENOW KB RAG AGENT ==========")

    while True:

        question = input("\nAsk your question (type 'exit' to quit): ").strip()

        if question.lower() == "exit":
            print("RAG Agent stopped.")
            break

        try:
            answer = run_query(question)

            print("\n========== GENERATED ANSWER ==========")
            print(answer)
            print("\n" + "=" * 60)

        except Exception as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()
