"""Small FAISS retrieval check. Run from the project root:
python -m agents.rag_agent.knowledge_eval "How do I reset my password?"
"""
import json
import sys

from .knowledge_core import search_vectors


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Pass a search question in quotes.')
    results = search_vectors(' '.join(sys.argv[1:]), limit=10)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
