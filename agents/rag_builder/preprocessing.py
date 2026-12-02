
"""
File 2: Preprocess ServiceNow KB articles.

Responsibilities:
1. Read fetched articles.
2. Clean HTML using BeautifulSoup.
3. Preserve headings, paragraphs, lists and tables.
4. Normalize text.
5. Remove empty articles.
6. Save processed articles.

Run:
    python agents/rag_builder/preprocessing.py
"""

import json
import re
from pathlib import Path

from bs4 import BeautifulSoup


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "articles.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed_articles.json"


def clean_html(content: str) -> str:
    """Convert HTML content into clean, readable text."""

    if not content:
        return ""

    soup = BeautifulSoup(content, "html.parser")

    # Remove unnecessary HTML elements
    for tag in soup([
        "script",
        "style",
        "noscript",
        "iframe",
        "svg",
        "meta",
        "link"
    ]):
        tag.decompose()

    # Preserve headings
    for heading in soup.find_all(
        ["h1", "h2", "h3", "h4", "h5", "h6"]
    ):
        heading.insert_before("\n\n")
        heading.insert_before("## ")
        heading.insert_after("\n")

    # Preserve list items
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
        li.insert_after("\n")

    # Preserve table structure
    for cell in soup.find_all(["td", "th"]):
        cell.insert_after(" | ")

    # Preserve paragraph and block boundaries
    for tag in soup.find_all(
        ["p", "div", "br", "tr", "ul", "ol", "table", "pre"]
    ):
        tag.insert_after("\n")

    text = soup.get_text()

    return normalize_text(text)


def normalize_text(text: str) -> str:
    """Normalize whitespace and remove unnecessary blank lines."""

    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove unwanted spaces
    lines = []

    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line)
        line = line.strip()

        if line:
            lines.append(line)

    # Remove duplicate consecutive lines
    cleaned_lines = []
    previous = None

    for line in lines:
        if line != previous:
            cleaned_lines.append(line)

        previous = line

    return "\n".join(cleaned_lines).strip()


def preprocess_article(article: dict) -> dict:
    """Clean an individual KB article."""

    processed = article.copy()

    processed["title"] = normalize_text(
        article.get("title", "")
    )

    processed["text"] = clean_html(
        article.get("text", "")
    )

    return processed


def preprocess_articles() -> list[dict]:
    """Load and preprocess all fetched articles."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            "Run fetch.py first."
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        articles = json.load(file)

    if not isinstance(articles, list):
        raise ValueError("Expected a list of KB articles.")

    processed_articles = []
    skipped = 0

    for article in articles:

        processed = preprocess_article(article)

        # Skip articles without useful content
        if not processed["title"] or not processed["text"]:
            skipped += 1
            continue

        processed_articles.append(processed)

    return processed_articles


def main():

    print("\n========== KB PREPROCESSING ==========\n")

    articles = preprocess_articles()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    temp_file.write_text(
        json.dumps(
            articles,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp_file.replace(OUTPUT_FILE)

    print(f"Articles processed: {len(articles)}")
    print(f"Output file: {OUTPUT_FILE}")

    print("\n========== SAMPLE PROCESSED ARTICLES ==========\n")

    for article in articles[:3]:

        print(f"Number: {article['number']}")
        print(f"Title: {article['title']}")
        print(f"Content length: {len(article['text'])}")
        print(f"Content preview: {article['text'][:300]}")
        print("-" * 60)


if __name__ == "__main__":
    main()
