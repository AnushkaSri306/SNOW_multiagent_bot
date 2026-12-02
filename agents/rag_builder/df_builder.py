
"""
File 4: Build final KB DataFrame.

Responsibilities:
1. Read enriched KB articles.
2. Validate required fields.
3. Normalize metadata.
4. Create embedding-ready content.
5. Preserve original ServiceNow metadata.
6. Save final DataFrame as JSON.

Run:
    python agents/rag_builder/dataframe_builder.py
"""

import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "enriched_articles.json"
OUTPUT_FILE = BASE_DIR / "data" / "kb_dataframe.json"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

REQUIRED_FIELDS = [
    "sys_id",
    "number",
    "title",
    "text"
]

OUTPUT_COLUMNS = [
    "sys_id",
    "number",
    "title",
    "text",
    "summary",
    "tags",
    "utterances",
    "kb_id",
    "updated_on",
    "valid_to",
    "url",
    "enrichment_status",
    "content_for_embedding"
]


class DataFrameBuilderError(Exception):
    pass


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

def validate_article(article: dict) -> bool:
    """Check whether an article has its basic required fields."""

    for field in REQUIRED_FIELDS:
        if article.get(field) is None:
            return False

    return bool(
        str(article.get("sys_id", "")).strip()
        and str(article.get("title", "")).strip()
        and str(article.get("text", "")).strip()
    )


def normalize_list(value) -> list[str]:
    """Ensure tags and utterances are stored as lists."""

    if isinstance(value, list):
        return [
            str(item).strip()
            for item in value
            if item and str(item).strip()
        ]

    return []


# --------------------------------------------------
# EMBEDDING CONTENT
# --------------------------------------------------

def build_embedding_content(article: dict) -> str:
    """
    Combine relevant article information into searchable text.

    Original article content is retained.
    Generated metadata improves semantic retrieval.
    """

    sections = []

    title = article.get("title", "").strip()
    summary = article.get("summary", "").strip()

    tags = normalize_list(article.get("tags"))
    utterances = normalize_list(article.get("utterances"))

    if title:
        sections.append(f"Title: {title}")

    if summary:
        sections.append(f"Summary: {summary}")

    if tags:
        sections.append(
            "Tags: " + ", ".join(tags)
        )

    if utterances:
        sections.append(
            "Possible user questions:\n"
            + "\n".join(utterances)
        )

    text = article.get("text", "").strip()

    if text:
        sections.append(
            f"Article Content:\n{text}"
        )

    return "\n\n".join(sections)


# --------------------------------------------------
# DATAFRAME BUILDER
# --------------------------------------------------

def build_dataframe() -> pd.DataFrame:

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            "Run enrichment.py first."
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        articles = json.load(file)

    if not isinstance(articles, list):
        raise DataFrameBuilderError(
            "Expected a list of enriched articles."
        )

    valid_articles = []
    skipped = 0

    for article in articles:

        if not isinstance(article, dict):
            skipped += 1
            continue

        if not validate_article(article):
            skipped += 1
            print(
                f"Skipping invalid article: "
                f"{article.get('number', 'Unknown')}"
            )
            continue

        record = article.copy()

        # Normalize enrichment fields
        record["tags"] = normalize_list(
            record.get("tags")
        )

        record["utterances"] = normalize_list(
            record.get("utterances")
        )

        record["summary"] = (
            record.get("summary") or ""
        ).strip()

        record["enrichment_status"] = (
            record.get("enrichment_status", "pending")
        )

        # Create searchable content
        record["content_for_embedding"] = (
            build_embedding_content(record)
        )

        valid_articles.append(record)

    if not valid_articles:
        raise DataFrameBuilderError(
            "No valid articles available for DataFrame creation."
        )

    # Create DataFrame
    df = pd.DataFrame(valid_articles)

    # Add missing optional columns
    for column in OUTPUT_COLUMNS:
        if column not in df.columns:
            df[column] = None

    # Keep only required pipeline columns
    df = df[OUTPUT_COLUMNS]

    # Remove duplicate ServiceNow articles
    before_deduplication = len(df)

    df = df.drop_duplicates(
        subset=["sys_id"],
        keep="last"
    ).reset_index(drop=True)

    duplicates = before_deduplication - len(df)

    print("\n========== DATAFRAME VALIDATION ==========")

    print(f"Input articles: {len(articles)}")
    print(f"Valid articles: {before_deduplication}")
    print(f"Skipped articles: {skipped}")
    print(f"Duplicate articles removed: {duplicates}")
    print(f"Final DataFrame rows: {len(df)}")

    return df


# --------------------------------------------------
# SAVE DATAFRAME
# --------------------------------------------------

def save_dataframe(df: pd.DataFrame):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    records = json.loads(
        df.to_json(
            orient="records",
            force_ascii=False
        )
    )

    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    temp_file.write_text(
        json.dumps(
            records,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp_file.replace(OUTPUT_FILE)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n========== KB DATAFRAME BUILDER ==========\n")

    df = build_dataframe()

    save_dataframe(df)

    print("\n========== DATAFRAME SUMMARY ==========")

    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nEnrichment status:")
    print(df["enrichment_status"].value_counts().to_dict())

    print("\nEmbedding content preview:")

    print(
        df.iloc[0]["content_for_embedding"][:500]
    )

    print(f"\nOutput file: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
