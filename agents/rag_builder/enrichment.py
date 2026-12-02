"""LLM-based enrichment of preprocessed ServiceNow KB articles.

Run from the project root:
    python agents/rag_builder/enrichment.py

The script resumes from data/enriched_articles.json. Articles already marked
successful are reused; failed or pending articles are retried.
"""

import json
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

INPUT_FILE = BASE_DIR / "data" / "processed_articles.json"
OUTPUT_FILE = BASE_DIR / "data" / "enriched_articles.json"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

MAX_ATTEMPTS = 5
CONNECT_TIMEOUT = 15
READ_TIMEOUT = 120
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class EnrichmentError(Exception):
    """Raised when an article cannot be enriched."""


def _duration_seconds(value: str | None) -> float | None:
    """Parse numeric Retry-After values or durations such as '1m2.5s'."""
    if not value:
        return None

    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    matches = re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", value.lower())
    if not matches:
        return None

    multipliers = {"h": 3600, "m": 60, "s": 1}
    return sum(float(amount) * multipliers[unit] for amount, unit in matches)


def _retry_delay(response: requests.Response | None, attempt: int) -> float:
    """Choose a wait based on server rate-limit headers, then back off."""
    if response is not None:
        headers = response.headers

        retry_after = _duration_seconds(headers.get("Retry-After"))
        if retry_after is None:
            retry_after = _duration_seconds(
                headers.get("x-ratelimit-reset-requests")
            )
        if retry_after is not None:
            # Avoid an accidental zero-second retry; honor longer server waits.
            return max(1.0, retry_after)

        # Some providers return an HTTP-date in Retry-After.
        date_value = headers.get("Retry-After")
        if date_value:
            try:
                retry_at = parsedate_to_datetime(date_value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(1.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass

    # Fallback: 15, 30, 60, 120 seconds (capped at 120).
    return min(15 * (2 ** (attempt - 1)), 120)


def _build_prompt(title: str, article_text: str) -> str:
    return f"""You are an enterprise Knowledge Base enrichment assistant.

Analyze the KB article and generate metadata to improve semantic search and
RAG retrieval. Use only information supported by the article.

ARTICLE TITLE:
{title}

ARTICLE CONTENT:
{article_text}

Return ONLY a valid JSON object with these fields:
- tags: 5 to 10 relevant technical or functional keywords/phrases.
- utterances: 5 to 8 realistic user questions answerable from this article.
- summary: a concise summary of 2 to 3 sentences.

Do not invent facts. Do not include markdown fences.

Example structure:
{{
  "tags": ["keyword 1", "keyword 2"],
  "utterances": ["How do I ...?", "Where can I ...?"],
  "summary": "This article explains ..."
}}"""


def generate_enrichment(title: str, article_text: str) -> dict[str, Any]:
    """Call Groq and return validated tags, utterances and summary."""
    if not GROQ_API_KEY:
        raise EnrichmentError("GROQ_API_KEY is missing from the project .env file.")

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Generate accurate metadata for enterprise knowledge-base "
                    "articles. Return valid JSON only."
                ),
            },
            {"role": "user", "content": _build_prompt(title, article_text)},
        ],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = None
        try:
            response = requests.post(
                GROQ_URL,
                headers=headers,
                json=payload,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
            )
            response.raise_for_status()

            result = response.json()
            raw_content = result["choices"][0]["message"]["content"]
            raw_content = re.sub(
                r"^```(?:json)?\s*|\s*```$", "", raw_content.strip(),
                flags=re.IGNORECASE,
            )
            metadata = json.loads(raw_content)

            tags = metadata.get("tags")
            utterances = metadata.get("utterances")
            summary = metadata.get("summary")

            if not isinstance(tags, list) or not all(isinstance(x, str) for x in tags):
                raise ValueError("LLM returned an invalid 'tags' field.")
            if not isinstance(utterances, list) or not all(
                isinstance(x, str) for x in utterances
            ):
                raise ValueError("LLM returned an invalid 'utterances' field.")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("LLM returned an empty or invalid 'summary' field.")

            return {
                "tags": [x.strip() for x in tags if x.strip()],
                "utterances": [x.strip() for x in utterances if x.strip()],
                "summary": summary.strip(),
            }

        except requests.HTTPError as error:
            status = error.response.status_code if error.response is not None else None
            if status not in RETRYABLE_STATUS_CODES or attempt == MAX_ATTEMPTS:
                raise EnrichmentError(f"Groq API error ({status}): {error}") from error

            delay = _retry_delay(error.response, attempt)
            print(
                f"Rate limit/server response {status}; "
                f"retrying in {delay:.1f}s ({attempt}/{MAX_ATTEMPTS - 1})"
            )
            time.sleep(delay)

        except (requests.ConnectionError, requests.Timeout) as error:
            if attempt == MAX_ATTEMPTS:
                raise EnrichmentError(f"Groq connection failed: {error}") from error
            delay = _retry_delay(response, attempt)
            print(f"Connection issue; retrying in {delay:.1f}s ({attempt}/{MAX_ATTEMPTS - 1})")
            time.sleep(delay)

        except (ValueError, KeyError, IndexError, TypeError) as error:
            if attempt == MAX_ATTEMPTS:
                raise EnrichmentError(f"Invalid Groq response: {error}") from error
            delay = _retry_delay(response, attempt)
            print(f"Invalid response; retrying in {delay:.1f}s ({attempt}/{MAX_ATTEMPTS - 1})")
            time.sleep(delay)

    raise EnrichmentError("Enrichment failed after all retry attempts.")


def _article_key(article: dict[str, Any]) -> str:
    """Use ServiceNow sys_id as the stable key, with article number as fallback."""
    return str(article.get("sys_id") or article.get("number") or "").strip()


def _load_existing() -> dict[str, dict[str, Any]]:
    """Load previous output so successful articles are not regenerated."""
    if not OUTPUT_FILE.exists():
        return {}

    try:
        with OUTPUT_FILE.open("r", encoding="utf-8") as file:
            existing = json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        raise EnrichmentError(
            f"Could not read existing output {OUTPUT_FILE}: {error}. "
            "Repair or rename the file before running again."
        ) from error

    if not isinstance(existing, list):
        raise EnrichmentError("Existing enriched_articles.json must contain a JSON list.")

    return {
        _article_key(article): article
        for article in existing
        if isinstance(article, dict) and _article_key(article)
    }


def save_articles(articles: list[dict[str, Any]]) -> None:
    """Atomically save current progress."""
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = OUTPUT_FILE.with_suffix(".tmp")
    temp_file.write_text(
        json.dumps(articles, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_file.replace(OUTPUT_FILE)


def enrich_articles() -> list[dict[str, Any]]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}. Run preprocessing.py first."
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        source_articles = json.load(file)

    if not isinstance(source_articles, list):
        raise EnrichmentError("processed_articles.json must contain a JSON list.")

    existing_by_key = _load_existing()
    output_articles: list[dict[str, Any]] = []

    # Build output in the same order as processed_articles.json.
    for source in source_articles:
        key = _article_key(source)
        previous = existing_by_key.get(key, {})
        merged = {**source, **previous}
        output_articles.append(merged)

    total = len(output_articles)
    already_done = sum(
        1 for article in output_articles
        if article.get("enrichment_status") == "success"
        and article.get("tags") is not None
        and article.get("utterances") is not None
        and article.get("summary")
    )
    print(f"Articles already enriched successfully: {already_done}")
    print(f"Articles to process/retry: {total - already_done}")

    for index, article in enumerate(output_articles):
        if (
            article.get("enrichment_status") == "success"
            and article.get("tags") is not None
            and article.get("utterances") is not None
            and article.get("summary")
        ):
            continue

        print(
            f"\n[{index + 1}/{total}] Enriching: "
            f"{article.get('number', 'Unknown')} | {article.get('title', '')}"
        )

        try:
            metadata = generate_enrichment(
                title=article.get("title", ""),
                article_text=article.get("text", ""),
            )
            article.update(metadata)
            article["enrichment_status"] = "success"
            article.pop("enrichment_error", None)
            print(f"Success | Tags: {len(metadata['tags'])} | Utterances: {len(metadata['utterances'])}")

        except EnrichmentError as error:
            article.update({
                "tags": [],
                "utterances": [],
                "summary": "",
                "enrichment_status": "failed",
                "enrichment_error": str(error),
            })
            print(f"Failed: {error}")

        # Persist after every attempted article. Existing successful records remain.
        save_articles(output_articles)

    return output_articles


def main() -> None:
    print("\n========== KB ENRICHMENT / RESUME MODE ==========\n")
    articles = enrich_articles()

    successful = sum(a.get("enrichment_status") == "success" for a in articles)
    failed = len(articles) - successful

    print("\n========== ENRICHMENT SUMMARY ==========")
    print(f"Total articles: {len(articles)}")
    print(f"Successfully enriched: {successful}")
    print(f"Failed: {failed}")
    print(f"Output file: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
