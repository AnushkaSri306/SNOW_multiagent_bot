
"""File 1: Fetch published KB articles from ServiceNow.

Run:
    python agents/kb_agent/kb_client.py

Saves results to data/articles.json.
"""

import json
import os
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# Load .env from project root
BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

PAGE_SIZE = 100

FIELDS = (
    "sys_id,number,short_description,text,wiki,"
    "kb_knowledge_base,sys_updated_on,valid_to"
)

DATA_FILE = BASE_DIR / "data" / "articles.json"


class SnowError(Exception):
    pass


def _setting(name: str) -> str:
    value = os.getenv(name, "").strip()

    if not value:
        raise SnowError(f"Missing {name}. Add it to your .env file.")

    return value


def _session() -> requests.Session:
    session = requests.Session()

    session.auth = (
        _setting("SNOW_USER"),
        _setting("SNOW_PSW")
    )

    session.headers["Accept"] = "application/json"

    retry = Retry(
        total=4,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504]
    )

    adapter = HTTPAdapter(max_retries=retry)

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


def html_to_text(html: str) -> str:
    """Convert article HTML into readable plain text."""

    if not html:
        return ""

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style"]):
        tag.decompose()

    for level in range(1, 7):
        for heading in soup.find_all(f"h{level}"):
            heading.insert_before("\n\n## ")
            heading.insert_after("\n")

    for li in soup.find_all("li"):
        li.insert_before("\n- ")

    for cell in soup.find_all(["td", "th"]):
        cell.insert_after(" | ")

    for block in soup.find_all(
        ["p", "div", "br", "tr", "ul", "ol", "table", "pre"]
    ):
        block.insert_after("\n")

    lines = (
        " ".join(line.split())
        for line in soup.get_text().split("\n")
    )

    text = []
    blank = False

    for line in lines:
        if line:
            text.append(line)
            blank = False
        elif not blank:
            text.append("")
            blank = True

    return "\n".join(text).strip()


def fetch_articles() -> list[dict]:
    """Fetch published, active articles across accessible Knowledge Bases."""

    instance = _setting("SNOW_URL").rstrip("/")

    query = (
        "workflow_state=published"
        "^active=true"
        "^ORDERBYsys_id"
    )

    session = _session()

    articles: dict[str, dict] = {}
    offset = 0

    while True:

        response = session.get(
            f"{instance}/api/now/table/kb_knowledge",
            params={
                "sysparm_query": query,
                "sysparm_fields": FIELDS,
                "sysparm_limit": PAGE_SIZE,
                "sysparm_offset": offset,
                "sysparm_exclude_reference_link": "true",
            },
            timeout=60,
        )

        if response.status_code == 401:
            raise SnowError(
                "Login failed (401). Check SNOW_USER and SNOW_PSW."
            )

        if response.status_code == 403:
            raise SnowError(
                "Access denied (403). This user cannot read kb_knowledge."
            )

        response.raise_for_status()

        try:
            rows = response.json()["result"]

        except (ValueError, KeyError):
            raise SnowError(
                "ServiceNow did not return JSON. "
                "Check whether your developer instance is active."
            )

        for row in rows:

            sys_id = row.get("sys_id")

            if not sys_id:
                continue

            body = (
                html_to_text(row.get("text") or "")
                or (row.get("wiki") or "").strip()
            )

            articles[sys_id] = {
                "sys_id": sys_id,
                "number": row.get("number", ""),
                "title": (
                    row.get("short_description") or ""
                ).strip(),
                "text": body,
                "kb_id": row.get("kb_knowledge_base", ""),
                "updated_on": row.get("sys_updated_on", ""),
                "valid_to": row.get("valid_to", ""),
                "url": (
                    f"{instance}/kb_view.do?sys_kb_id={sys_id}"
                ),
            }

        print(
            f"Fetched page: {offset // PAGE_SIZE + 1} "
            f"| Records: {len(rows)} "
            f"| Total collected: {len(articles)}"
        )

        offset += PAGE_SIZE

        total = response.headers.get("X-Total-Count")

        done = (
            offset >= int(total)
            if total and total.isdigit()
            else not rows
        )

        if done:
            break

    return list(articles.values())


def main() -> None:

    try:
        articles = fetch_articles()

    except (SnowError, requests.RequestException) as error:
        raise SystemExit(f"Fetch failed: {error}")

    DATA_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = DATA_FILE.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            articles,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp.replace(DATA_FILE)

    empty = [
        article["number"]
        for article in articles
        if not article["text"]
    ]

    print("\n========== FETCH SUMMARY ==========")

    print(f"Total articles fetched: {len(articles)}")
    print(f"Articles without body text: {len(empty)}")
    print(f"Output file: {DATA_FILE}")

    if empty:
        print(
            "Empty articles:",
            ", ".join(empty[:10])
        )

    print("\nFirst 3 articles:")

    for article in articles[:3]:
        print(
            f"{article['number']} | {article['title']}"
        )


if __name__ == "__main__":
    main()
