"""
knowledge_ingest.py

ServiceNow Knowledge ingestion pipeline:
- Incremental synchronization
- HTML cleaning
- Chunking
- Metadata enrichment
- Embedding generation
- FAISS indexing
- Article deletion / expiry handling
- SQLite state tracking
- Failure tracking
- Health monitoring
- Reconciliation
"""

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import sqlite3
import sys
from collections import Counter

from bs4 import BeautifulSoup

from .knowledge_core import (
    Snow,
    STATE_DB_PATH,
    derive_filters,
    upsert_article as store_article,
    delete_article,
)


# ============================================================
# CONFIGURATION
# ============================================================

log = logging.getLogger("kb_ingest")

DB_PATH = str(STATE_DB_PATH)

CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", 1200))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

STALE_DAYS = int(os.getenv("STALE_DAYS", 365))
MAX_HOURS_SINCE_SUCCESS = int(
    os.getenv("MAX_HOURS_SINCE_SUCCESS", 26)
)
MAX_OPEN_FAILURES = int(os.getenv("MAX_OPEN_FAILURES", 0))


# ============================================================
# SQLITE SCHEMA
# ============================================================

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS articles (
    article_id TEXT PRIMARY KEY,
    number TEXT,
    content_hash TEXT,
    snow_updated_on TEXT,
    last_synced TEXT,
    state TEXT,
    n_chunks INTEGER DEFAULT 0,
    valid_to TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started TEXT,
    finished TEXT,
    fetched INT,
    upserted INT,
    skipped INT,
    deleted INT,
    failed INT
);

CREATE TABLE IF NOT EXISTS failures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INT,
    article_id TEXT,
    number TEXT,
    error TEXT,
    at TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    vector_id INTEGER PRIMARY KEY,
    article_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL
);
"""


# ============================================================
# UTILITIES
# ============================================================

def now() -> str:
    return dt.datetime.now(
        dt.timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S")


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(
        DB_PATH,
        timeout=30,
    )

    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=30000")

    db.executescript(SCHEMA)

    # Migrate databases created by older versions of this script.
    cols = {r[1] for r in db.execute("PRAGMA table_info(articles)")}
    for col, ddl in (("valid_to", "TEXT DEFAULT ''"), ("n_chunks", "INTEGER DEFAULT 0"),
                     ("content_hash", "TEXT"), ("snow_updated_on", "TEXT"),
                     ("last_synced", "TEXT"), ("state", "TEXT"), ("number", "TEXT")):
        if col not in cols:
            db.execute(f"ALTER TABLE articles ADD COLUMN {col} {ddl}")
    db.commit()

    return db


def normalize_html(html: str) -> str:
    """Convert HTML KB content into readable plain text."""
    soup = BeautifulSoup(
        html or "",
        "html.parser",
    )

    # Remove non-content elements.
    for tag in soup([
        "script",
        "style",
        "noscript",
        "iframe",
    ]):
        tag.decompose()

    # Preserve useful structural boundaries.
    for tag in soup.find_all([
        "p", "div", "br", "li", "tr", "td", "th", "pre", "table", "ul", "ol",
        "h1", "h2", "h3", "h4", "h5", "h6",
    ]):
        tag.insert_before("\n")
        tag.insert_after("\n")

    # NOT strip=True: that discards the "\n" markers inserted above, collapsing the
    # whole article into a single line and breaking paragraph-aware chunking.
    text = soup.get_text(separator=" ")

    lines = [
        " ".join(line.split())
        for line in text.splitlines()
    ]

    return "\n".join(
        line for line in lines if line
    )


# ============================================================
# CHUNKING
# ============================================================

def _split_long_text(
    text: str,
    max_chars: int,
) -> list[str]:
    """Split oversized paragraphs without losing content."""
    chunks = []

    while len(text) > max_chars:
        split_at = text.rfind(
            " ",
            0,
            max_chars,
        )

        if split_at <= 0:
            split_at = max_chars

        chunks.append(
            text[:split_at].strip()
        )

        text = text[split_at:].strip()

    if text:
        chunks.append(text)

    return chunks


def chunk_text(
    article: dict,
    text: str,
) -> list[str]:
    """
    Chunk article text.

    Every chunk contains article number and title for retrieval
    context and citation traceability.
    """
    prefix = (
        f"[{article['number']}] "
        f"{article['title']}\n"
    )

    paragraphs = []

    for paragraph in text.splitlines():
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if len(paragraph) > CHUNK_CHARS:
            paragraphs.extend(
                _split_long_text(
                    paragraph,
                    CHUNK_CHARS,
                )
            )
        else:
            paragraphs.append(paragraph)

    chunks = []
    current = ""

    for paragraph in paragraphs:
        candidate = (
            f"{current}\n{paragraph}"
            if current
            else paragraph
        )

        if len(candidate) > CHUNK_CHARS and current:
            chunks.append(prefix + current)

            overlap = current[-CHUNK_OVERLAP:]

            current = (
                f"{overlap}\n{paragraph}"
                if overlap
                else paragraph
            )
        else:
            current = candidate

    if current.strip():
        chunks.append(prefix + current)

    return chunks


# ============================================================
# METADATA
# ============================================================

def metadata(article: dict) -> dict:
    return {
        "article_id": article["article_id"],
        "number": article["number"],
        "title": article["title"],
        "kb_base_id": article.get("kb_base_id", ""),
        "kb_base": article.get("kb_base", ""),
        "category": article.get("category", ""),
        "article_type": (article.get("article_type") or "text").lower(),
        "version": article.get("version", ""),
        "snow_updated_on": article.get("updated_on", ""),
        "valid_to": article.get("valid_to", ""),
        **derive_filters(article),
    }



def is_live(article: dict) -> bool:
    """Determine whether an article is published and unexpired."""
    state = str(
        article.get("state", "")
    ).lower()

    valid_to = str(
        article.get("valid_to") or ""
    )[:10]

    today = now()[:10]

    expired = bool(
        valid_to and valid_to < today
    )

    return state == "published" and not expired


# ============================================================
# FAISS ARTICLE STORAGE
# ============================================================

def upsert_article(article: dict, chunks: list[str], meta: dict):
    store_article(article["article_id"], chunks, meta)


# ============================================================
# EXPIRY SWEEP
# ============================================================

def expiry_sweep(
    db: sqlite3.Connection,
) -> int:
    """
    Remove expired articles even when ServiceNow sys_updated_on
    has not changed.
    """
    today = now()[:10]

    rows = db.execute(
        """
        SELECT article_id
        FROM articles
        WHERE state='published'
          AND n_chunks>0
          AND valid_to!=''
          AND substr(valid_to,1,10)<?
        """,
        (today,),
    ).fetchall()

    deleted = 0

    for (article_id,) in rows:
        delete_article(article_id)

        db.execute(
            """
            UPDATE articles
            SET state='expired',
                n_chunks=0,
                last_synced=?
            WHERE article_id=?
            """,
            (
                now(),
                article_id,
            ),
        )

        db.commit()  # release the write lock before the next delete_article()

        deleted += 1

    return deleted


# ============================================================
# INCREMENTAL SYNC
# ============================================================

def run_sync(
    full: bool = False,
) -> dict:
    """
    Sync ServiceNow articles into the local FAISS index.

    Incremental:
        Fetch articles updated since watermark.

    Full:
        Fetch every article.

    Failed articles remain eligible for retry.
    """
    db = connect()

    snow = Snow()

    row = db.execute(
        """
        SELECT value
        FROM meta
        WHERE key='watermark'
        """
    ).fetchone()

    since = (
        None
        if full or not row
        else row[0]
    )

    run_id = db.execute(
        "INSERT INTO runs(started) VALUES(?)",
        (now(),),
    ).lastrowid

    db.commit()

    counters = {
        "fetched": 0,
        "upserted": 0,
        "skipped": 0,
        "deleted": 0,
        "failed": 0,
    }

    max_success = since
    min_failure = None

    for article in snow.changed_articles(since):
        counters["fetched"] += 1

        article_id = article["article_id"]
        updated_on = article["updated_on"]

        try:
            old = db.execute(
                """
                SELECT content_hash, n_chunks
                FROM articles
                WHERE article_id=?
                """,
                (article_id,),
            ).fetchone()

            # Remove retired, unpublished or expired article.
            if not is_live(article):
                if old and old[1]:
                    delete_article(article_id)

                    counters["deleted"] += 1

                chunk_count = 0
                content_hash = ""

            else:
                text = normalize_html(
                    article.get("html", "")
                )

                meta = metadata(article)

                content_hash = hashlib.sha256(
                    (
                        text
                        + repr(
                            sorted(meta.items())
                        )
                    ).encode("utf-8")
                ).hexdigest()

                # Avoid embedding unchanged content.
                if (
                    old
                    and old[0] == content_hash
                    and old[1]
                ):
                    counters["skipped"] += 1

                    chunk_count = old[1]

                else:
                    chunks = chunk_text(
                        article,
                        text,
                    )

                    if not chunks:
                        raise ValueError(
                            "Article contains no readable text"
                        )

                    upsert_article(
                        article,
                        chunks,
                        meta,
                    )

                    counters["upserted"] += 1

                    chunk_count = len(chunks)

            db.execute(
                """
                INSERT OR REPLACE INTO articles(
                    article_id,
                    number,
                    content_hash,
                    snow_updated_on,
                    last_synced,
                    state,
                    n_chunks,
                    valid_to
                )
                VALUES(?,?,?,?,?,?,?,?)
                """,
                (
                    article_id,
                    article["number"],
                    content_hash,
                    updated_on,
                    now(),
                    article["state"],
                    chunk_count,
                    article["valid_to"],
                ),
            )

            db.commit()

            max_success = max(
                max_success or "",
                updated_on,
            )

        except Exception as exc:
            log.exception(
                "Failed article %s",
                article.get("number"),
            )

            counters["failed"] += 1

            db.execute(
                """
                INSERT INTO failures(
                    run_id,
                    article_id,
                    number,
                    error,
                    at
                )
                VALUES(?,?,?,?,?)
                """,
                (
                    run_id,
                    article_id,
                    article.get("number"),
                    str(exc)[:500],
                    now(),
                ),
            )

            db.commit()

            min_failure = (
                updated_on
                if min_failure is None
                else min(
                    min_failure,
                    updated_on,
                )
            )

    counters["deleted"] += expiry_sweep(db)

    # Never advance watermark past a failed article.
    watermark = (
        max_success
        if not min_failure
        else min(
            max_success or min_failure,
            min_failure,
        )
    )

    if watermark:
        db.execute(
            """
            INSERT INTO meta(key,value)
            VALUES('watermark',?)
            ON CONFLICT(key)
            DO UPDATE SET value=excluded.value
            """,
            (watermark,),
        )

    db.execute(
        """
        UPDATE runs
        SET finished=?,
            fetched=?,
            upserted=?,
            skipped=?,
            deleted=?,
            failed=?
        WHERE id=?
        """,
        (
            now(),
            *counters.values(),
            run_id,
        ),
    )

    db.commit()

    log.info(
        "Sync completed: %s | watermark=%s",
        counters,
        watermark,
    )

    db.close()

    return counters


# ============================================================
# HEALTH MONITORING
# ============================================================

def _hours_since(timestamp: str) -> float:
    parsed = dt.datetime.strptime(
        timestamp,
        "%Y-%m-%d %H:%M:%S",
    ).replace(
        tzinfo=dt.timezone.utc
    )

    return (
        dt.datetime.now(dt.timezone.utc)
        - parsed
    ).total_seconds() / 3600


def health() -> dict:
    """Return ingestion health and operational alerts."""
    db = connect()
    alerts = []

    last_run = db.execute(
        """
        SELECT id, started, finished,
               fetched, upserted, skipped,
               deleted, failed
        FROM runs
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()

    last_success = db.execute(
        """
        SELECT finished
        FROM runs
        WHERE finished IS NOT NULL
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()

    hours = (
        _hours_since(last_success[0])
        if last_success
        else None
    )

    if hours is None:
        alerts.append(
            "No completed sync run recorded"
        )

    elif hours > MAX_HOURS_SINCE_SUCCESS:
        alerts.append(
            f"Last completed sync was {hours:.1f}h ago"
        )

    if last_run and last_run[2] is None:
        alerts.append(
            "Latest sync run did not finish"
        )

    failures = db.execute(
        """
        SELECT f.number, f.error, f.at
        FROM failures f
        LEFT JOIN articles a
          ON a.article_id=f.article_id
         AND a.last_synced>=f.at
        WHERE a.article_id IS NULL
        ORDER BY f.at DESC
        LIMIT 50
        """
    ).fetchall()

    if len(failures) > MAX_OPEN_FAILURES:
        alerts.append(
            f"{len(failures)} articles currently failing ingestion"
        )

    cutoff = (
        dt.datetime.now(dt.timezone.utc)
        - dt.timedelta(days=STALE_DAYS)
    ).strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    stale = db.execute(
        """
        SELECT number, snow_updated_on
        FROM articles
        WHERE n_chunks>0
          AND state='published'
          AND snow_updated_on<?
        ORDER BY snow_updated_on
        LIMIT 50
        """,
        (cutoff,),
    ).fetchall()

    expiring = db.execute(
        """
        SELECT number, valid_to
        FROM articles
        WHERE n_chunks>0
          AND valid_to!=''
          AND substr(valid_to,1,10)<=date('now','+30 day')
        ORDER BY valid_to
        LIMIT 50
        """
    ).fetchall()

    totals = db.execute(
        """
        SELECT COUNT(*), COALESCE(SUM(n_chunks),0)
        FROM articles
        WHERE n_chunks>0
        """
    ).fetchone()

    db.close()

    return {
        "last_run": (
            dict(
                zip(
                    (
                        "id",
                        "started",
                        "finished",
                        "fetched",
                        "upserted",
                        "skipped",
                        "deleted",
                        "failed",
                    ),
                    last_run,
                )
            )
            if last_run
            else None
        ),
        "hours_since_last_completed_run": (
            round(hours, 1)
            if hours is not None
            else None
        ),
        "indexed_articles": totals[0],
        "indexed_chunks": totals[1],
        "failing_articles": [
            dict(
                zip(
                    ("number", "error", "at"),
                    row,
                )
            )
            for row in failures
        ],
        "stale_articles": [
            dict(
                zip(
                    ("number", "snow_updated_on"),
                    row,
                )
            )
            for row in stale
        ],
        "expiring_within_30_days": [
            dict(
                zip(
                    ("number", "valid_to"),
                    row,
                )
            )
            for row in expiring
        ],
        "alerts": alerts,
    }


# ============================================================
# RECONCILIATION
# ============================================================

def reconcile(
    apply: bool = False,
) -> dict:
    """
    Find articles indexed locally but no longer live in ServiceNow.

    Dry-run by default.
    Use --apply to delete orphaned vectors.
    """
    db = connect()
    today = now()[:10]

    live_articles = Snow().table(
        "kb_knowledge",
        (
            f"workflow_state=published^valid_to>={today}"
            f"^ORworkflow_state=published^valid_toISEMPTY"
        ),
        ["sys_id"],
    )

    live_ids = {
        row["sys_id"]
        for row in live_articles
    }

    indexed = dict(
        db.execute(
            """
            SELECT article_id, number
            FROM articles
            WHERE n_chunks>0
            """
        ).fetchall()
    )

    orphans = {
        article_id: number
        for article_id, number in indexed.items()
        if article_id not in live_ids
    }

    if apply:
        for article_id in orphans:
            delete_article(article_id)

            db.execute(
                """
                UPDATE articles
                SET state='removed',
                    n_chunks=0,
                    last_synced=?
                WHERE article_id=?
                """,
                (
                    now(),
                    article_id,
                ),
            )

            db.commit()

    db.close()

    return {
        "orphans": list(orphans.values()),
        "removed": apply,
        "live_in_snow_not_indexed": (
            len(live_ids - set(indexed))
        ),
    }


# ============================================================
# TAXONOMY REPORT
# ============================================================

def taxonomy() -> None:
    """Show KB names, categories and metadata classification."""
    kb = Counter()
    categories = Counter()
    article_types = Counter()

    derived = {
        key: Counter()
        for key in (
            "region",
            "application",
            "role",
        )
    }

    for article in Snow().changed_articles(None):
        if article["state"] != "published":
            continue

        kb[article["kb_base"]] += 1
        categories[article["category"]] += 1

        article_types[
            article["article_type"] or "text"
        ] += 1

        for key, value in derive_filters(
            article
        ).items():
            derived[key][value] += 1

    reports = [
        ("KB NAMES", kb),
        ("CATEGORIES", categories),
        ("ARTICLE TYPES", article_types),
    ]

    reports.extend(
        (
            f"DERIVED {key.upper()}",
            counter,
        )
        for key, counter in derived.items()
    )

    for name, counter in reports:
        print(f"\n== {name} ==")

        for value, count in counter.most_common(40):
            print(
                f"{count:6d}  {value}"
            )


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(
        dest="cmd",
        required=True,
    )

    sync_parser = subparsers.add_parser("sync")
    sync_parser.add_argument(
        "--full",
        action="store_true",
    )

    subparsers.add_parser("health")
    subparsers.add_parser("taxonomy")

    reconcile_parser = subparsers.add_parser(
        "reconcile"
    )

    reconcile_parser.add_argument(
        "--apply",
        action="store_true",
    )

    args = parser.parse_args()

    if args.cmd == "sync":
        run_sync(args.full)

    elif args.cmd == "taxonomy":
        taxonomy()

    elif args.cmd == "reconcile":
        print(
            json.dumps(
                reconcile(args.apply),
                indent=2,
            )
        )

    elif args.cmd == "health":
        report = health()

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

        sys.exit(
            1 if report["alerts"] else 0
        )