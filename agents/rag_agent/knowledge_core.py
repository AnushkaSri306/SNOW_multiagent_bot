import json
import logging
import os
import re
import sqlite3
import tempfile
from pathlib import Path

import faiss
import numpy as np
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from fastembed import TextEmbedding

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_DIM = 384
KB_TABLE = os.getenv("SNOW_KB_TABLE", "kb_knowledge")
DEFAULTS = {"region": "global", "application": "general", "role": "all"}

# Local files; no Qdrant server or cloud account required.
def _project_path(env_name, default_name):
    value = Path(os.getenv(env_name, default_name))
    return value if value.is_absolute() else PROJECT_ROOT / value

STATE_DB_PATH = _project_path("KB_STATE_DB", "kb_state.db")
FAISS_INDEX_PATH = _project_path("FAISS_INDEX_PATH", "faiss_kb.index")

log = logging.getLogger(__name__)


def _flat(value):
    """Reference fields come back as {"link":..., "value":...}; keep only the value."""
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def _disp(value):
    """Display value of a field fetched with sysparm_display_value=all."""
    if isinstance(value, dict):
        return value.get("display_value") or value.get("value") or ""
    return value if value is not None else ""


def _raw(value):
    """Raw value of a field fetched with sysparm_display_value=all."""
    if isinstance(value, dict):
        return value.get("value") or ""
    return value if value is not None else ""


class Snow:
    def __init__(self):
        self.base_url = os.getenv("SNOW_URL", "").rstrip("/")
        self.username = os.getenv("SNOW_USER", "")
        self.password = os.getenv("SNOW_PSW", "")
        missing = [k for k, v in {
            "SNOW_URL": self.base_url,
            "SNOW_USER": self.username,
            "SNOW_PSW": self.password,
        }.items() if not v]
        if missing:
            raise RuntimeError(f"Missing environment variables: {missing}")
        self.session = requests.Session()
        self.session.auth = (self.username, self.password)
        self.session.headers.update({"Accept": "application/json"})
        retry = Retry(total=4, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.mount("http://", HTTPAdapter(max_retries=retry))
        self.timeout = 30

    def table(self, table_name, query=None, fields=None, limit=None,
              display_value="false", page_size=500, max_rows=200_000):
        """Fetch ALL matching rows (paginated). `limit` caps the total rows if given.

        display_value="false": reference fields are flattened to plain sys_id strings.
        display_value="all":   every field is {"value","display_value"}; caller unwraps.
        """
        query = query or ""
        if "ORDERBY" not in query:  # stable order is required for offset pagination
            query = f"{query}^ORDERBYsys_id" if query else "ORDERBYsys_id"
        cap = min(limit, max_rows) if limit else max_rows
        rows, offset = [], 0
        while len(rows) < cap:
            size = min(page_size, cap - len(rows))
            params = {"sysparm_limit": size, "sysparm_offset": offset,
                      "sysparm_display_value": display_value, "sysparm_query": query}
            if fields:
                params["sysparm_fields"] = ",".join(fields)
            response = self.session.get(
                f"{self.base_url}/api/now/table/{table_name}",
                params=params, timeout=self.timeout,
            )
            response.raise_for_status()
            page = response.json().get("result", [])
            if display_value == "false":
                page = [{k: _flat(v) for k, v in r.items()} for r in page]
            rows.extend(page)
            if len(page) < size:
                break
            offset += size
        return rows

    def changed_articles(self, since=None):
        """Full run (since=None): published articles only.
        Incremental run: ALL workflow states updated since the watermark, so articles that were
        retired/unpublished after being indexed are seen and removed from the index."""
        if since:
            query = f"sys_updated_on>={since}^ORDERBYsys_updated_on^ORDERBYsys_id"
        else:
            query = "workflow_state=published^ORDERBYsys_updated_on^ORDERBYsys_id"
        fields = [
            "sys_id", "number", "short_description", "text",
            "kb_knowledge_base", "kb_category", "workflow_state",
            "valid_to", "sys_updated_on", "version", "article_type",
        ]
        # "all" gives display names for kb_knowledge_base / kb_category (the default does not).
        records = self.table(KB_TABLE, query=query, fields=fields,
                             display_value="all", page_size=200)
        articles = []
        for r in records:
            articles.append({
                "article_id": _raw(r.get("sys_id")),
                "number": _raw(r.get("number")),
                "title": _raw(r.get("short_description")),
                "html": _raw(r.get("text")),
                "kb_base_id": _raw(r.get("kb_knowledge_base")),
                "kb_base": _disp(r.get("kb_knowledge_base")),
                "category": _disp(r.get("kb_category")),
                "state": _raw(r.get("workflow_state")),
                "valid_to": _raw(r.get("valid_to")),
                "updated_on": _raw(r.get("sys_updated_on")),
                "version": _raw(r.get("version")),
                "article_type": _raw(r.get("article_type")),
            })
        return articles


_embedding_model = None

def _model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = TextEmbedding(model_name=DENSE_MODEL)
    return _embedding_model


def embed_docs(texts):
    vectors = np.asarray([v.tolist() for v in _model().embed(texts)], dtype="float32")
    if len(vectors):
        faiss.normalize_L2(vectors)
    return vectors


def embed_query(query):
    vector = np.asarray(next(_model().query_embed(query)).tolist(), dtype="float32").reshape(1, -1)
    faiss.normalize_L2(vector)
    return vector


def _db():
    STATE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(STATE_DB_PATH, timeout=30)
    db.execute("PRAGMA busy_timeout=30000")
    db.execute("""CREATE TABLE IF NOT EXISTS chunks (
        vector_id INTEGER PRIMARY KEY,
        article_id TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        text TEXT NOT NULL,
        metadata TEXT NOT NULL
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_article ON chunks(article_id)")
    return db


def load_index():
    if FAISS_INDEX_PATH.exists():
        return faiss.read_index(str(FAISS_INDEX_PATH))
    return faiss.IndexIDMap2(faiss.IndexFlatIP(DENSE_DIM))


def save_index(index):
    """Atomic write: a crash mid-write can no longer leave a corrupt index file."""
    FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(FAISS_INDEX_PATH.parent), suffix=".tmp")
    os.close(fd)
    try:
        faiss.write_index(index, tmp)
        os.replace(tmp, FAISS_INDEX_PATH)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def upsert_article(article_id, chunks, metadata):
    """Replace all indexed chunks for one article."""
    if not chunks:
        delete_article(article_id)
        return
    vectors = embed_docs(chunks)
    db = _db()
    try:
        index = load_index()
        old_ids = [r[0] for r in db.execute(
            "SELECT vector_id FROM chunks WHERE article_id=?", (article_id,)
        ).fetchall()]
        if old_ids:
            index.remove_ids(np.asarray(old_ids, dtype="int64"))
            db.execute("DELETE FROM chunks WHERE article_id=?", (article_id,))
        faiss_max = int(faiss.vector_to_array(index.id_map).max()) if index.ntotal else 0
        next_id = max(
            db.execute("SELECT COALESCE(MAX(vector_id), 0) FROM chunks").fetchone()[0],
            faiss_max,
        ) + 1  # never reuse an id that is still in either store
        ids = np.arange(next_id, next_id + len(chunks), dtype="int64")
        meta_json = json.dumps(metadata, ensure_ascii=False)
        db.executemany(
            "INSERT INTO chunks(vector_id, article_id, chunk_index, text, metadata) VALUES(?,?,?,?,?)",
            [(int(ids[i]), article_id, i, chunks[i], meta_json) for i in range(len(chunks))],
        )
        index.add_with_ids(vectors, ids)
        save_index(index)      # index first ...
        db.commit()            # ... then SQLite, so a failed save rolls both back
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def delete_article(article_id):
    db = _db()
    try:
        ids = [r[0] for r in db.execute(
            "SELECT vector_id FROM chunks WHERE article_id=?", (article_id,)
        ).fetchall()]
        if ids:
            index = load_index()
            if index.ntotal:
                index.remove_ids(np.asarray(ids, dtype="int64"))
                save_index(index)
            db.execute("DELETE FROM chunks WHERE article_id=?", (article_id,))
            db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def search_vectors(query, limit=300):
    """Return nearest chunks with their SQLite metadata."""
    index = load_index()
    if not index.ntotal:
        return []
    vector = embed_query(query)
    scores, ids = index.search(vector, min(limit, index.ntotal))
    found_ids = [int(i) for i in ids[0] if i >= 0]
    if not found_ids:
        return []
    db = _db()
    try:
        placeholders = ",".join("?" for _ in found_ids)
        rows = db.execute(
            f"SELECT vector_id, article_id, chunk_index, text, metadata FROM chunks WHERE vector_id IN ({placeholders})",
            found_ids,
        ).fetchall()
    finally:
        db.close()
    by_id = {r[0]: r for r in rows}
    results = []
    for vector_id, score in zip(ids[0], scores[0]):
        row = by_id.get(int(vector_id))
        if row:
            results.append({
                **json.loads(row[4]),
                "article_id": row[1], "chunk_index": row[2],
                "text": row[3], "score": float(score),
            })
    return results


def _has_word(source, words):
    return any(re.search(rf"\b{re.escape(w)}\b", source) for w in words)


def derive_filters(article):
    """Simple metadata defaults; override these rules when the client has taxonomy fields.
    Uses whole-word matches on tag-stripped text ('sap' no longer matches 'disappear')."""
    html = re.sub(r"<[^>]+>", " ", str(article.get("html", "")))
    source = " ".join([str(article.get("title", "")), str(article.get("category", "")), html]).lower()
    region = "global"
    for key, words in {
        "emea": ("emea", "europe", "middle east", "africa"),
        "apac": ("apac", "asia", "pacific"),
        "amer": ("amer", "americas", "north america", "latam"),
    }.items():
        if _has_word(source, words):
            region = key
            break
    application = "general"
    for key, words in {"tririga": ("tririga",), "servicenow": ("servicenow", "service now"), "sap": ("sap",)}.items():
        if _has_word(source, words):
            application = key
            break
    role = "all"
    for key, words in {"admin": ("admin", "administrator"), "agent": ("agent", "support"), "end_user": ("end user", "employee")}.items():
        if _has_word(source, words):
            role = key
            break
    return {"region": region, "application": application, "role": role}
