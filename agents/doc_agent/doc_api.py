"""
agents/doc_agent/doc_api.py

FastAPI router for the Doc Agent.

    POST /api/doc/chat                -> runs one turn of the doc agent
    GET  /api/doc/download/{name}     -> downloads a generated .docx

Wire it into your app:

    from agents.doc_agent.doc_api import router as doc_router
    app.include_router(doc_router)
"""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agents.doc_agent.doc_compose import make_compose
from agents.doc_agent.doc_main import handle
from agents.doc_agent.doc_placement import make_place_images
from agents.doc_agent.doc_render import make_render
from agents.doc_agent.doc_session import JsonFileStore
from agents.doc_agent.llm_groq import groq_structured

OUTPUT_ROOT = Path("outputs")

router = APIRouter(prefix="/api/doc", tags=["doc-agent"])

_store = JsonFileStore("sessions")                 # swap for Redis before real load
_place_images = make_place_images(groq_structured)
_compose = make_compose(groq_structured)
_render = make_render(str(OUTPUT_ROOT))

# One request at a time per conversation, so two quick messages cannot overwrite each other's session.
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


def _lock_for(conv_id: str) -> threading.Lock:
    with _guard:
        return _locks.setdefault(conv_id, threading.Lock())


class ChatIn(BaseModel):
    conv_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")   # also keeps it safe as a folder name
    message: str = ""
    answers: dict[str, str] | None = None                    # answers to earlier questions, keyed by field


@router.post("/chat")
def chat(body: ChatIn) -> dict:
    with _lock_for(body.conv_id):
        resp = handle(
            body.conv_id, body.message, body.answers,
            llm=groq_structured, store=_store,
            place_images=_place_images, compose=_compose, render=_render,
        )
    out = resp.model_dump()
    if resp.file_ref:
        out["download_url"] = f"/api/doc/download/{Path(resp.file_ref).name}"
    return out


@router.get("/download/{name}")
def download(name: str) -> FileResponse:
    path = OUTPUT_ROOT / name
    if Path(name).name != name or not path.is_file():      # blocks ../ tricks
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        path, filename=name,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )