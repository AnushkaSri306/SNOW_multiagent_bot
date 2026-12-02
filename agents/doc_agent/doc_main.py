"""
agents/doc_agent/doc_main.py

Single entry point the orchestrator calls:

    handle(conv_id, message, answers=None, *, llm, store) -> DocResponse

Statuses
--------
needs_input    : orchestrator must relay `questions` and call back with `answers` keyed by field
ready          : document produced, `file_ref` set
facts_complete : all mandatory facts present (returned while compose/render are not wired yet)
error          : unrecoverable; `error` explains

Basic self-tests live at the bottom. Run from the project root:

    python -m agents.doc_agent.doc_main
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ValidationError

from agents.doc_agent.doc_extraction import StructuredLLM, extract_facts
from agents.doc_agent.doc_session import DocSession, InMemoryStore, SessionStore
from agents.doc_agent.doc_validation import clean_facts
from agents.doc_agent.questions import Question, build_questions
from shared.schemas.doc_schema import (
    FACTS_MODELS, SCREENSHOTS_SLOT, BaseFacts, ImageMeta, ImagePlacement, find_missing,
)

log = logging.getLogger(__name__)

MAX_STUCK_ROUNDS = 3          # same fields still missing after this many rounds -> stop asking
UPLOAD_ROOT = Path("uploads")  # uploads/<conv_id>/manifest.json


class DocResponse(BaseModel):
    status: Literal["needs_input", "ready", "facts_complete", "error"]
    questions: list[Question] = []
    file_ref: str | None = None
    facts: dict[str, Any] | None = None   # only on facts_complete / for debugging
    error: str | None = None


# Hooks wired in the next steps. Signatures are the contract.
PlaceImages = Callable[[BaseFacts], BaseFacts]            # Stage 1b: validated placements
Compose = Callable[[BaseFacts], Any]                      # Stage 2: Composed* model
Render = Callable[[BaseFacts, Any], str]                  # returns file_ref


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------

def load_images(conv_id: str) -> list[ImageMeta]:
    """
    Build ImageMeta from the upload manifest.
    ASSUMPTION: manifest.json is a list of {"file", "caption", "diff_prev"} in upload order.
    Adjust the key names to match what /api/upload actually writes.
    """
    manifest = UPLOAD_ROOT / conv_id / "manifest.json"
    if not manifest.exists():
        return []
    entries = json.loads(manifest.read_text())
    return [
        ImageMeta(
            id=f"img{i}",
            order=i,
            description=e.get("caption", "") or f"image {i}",
            file_ref=str(UPLOAD_ROOT / conv_id / e["file"]),
            placement=ImagePlacement(target_slot=SCREENSHOTS_SLOT, confidence="low"),
        )
        for i, e in enumerate(entries, start=1)
    ]


def default_place_images(facts: BaseFacts) -> BaseFacts:
    """Fallback: everything under Screenshots. Replace with LLM proposal + code validation later."""
    return facts


# --------------------------------------------------------------------------
# Core flow
# --------------------------------------------------------------------------

def handle(
    conv_id: str,
    message: str = "",
    answers: dict[str, str] | None = None,
    *,
    llm: StructuredLLM,
    store: SessionStore,
    place_images: PlaceImages = default_place_images,
    compose: Compose | None = None,
    render: Render | None = None,
) -> DocResponse:
    session = store.get(conv_id) or DocSession(conv_id=conv_id)

    try:
        # ---- 1. fold the new input into facts ------------------------------
        had_type = bool(session.facts.get("doc_type"))
        text, focus = _combine_input(message, answers or {}, session)
        if not had_type and session.facts.get("doc_type") and not text.strip():
            text = session.raw_text          # type just answered: re-read the earlier description
        if text.strip():
            merged, ambiguous = extract_facts(
                llm, text, session.facts, session.raw_text, focus_fields=focus or None
            )
            session.facts = merged
            if text != session.raw_text:     # don't double the raw text on the re-read
                session.raw_text = f"{session.raw_text}\n{text}".strip()
        else:
            ambiguous = not session.facts.get("doc_type")

        # reject placeholders ("nothing", "n/a"), too-short answers, generic system names
        reasons = clean_facts(session.facts)
        doc_type = session.facts.get("doc_type")

        # ---- 2. what is still missing? -------------------------------------
        if ambiguous or doc_type not in FACTS_MODELS:
            missing: list[str] = ["doc_type"]
            questions = build_questions(None, missing)
        else:
            missing = find_missing(doc_type, session.facts)
            questions = build_questions(doc_type, missing, reasons)

        if missing:
            return _ask(session, store, missing, questions)

        # ---- 3. facts complete: strict validate, attach images -------------
        facts = FACTS_MODELS[doc_type].model_validate(
            {**session.facts, "images": [i.model_dump() for i in load_images(conv_id)]}
        )
        facts = place_images(facts)
        session.status = "facts_complete"
        session.pending_fields = []
        session.stuck_rounds = 0

        if compose is None or render is None:
            store.save(session)
            return DocResponse(status="facts_complete", facts=facts.model_dump())

        # ---- 4. compose + render -------------------------------------------
        composed = compose(facts)
        file_ref = render(facts, composed)
        session.status = "rendered"
        store.save(session)
        return DocResponse(status="ready", file_ref=file_ref)

    except ValidationError as exc:
        log.exception("doc validation failed conv=%s", conv_id)
        return DocResponse(status="error", error=f"Document data is invalid: {exc.error_count()} problem(s)")
    except Exception as exc:  # noqa: BLE001 - last-resort boundary for the orchestrator
        log.exception("doc agent failed conv=%s", conv_id)
        return DocResponse(status="error", error=str(exc))


def _combine_input(
    message: str, answers: dict[str, str], session: DocSession
) -> tuple[str, list[str]]:
    """
    Turn (free message + answers keyed by field) into one text for the extractor.
    A doc_type answer that is already a valid type is applied directly, no LLM needed.
    """
    focus: list[str] = []
    lines: list[str] = []

    dt = answers.get("doc_type")
    if dt in FACTS_MODELS:
        session.facts["doc_type"] = dt
        answers = {k: v for k, v in answers.items() if k != "doc_type"}

    for field_name, value in answers.items():
        if value and value.strip():
            focus.append(field_name)
            lines.append(f"[{field_name}] {value.strip()}")

    if message.strip():
        lines.insert(0, message.strip())
    return "\n".join(lines), focus


def _ask(
    session: DocSession, store: SessionStore, missing: list[str], questions: list[Question]
) -> DocResponse:
    # progress guard: if the same fields are still missing, count it; stop after N rounds
    if set(missing) == set(session.pending_fields):
        session.stuck_rounds += 1
    else:
        session.stuck_rounds = 0
    session.pending_fields = missing
    session.status = "collecting"
    store.save(session)

    if session.stuck_rounds >= MAX_STUCK_ROUNDS:
        return DocResponse(
            status="error",
            error=f"Still missing after {MAX_STUCK_ROUNDS} attempts: {', '.join(missing)}",
        )
    return DocResponse(status="needs_input", questions=questions)


# --------------------------------------------------------------------------
# Basic self-tests (no pytest needed):  python -m agents.doc_agent.doc_main
# --------------------------------------------------------------------------

def _selftest() -> None:
    import tempfile

    from agents.doc_agent.doc_extraction import ExtractedFacts
    from shared.schemas.doc_schema import FactStep

    global UPLOAD_ROOT

    class FakeLLM:
        """One result -> returned every call. Several -> returned in order."""
        def __init__(self, *results):
            self.results, self.calls = list(results), 0

        def __call__(self, system, user, schema):
            self.calls += 1
            return self.results[0] if len(self.results) == 1 else self.results.pop(0)

    def full(**over):
        d = dict(
            doc_type="fix", title="Login fix", system="ServiceNow",
            problem="Users cannot log in", symptoms=["Login fails with ERR_401"],
            root_cause="Expired token",
            resolution_steps=[FactStep(id="s1", text="Reset the token")],
            verification="Login works again",
        )
        d.update(over)
        return ExtractedFacts(**d)

    with tempfile.TemporaryDirectory() as tmp:
        UPLOAD_ROOT = Path(tmp)

        # 1. unclear type -> only the type question
        r = handle("t1", "something happened", llm=FakeLLM(ExtractedFacts(doc_type_ambiguous=True)),
                   store=InMemoryStore())
        assert r.status == "needs_input" and [q.field for q in r.questions] == ["doc_type"], r
        print("ok 1: ambiguous type asks only the type question")

        # 2. missing field -> asked -> answered -> complete
        store = InMemoryStore()
        r = handle("t2", "Login broke", llm=FakeLLM(full(root_cause=None)), store=store)
        assert r.status == "needs_input" and [q.field for q in r.questions] == ["root_cause"], r
        r = handle("t2", answers={"root_cause": "Expired token"},
                   llm=FakeLLM(ExtractedFacts(root_cause="Expired token")), store=store)
        assert r.status == "facts_complete" and r.facts["root_cause"] == "Expired token", r
        print("ok 2: missing field asked, answer completes the facts")

        # 3. complete in one go, with compose/render hooks -> ready
        r = handle("t3", "full description", llm=FakeLLM(full()), store=InMemoryStore(),
                   compose=lambda f: "composed", render=lambda f, c: "out/doc.docx")
        assert r.status == "ready" and r.file_ref == "out/doc.docx", r
        print("ok 3: complete facts + hooks give ready")

        # 4. type asked first -> original description is NOT lost
        store = InMemoryStore()
        llm = FakeLLM(ExtractedFacts(doc_type_ambiguous=True), full())
        handle("t4", "Login failed with ERR_401, I reset the token", llm=llm, store=store)
        r = handle("t4", answers={"doc_type": "fix"}, llm=llm, store=store)
        assert r.status == "facts_complete", r
        print("ok 4: description kept after the type answer")

        # 5. same fields missing again and again -> stops with error
        store, llm = InMemoryStore(), FakeLLM(ExtractedFacts())
        statuses = [handle("t5", "hello", llm=llm, store=store).status for _ in range(5)]
        assert statuses[0] == "needs_input" and "error" in statuses, statuses
        print("ok 5: stuck loop ends in error")

        # 6. LLM crash -> error response, no exception
        def boom(*a):
            raise RuntimeError("llm down")
        r = handle("t6", "msg", llm=boom, store=InMemoryStore())
        assert r.status == "error" and "llm down" in r.error, r
        print("ok 6: llm exception becomes error response")

        # 7. images come from manifest.json
        d = UPLOAD_ROOT / "t7"
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps([{"file": "a.png", "caption": "login page"}]))
        r = handle("t7", "desc", llm=FakeLLM(full()), store=InMemoryStore())
        assert [i["id"] for i in r.facts["images"]] == ["img1"], r
        print("ok 7: images loaded from manifest")

        # 8. blank required text counts as missing
        bad = {"title": "T", "system": "S", "before": "", "requirement": "r",
               "change_made": "c", "after": "a", "validation": "v"}
        assert find_missing("change", bad) == ["before"], find_missing("change", bad)
        print("ok 8: blank required field is treated as missing")

        # 9. invented exact value is dropped and no step keeps a dead reference
        from agents.doc_agent.doc_extraction import extract_facts as _extract
        llm = FakeLLM(full(
            exact_values=[{"id": "ev1", "kind": "error_code", "value": "ERR_999"}],
            resolution_steps=[FactStep(id="s1", text="Reset", exact_value_ids=["ev1"])],
        ))
        merged, _ = _extract(llm, "I reset the token", {}, "")
        assert merged["exact_values"] == [] and merged["resolution_steps"][0]["exact_value_ids"] == [], merged
        print("ok 9: invented exact value dropped, no dangling ids")

        # 10. placeholder answer ("nothing") is rejected and asked again, with the reason
        r = handle("t10", "msg", llm=FakeLLM(full(root_cause="nothing")), store=InMemoryStore())
        assert r.status == "needs_input" and [q.field for q in r.questions] == ["root_cause"], r
        assert r.questions[0].question.startswith("I couldn't use"), r.questions[0].question
        print("ok 10: placeholder answer rejected and re-asked with a reason")

        # 11. "nothing" as prerequisites means "no prerequisites", not an error
        howto = ExtractedFacts(
            doc_type="how_to", title="Create a new folder", system="Windows File Explorer",
            objective="Create a new folder", prerequisites=["nothing"],
            steps=[FactStep(id="s1", text="Go to the target location"),
                   FactStep(id="s2", text="Right-click and choose New, then Folder")],
            expected_result="The new folder is visible",
        )
        r = handle("t11", "msg", llm=FakeLLM(howto), store=InMemoryStore())
        assert r.status == "facts_complete" and r.facts["prerequisites"] == ["No special prerequisites."], r
        print("ok 11: 'nothing' prerequisites become 'No special prerequisites.'")

        # 12. generic system name is rejected
        r = handle("t12", "msg", llm=FakeLLM(full(system="system")), store=InMemoryStore())
        assert [q.field for q in r.questions] == ["system"], r
        print("ok 12: generic system name rejected")

    print("\nall doc_main self-tests passed")


if __name__ == "__main__":
    _selftest()