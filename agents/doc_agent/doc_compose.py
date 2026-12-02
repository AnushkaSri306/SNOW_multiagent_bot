
"""
agents/doc_agent/doc_compose.py

Stage 2: convert validated facts into professional prose.

Safety:
- Never modify facts.
- Preserve step IDs and order.
- Preserve exact values.
- Reject missing or unsupported composition.
- Retry once.
- Fall back to raw facts if composition fails.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Iterator

from pydantic import ValidationError

from agents.doc_agent.doc_extraction import StructuredLLM
from shared.schemas.doc_schema import (
    COMPOSED_MODELS,
    BaseFacts,
    ComposedBase,
    ComposedStep,
    ImageCaption,
    steps_of,
)

log = logging.getLogger(__name__)

STEP_FIELDS = ("steps", "resolution_steps")
META_FIELDS = {"summary", "image_captions", "ai_added_notes"}


# ---------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------

SYSTEM_PROMPT = """
You convert validated IT documentation facts into clear professional prose.

STRICT RULES:

1. Reword only. Never add facts, assumptions, names, numbers, or actions.
2. Never remove any mandatory information.
3. Preserve the order and meaning of every action.
4. Every exact_value must appear CHARACTER FOR CHARACTER.
5. Return exactly one composed step for every fact step.
6. Keep step_id unchanged.
7. Step title: concise action heading.
8. Step text: clear instruction based ONLY on the fact.
9. Step result: use the supplied result. If no result exists, return null
   unless the result is directly and unambiguously implied.
10. Optional fields absent from facts must remain empty or null.
11. Image captions must be based only on image descriptions.
12. Summary must be one concise purpose sentence based on facts.
13. Any unsupported explanation must NOT be added.
14. Do not invent prerequisites, expected results, causes, or verification.
15. Return only the requested structured output.
"""


# ---------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------

def _texts(obj: Any) -> Iterator[str]:
    """Yield all strings except ai_added_notes."""

    if isinstance(obj, str):
        yield obj

    elif isinstance(obj, dict):
        for key, value in obj.items():
            if key != "ai_added_notes":
                yield from _texts(value)

    elif isinstance(obj, list):
        for value in obj:
            yield from _texts(value)


def _all_composed_text(composed: ComposedBase) -> str:
    return "\n".join(_texts(composed.model_dump()))


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _contains_fact(fact: str, composed_text: str) -> bool:
    """
    Conservative fact-presence check.

    Exact values are checked separately character-for-character.
    """

    fact = _normalize(fact)

    if not fact:
        return True

    return fact in _normalize(composed_text)


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_composed(
    facts: BaseFacts,
    composed: ComposedBase,
) -> list[str]:
    """
    Validate LLM composition against source facts.

    Returns a list of problems.
    Empty list means composition passed.
    """

    problems: list[str] = []

    composed_text = _all_composed_text(composed)

    # -------------------------------------------------------------
    # Step coverage and ordering
    # -------------------------------------------------------------

    expected_steps = steps_of(facts)

    if expected_steps:

        field = next(
            (
                name
                for name in STEP_FIELDS
                if hasattr(composed, name)
            ),
            None,
        )

        actual_steps = (
            getattr(composed, field)
            if field
            else []
        )

        expected_ids = [step.id for step in expected_steps]
        actual_ids = [step.step_id for step in actual_steps]

        if expected_ids != actual_ids:
            problems.append(
                f"Step IDs/order mismatch. Expected {expected_ids}, "
                f"received {actual_ids}."
            )

        for step in actual_steps:
            if not step.text.strip():
                problems.append(
                    f"Step {step.step_id} has empty instruction text."
                )

    # -------------------------------------------------------------
    # Image IDs
    # -------------------------------------------------------------

    valid_image_ids = {
        image.id for image in facts.images
    }

    caption_ids = [
        caption.image_id
        for caption in composed.image_captions
    ]

    unknown_ids = [
        image_id
        for image_id in caption_ids
        if image_id not in valid_image_ids
    ]

    if unknown_ids:
        problems.append(
            f"Unknown image IDs: {unknown_ids}"
        )

    # Duplicate captions
    if len(caption_ids) != len(set(caption_ids)):
        problems.append("Duplicate image captions detected.")

    # -------------------------------------------------------------
    # Exact values
    # -------------------------------------------------------------

    for exact_value in facts.exact_values:

        if exact_value.value not in composed_text:
            problems.append(
                f"Exact value {exact_value.id} missing or altered: "
                f"{exact_value.value!r}"
            )

    # -------------------------------------------------------------
    # Source fact preservation
    # -------------------------------------------------------------
    # Check important mandatory text facts.
    # Do not check optional empty values.

    mandatory_text_fields = (
        "objective",
        "expected_result",
        "problem",
        "root_cause",
        "verification",
        "before",
        "requirement",
        "change_made",
        "after",
        "validation",
    )

    for field in mandatory_text_fields:

        value = getattr(facts, field, None)

        if not isinstance(value, str) or not value.strip():
            continue

        if not _contains_fact(value, composed_text):
            problems.append(
                f"Source fact '{field}' may be missing or altered."
            )

    # Symptoms
    for symptom in getattr(facts, "symptoms", []):

        if not _contains_fact(symptom, composed_text):
            problems.append(
                "A source symptom may be missing or altered."
            )

    # Step source text must remain represented.
    for step in expected_steps:

        if not _contains_fact(step.text, composed_text):
            problems.append(
                f"Source step {step.id} may be missing or altered."
            )

    return problems


# ---------------------------------------------------------------------
# Finalization
# ---------------------------------------------------------------------

def _finalize(
    facts: BaseFacts,
    composed: ComposedBase,
) -> ComposedBase:
    """
    Ensure every image has a caption.

    User description is the safe fallback.
    """

    existing_ids = {
        caption.image_id
        for caption in composed.image_captions
    }

    fallback_captions = [
        ImageCaption(
            image_id=image.id,
            caption=image.description,
        )
        for image in facts.images
        if image.id not in existing_ids
    ]

    if fallback_captions:
        composed.image_captions.extend(fallback_captions)

    return composed


# ---------------------------------------------------------------------
# Facts -> composed fallback
# ---------------------------------------------------------------------

def facts_to_composed(
    facts: BaseFacts,
) -> ComposedBase:
    """
    Safe fallback.

    Creates composed output directly from validated facts.
    No LLM-generated content is used.
    """

    model = COMPOSED_MODELS[facts.doc_type]

    data: dict[str, Any] = {
        "summary": facts.title,
    }

    for field in model.model_fields:

        if field in META_FIELDS:
            continue

        value = getattr(facts, field)

        if field in STEP_FIELDS:

            value = [
                ComposedStep(
                    step_id=step.id,
                    title="",
                    text=step.text,
                    result=step.result,
                )
                for step in value
            ]

        data[field] = value

    composed = model(**data)

    return _finalize(facts, composed)


# ---------------------------------------------------------------------
# User prompt
# ---------------------------------------------------------------------

def _user_prompt(
    facts: BaseFacts,
    problems: list[str],
) -> str:

    data = facts.model_dump(mode="json")

    # Storage paths must never reach the LLM.
    for image in data.get("images", []):
        image.pop("file_ref", None)

    parts = [
        "SOURCE FACTS:\n"
        + json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        )
    ]

    if problems:
        parts.append(
            "PREVIOUS OUTPUT REJECTED. Correct these issues:\n- "
            + "\n- ".join(problems)
        )

    return "\n\n".join(parts)


# ---------------------------------------------------------------------
# Compose
# ---------------------------------------------------------------------

def compose_doc(
    llm: StructuredLLM,
    facts: BaseFacts,
) -> ComposedBase:
    """
    Compose document prose.

    Two attempts maximum.
    If both fail, return raw-facts composition.
    """

    model = COMPOSED_MODELS[facts.doc_type]

    problems: list[str] = []

    for attempt in (1, 2):

        try:

            composed = llm(
                SYSTEM_PROMPT,
                _user_prompt(facts, problems),
                model,
            )

            if not isinstance(composed, model):
                composed = model.model_validate(composed)

        except (
            Exception,
            ValidationError,
        ) as exc:

            problems = [
                f"Invalid structured output: {exc}"
            ]

            log.warning(
                "Composition attempt %s failed: %s",
                attempt,
                exc,
            )

            continue

        problems = validate_composed(
            facts,
            composed,
        )

        if not problems:

            return _finalize(
                facts,
                composed,
            )

        log.warning(
            "Composition attempt %s rejected: %s",
            attempt,
            problems,
        )

    log.warning(
        "Composition failed. Falling back to source facts."
    )

    return facts_to_composed(facts)


# ---------------------------------------------------------------------
# Hook
# ---------------------------------------------------------------------

def make_compose(
    llm: StructuredLLM,
) -> Callable[[BaseFacts], ComposedBase]:
    """
    Return the one-argument compose hook used by doc_main.handle().
    """

    return lambda facts: compose_doc(llm, facts)


# ---------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------

def _selftest() -> None:

    from shared.schemas.doc_schema import (
        ComposedFix,
        FixFacts,
    )

    facts = FixFacts(
        title="Login fix",
        system="ServiceNow",
        problem="Login failure",
        symptoms=["Login fails ERR_401"],
        root_cause="Expired authentication token",
        resolution_steps=[
            {
                "id": "s1",
                "text": "Reset authentication token",
            }
        ],
        verification="Login succeeds",
        exact_values=[
            {
                "id": "ev1",
                "kind": "error_code",
                "value": "ERR_401",
            }
        ],
    )

    good = ComposedFix(
        summary="Resolve the login failure",
        problem="Login failure",
        symptoms=["Login fails ERR_401"],
        root_cause="Expired authentication token",
        resolution_steps=[
            ComposedStep(
                step_id="s1",
                title="Reset the token",
                text="Reset authentication token",
            )
        ],
        verification="Login succeeds",
    )

    assert validate_composed(facts, good) == []
    print("OK: valid composition passes")

    lost_code = good.model_copy(
        update={
            "symptoms": ["Login fails"],
        }
    )

    assert validate_composed(facts, lost_code)
    print("OK: exact value loss is caught")

    no_steps = good.model_copy(
        update={
            "resolution_steps": [],
        }
    )

    assert validate_composed(facts, no_steps)
    print("OK: missing steps are caught")

    fallback = facts_to_composed(facts)

    assert fallback.resolution_steps[0].text == (
        "Reset authentication token"
    )

    assert "ERR_401" in fallback.symptoms[0]

    print("OK: raw-facts fallback preserves source facts")

    print("\nAll doc_compose self-tests passed.")


if __name__ == "__main__":
    _selftest()
