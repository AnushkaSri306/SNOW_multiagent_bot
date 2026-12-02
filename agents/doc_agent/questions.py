
"""
agents/doc_agent/questions.py

Deterministic missing-information questions.

Responsibilities:
- Ask only for missing mandatory information.
- Ask document type only when classification is unresolved.
- Keep questions simple and user-friendly.
- Explain why a previous answer was rejected.
- Keep schema/question mappings synchronized.
"""

from __future__ import annotations

from pydantic import BaseModel

from shared.schemas.doc_schema import FACTS_MODELS


# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------

class Question(BaseModel):
    field: str
    question: str


# ---------------------------------------------------------------------
# Document type clarification
# ---------------------------------------------------------------------

TYPE_QUESTION = Question(
    field="doc_type",
    question=(
        "Are you explaining how to perform a task, describing a change "
        "that was made, or documenting an issue and its fix?"
    ),
)


# ---------------------------------------------------------------------
# Common questions
# ---------------------------------------------------------------------

COMMON_QUESTIONS: dict[str, str] = {
    "title": (
        "What should we call this document? "
        "A short descriptive title is enough."
    ),
    "system": (
        "Which application or system is this about? "
        "For example, Windows File Explorer, ServiceNow, or TRIRIGA."
    ),
}


# ---------------------------------------------------------------------
# Questions by document type
# ---------------------------------------------------------------------

FIELD_QUESTIONS: dict[str, dict[str, str]] = {

    # -------------------------------------------------------------
    # How-to
    # -------------------------------------------------------------

    "how_to": {
        "objective": (
            "What are you trying to accomplish with these steps?"
        ),
        "prerequisites": (
            "Is anything needed before starting, such as access "
            "or permissions? Say 'none' if nothing is required."
        ),
        "steps": (
            "Please share the steps in the order someone should follow them."
        ),
        "expected_result": (
            "What should happen after completing these steps?"
        ),
    },

    # -------------------------------------------------------------
    # Change
    # -------------------------------------------------------------

    "change": {
        "before": (
            "How did this work before the change?"
        ),
        "requirement": (
            "Why was this change needed?"
        ),
        "change_made": (
            "What exactly was changed?"
        ),
        "after": (
            "How does it work after the change?"
        ),
        "validation": (
            "How was the change tested or verified?"
        ),
    },

    # -------------------------------------------------------------
    # Fix
    # -------------------------------------------------------------

    "fix": {
        "problem": (
            "What issue needed to be fixed?"
        ),
        "symptoms": (
            "What did the user experience? "
            "Include the exact error message if available."
        ),
        "root_cause": (
            "What was causing the issue?"
        ),
        "resolution_steps": (
            "What steps were followed to resolve the issue?"
        ),
        "verification": (
            "How was the fix verified?"
        ),
    },
}


# ---------------------------------------------------------------------
# Generic fallback
# ---------------------------------------------------------------------

GENERIC_QUESTION = (
    "Could you provide a little more detail about {field}?"
)


# ---------------------------------------------------------------------
# Question generation
# ---------------------------------------------------------------------

def question_for(
    doc_type: str | None,
    field: str,
) -> Question:
    """
    Return the default question for one missing field.
    """

    if field == "doc_type":
        return TYPE_QUESTION

    text = (
        FIELD_QUESTIONS.get(doc_type or "", {}).get(field)
        or COMMON_QUESTIONS.get(field)
        or GENERIC_QUESTION.format(
            field=field.replace("_", " ")
        )
    )

    return Question(
        field=field,
        question=text,
    )


def build_questions(
    doc_type: str | None,
    missing: list[str],
    reasons: dict[str, str] | None = None,
) -> list[Question]:
    """
    Build one batched list of follow-up questions.

    If document type is unknown, ask only the type question.
    Otherwise ask for the missing fields together.
    """

    if doc_type not in FACTS_MODELS:
        return [TYPE_QUESTION]

    reasons = reasons or {}

    questions: list[Question] = []

    for field in missing:
        question = question_for(doc_type, field)

        if field in reasons:
            question = Question(
                field=field,
                question=(
                    f"The previous answer couldn't be used because "
                    f"{reasons[field]}. "
                    f"{question.question}"
                ),
            )

        questions.append(question)

    return questions


# ---------------------------------------------------------------------
# Schema-question consistency check
# ---------------------------------------------------------------------

def unmapped_required_fields() -> dict[str, list[str]]:
    """
    Return required schema fields that have no question mapping.

    Expected result:
        {}

    Run this during testing whenever schema fields change.
    """

    gaps: dict[str, list[str]] = {}

    for doc_type, model in FACTS_MODELS.items():

        known_fields = (
            set(COMMON_QUESTIONS)
            | set(FIELD_QUESTIONS.get(doc_type, {}))
        )

        missing_fields = [
            field_name
            for field_name, field_info
            in model.model_fields.items()
            if field_info.is_required()
            and field_name not in known_fields
        ]

        if missing_fields:
            gaps[doc_type] = missing_fields

    return gaps
