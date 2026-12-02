
"""
agents/doc_agent/doc_extraction.py

Stage 1: Extract structured facts from casual user text.

The LLM extracts facts.
Code handles merging, IDs, exact-value preservation,
and safe post-processing.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from pydantic import BaseModel, field_validator

from shared.schemas.doc_schema import (
    FACTS_MODELS,
    DocType,
    ExactValue,
    FactStep,
)


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

EXACT_KINDS = {
    "error_message",
    "error_code",
    "ticket_id",
    "field_name",
    "value",
    "url",
    "other",
}


# ---------------------------------------------------------------------
# Loose extraction models
# ---------------------------------------------------------------------

class LooseExactValue(BaseModel):
    id: str = ""
    kind: str = "other"
    value: str = ""


class ExtractedFacts(BaseModel):

    doc_type: DocType | None = None
    doc_type_ambiguous: bool = False

    @field_validator("doc_type", mode="before")
    @classmethod
    def normalize_doc_type(cls, value):

        if not isinstance(value, str):
            return value

        normalized = (
            value.strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        if normalized in ("howto", "procedure"):
            normalized = "how_to"

        return (
            normalized
            if normalized in FACTS_MODELS
            else None
        )

    # Common
    title: str | None = None
    system: str | None = None
    tags: list[str] | None = None
    related_ticket: str | None = None
    exact_values: list[LooseExactValue] | None = None
    execution_type: str | None = None

    # How-to
    objective: str | None = None
    prerequisites: list[str] | None = None
    steps: list[FactStep] | None = None
    expected_result: str | None = None
    troubleshooting: list[str] | None = None

    # Change
    before: str | None = None
    requirement: str | None = None
    change_made: str | None = None
    after: str | None = None
    validation: str | None = None
    rollback: str | None = None

    # Fix
    problem: str | None = None
    symptoms: list[str] | None = None
    root_cause: str | None = None
    resolution_steps: list[FactStep] | None = None
    verification: str | None = None
    prevention: str | None = None


StructuredLLM = Callable[
    [str, str, type[BaseModel]],
    BaseModel,
]


# ---------------------------------------------------------------------
# Extraction prompt
# ---------------------------------------------------------------------

SYSTEM_PROMPT = """
You extract facts from casual user descriptions for IT knowledge-base
documents.

DOCUMENT TYPES:
- how_to: explains how to perform a task
- change: describes a modification and its before/after state
- fix: documents a problem and its resolution

RULES:

1. Extract only facts supported by the user message or EXISTING FACTS.
   Never invent system names, permissions, causes, results or steps.

2. Lightly improve grammar without changing meaning.

3. CLASSIFICATION:
   If the user explains how to perform a task, classify as how_to.
   If they describe a configuration/behavior change, classify as change.
   If they describe an issue and its resolution, classify as fix.
   Do not ask the user to choose a document template.

4. TITLE:
   Create a concise title from the task or issue described.
   Example: "how to create a new folder" ->
   "Creating a New Folder".
   Do not ask for a title when it can be derived.

5. OBJECTIVE:
   Derive the objective directly from the task.
   Example: "how to create a new folder" ->
   "Create a new folder".
   Do not add purpose or benefits not stated.

6. STEPS:
   Extract user actions as ordered steps.
   One meaningful action per step.
   Do not make outcomes into separate actions.
   Assign IDs s1, s2, s3...
   Preserve existing IDs for unchanged steps.

7. RESULTS:
   Put an explicitly stated outcome into the relevant step result
   and/or expected_result, after, or verification.
   Do not invent an outcome.
   A result may be derived only when it is unambiguously implied
   by the user's described action.

8. PREREQUISITES:
   Do not invent prerequisites.
   "Nothing", "none", or "no prerequisites" means ["None"].

9. EXACT VALUES:
   Capture error messages, error codes, ticket IDs, URLs,
   and technical identifiers only.
   Copy them character-for-character.
   Do not classify ordinary menu actions, button labels,
   or generic words as exact values.

10. FOLLOW-UP:
    If FOCUS FIELDS are provided, extract the answer into those fields.
    Do not change unrelated fields.
    Existing facts must remain unchanged unless the user clearly
    corrects or replaces them.

11. PLACEHOLDERS:
    "nothing", "none", "n/a", "idk", "-", etc. are not content,
    except for prerequisites.

12. EXECUTION TYPE:
    Use automated only if the user explicitly describes a script,
    scheduled job, or automation.
    Otherwise use manual.

13. Return structured output only.
"""


# ---------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------

def _build_user_prompt(
    message: str,
    existing: dict[str, Any],
    focus_fields: list[str] | None,
) -> str:

    parts = [
        "EXISTING FACTS:\n"
        + str(existing or {})
    ]

    if focus_fields:
        parts.append(
            "FOCUS FIELDS:\n"
            + ", ".join(focus_fields)
        )

    parts.append(
        "USER MESSAGE:\n"
        + message
    )

    return "\n\n".join(parts)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _is_blank(value: Any) -> bool:

    if value is None:
        return True

    if isinstance(value, str):
        return not value.strip()

    if isinstance(value, list):
        return len(value) == 0

    return False


def _clean_list(
    items: list[str] | None,
) -> list[str] | None:

    if items is None:
        return None

    cleaned = [
        item.strip()
        for item in items
        if isinstance(item, str)
        and item.strip()
    ]

    return cleaned or None


def _verify_exact_values(
    exact_values: list[LooseExactValue] | None,
    raw_text: str,
) -> list[ExactValue]:

    output: list[ExactValue] = []

    for value in exact_values or []:

        if not value.value.strip():
            continue

        # Must occur literally in user-provided text.
        if value.value not in raw_text:
            continue

        output.append(
            ExactValue(
                id=value.id or "ev0",
                kind=(
                    value.kind
                    if value.kind in EXACT_KINDS
                    else "other"
                ),
                value=value.value,
            )
        )

    return output


# ---------------------------------------------------------------------
# Stable step IDs
# ---------------------------------------------------------------------

def _merge_steps(
    existing: list[dict],
    incoming: list[FactStep],
) -> list[dict]:

    """
    Preserve existing IDs for unchanged steps.
    Assign fresh IDs to new steps.
    """

    existing_by_text = {
        step["text"].strip().lower(): step["id"]
        for step in existing
    }

    used_ids = {
        step["id"]
        for step in existing
    }

    output: list[dict] = []

    for step in incoming:

        normalized_text = step.text.strip().lower()

        if normalized_text in existing_by_text:
            step_id = existing_by_text[normalized_text]
        else:
            step_id = step.id

        existing_output_ids = {
            item["id"]
            for item in output
        }

        if step_id in existing_output_ids:

            number = 1

            while (
                f"s{number}" in used_ids
                or f"s{number}" in existing_output_ids
            ):
                number += 1

            step_id = f"s{number}"

        output.append(
            {
                "id": step_id,
                "text": step.text,
                "exact_value_ids": list(
                    step.exact_value_ids
                ),
                "result": step.result,
            }
        )

    return output


# ---------------------------------------------------------------------
# Exact-value merging
# ---------------------------------------------------------------------

def _merge_exact_values(
    existing: list[dict],
    incoming: list[ExactValue],
) -> list[dict]:

    output = list(existing)

    known_values = {
        item["value"]
        for item in output
    }

    used_ids = {
        item["id"]
        for item in output
    }

    number = 1

    for exact_value in incoming:

        if exact_value.value in known_values:
            continue

        exact_id = exact_value.id

        while exact_id in used_ids:

            number += 1
            exact_id = f"ev{number}"

        output.append(
            {
                "id": exact_id,
                "kind": exact_value.kind,
                "value": exact_value.value,
            }
        )

        used_ids.add(exact_id)
        known_values.add(exact_value.value)

    return output


# ---------------------------------------------------------------------
# Safe derivation
# ---------------------------------------------------------------------

def _derive_how_to_fields(
    merged: dict[str, Any],
    raw_message: str,
) -> None:

    """
    Conservative code-level derivation for simple how-to requests.

    Only derives title/objective when the task is clearly stated.
    """

    if merged.get("doc_type") != "how_to":
        return

    text = raw_message.strip()

    # Derive title from a clear "how to..." request.
    if not merged.get("title"):

        match = re.search(
            r"\bhow\s+to\s+(.+?)(?:[?.!]|$)",
            text,
            flags=re.IGNORECASE,
        )

        if match:

            task = match.group(1).strip()

            if task:
                merged["title"] = (
                    " ".join(
                        word.capitalize()
                        for word in task.split()
                    )
                )

    # Derive objective only from a clear task statement.
    if not merged.get("objective"):

        title = merged.get("title")

        if title:
            merged["objective"] = (
                f"To {title[0].lower() + title[1:]}"
            )


# ---------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------

def extract_facts(
    llm: StructuredLLM,
    message: str,
    existing: dict[str, Any],
    raw_text_so_far: str,
    focus_fields: list[str] | None = None,
) -> tuple[dict[str, Any], bool]:

    """
    Extract facts from one user message.

    Returns:
        (merged_facts, doc_type_ambiguous)
    """

    result: ExtractedFacts = llm(
        SYSTEM_PROMPT,
        _build_user_prompt(
            message,
            existing,
            focus_fields,
        ),
        ExtractedFacts,
    )  # type: ignore[assignment]

    merged = dict(existing)

    raw_all = (
        f"{raw_text_so_far}\n{message}"
    )

    # -------------------------------------------------------------
    # Document type
    # -------------------------------------------------------------

    if (
        not merged.get("doc_type")
        and result.doc_type
    ):
        merged["doc_type"] = result.doc_type

    doc_type = merged.get("doc_type")

    allowed_fields = (
        set(
            FACTS_MODELS[doc_type].model_fields
        )
        if doc_type in FACTS_MODELS
        else set()
    )

    common_fields = {
        "title",
        "system",
        "tags",
        "related_ticket",
        "exact_values",
    }

    result_data = result.model_dump(
        exclude={
            "doc_type",
            "doc_type_ambiguous",
        }
    )

    # -------------------------------------------------------------
    # Merge extracted fields
    # -------------------------------------------------------------

    for field, value in result_data.items():

        if (
            field not in allowed_fields
            and field not in common_fields
        ):
            continue

        # Do not overwrite existing data with blank answers.
        if _is_blank(value):
            continue

        if field == "exact_values":

            verified = _verify_exact_values(
                result.exact_values,
                raw_all,
            )

            merged["exact_values"] = (
                _merge_exact_values(
                    merged.get("exact_values", []),
                    verified,
                )
            )

        elif field in (
            "steps",
            "resolution_steps",
        ):

            merged[field] = _merge_steps(
                merged.get(field, []),
                getattr(result, field),
            )

        elif field == "execution_type":

            execution_type = (
                str(value)
                .strip()
                .lower()
            )

            if execution_type in (
                "manual",
                "automated",
            ):
                merged[field] = execution_type

        elif isinstance(value, list):

            cleaned = _clean_list(value)

            if cleaned:
                merged[field] = cleaned

        elif isinstance(value, str):

            merged[field] = value.strip()

        else:
            merged[field] = value

    # -------------------------------------------------------------
    # Safe derived fields
    # -------------------------------------------------------------

    _derive_how_to_fields(
        merged,
        message,
    )

    # -------------------------------------------------------------
    # Remove references to nonexistent exact values
    # -------------------------------------------------------------

    known_exact_ids = {
        item["id"]
        for item in merged.get(
            "exact_values",
            [],
        )
    }

    for field in (
        "steps",
        "resolution_steps",
    ):

        for step in merged.get(field, []):

            step["exact_value_ids"] = [
                exact_id
                for exact_id in step.get(
                    "exact_value_ids",
                    [],
                )
                if exact_id in known_exact_ids
            ]

    # -------------------------------------------------------------
    # Ambiguity
    # -------------------------------------------------------------

    ambiguous = (
        result.doc_type_ambiguous
        and not merged.get("doc_type")
    )

    return merged, ambiguous
