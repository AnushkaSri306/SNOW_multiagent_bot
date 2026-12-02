
"""
agents/doc_agent/doc_validation.py

Deterministic input-quality validation.
Runs before find_missing() and Stage 2 composition.

Responsibilities:
- Reject placeholder answers for mandatory fields.
- Reject generic system/application names.
- Normalize "nothing" prerequisites.
- Remove invalid optional values.
- Remove unusable steps.
- Preserve exact values without modification.
"""

from __future__ import annotations

import re
from typing import Any


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

PLACEHOLDERS = {
    "",
    "nothing",
    "none",
    "nil",
    "no",
    "na",
    "n a",
    "not applicable",
    "no idea",
    "idk",
    "dont know",
    "don't know",
    "not sure",
    "unknown",
    "tbd",
    "test",
    "testing",
    "asdf",
    "xxx",
    "null",
    "dummy",
}

GENERIC_SYSTEMS = {
    "system",
    "the system",
    "a system",
    "my system",
    "our system",
    "sys",
    "app",
    "the app",
    "application",
    "an application",
    "tool",
    "software",
    "computer",
    "pc",
    "it",
}

NARRATIVE_FIELDS = (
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

MIN_TITLE = 5
MIN_NARRATIVE = 8
MIN_STEP = 4

NO_PREREQUISITES = "No special prerequisites."


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Normalize text for comparison only. Never modify original facts."""
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^a-z0-9' ]+", " ", text.lower()),
    ).strip()


def is_placeholder(text: str) -> bool:
    if not isinstance(text, str):
        return True

    return normalize_text(text) in PLACEHOLDERS


def clean_list(items: list[str]) -> list[str]:
    """Remove placeholder entries from a list of strings."""
    if not isinstance(items, list):
        return []

    return [
        item
        for item in items
        if isinstance(item, str) and not is_placeholder(item)
    ]


def is_valid_step(step: dict[str, Any]) -> bool:
    """Check whether a step contains usable action text."""
    if not isinstance(step, dict):
        return False

    text = step.get("text")

    if not isinstance(text, str):
        return False

    if is_placeholder(text):
        return False

    return len(text.strip()) >= MIN_STEP


# ---------------------------------------------------------------------
# Main validation
# ---------------------------------------------------------------------

def clean_facts(
    facts: dict[str, Any],
) -> dict[str, str]:
    """
    Clean extracted facts in place.

    Returns:
        {
            "field_name": "reason for rejection"
        }

    Required invalid fields are removed so find_missing()
    detects them and questions.py can ask again.

    Exact values are intentionally never modified.
    """

    reasons: dict[str, str] = {}

    def drop(field: str, reason: str) -> None:
        facts.pop(field, None)
        reasons[field] = reason

    # -------------------------------------------------------------
    # Title
    # -------------------------------------------------------------

    title = facts.get("title")

    if title is not None:
        if (
            not isinstance(title, str)
            or is_placeholder(title)
            or len(title.strip()) < MIN_TITLE
        ):
            drop("title", "the title is too short or unclear")

    # -------------------------------------------------------------
    # System/application
    # -------------------------------------------------------------

    system = facts.get("system")

    if system is not None:
        if (
            not isinstance(system, str)
            or is_placeholder(system)
            or normalize_text(system) in GENERIC_SYSTEMS
        ):
            drop(
                "system",
                "a specific system or application name is required",
            )

    # -------------------------------------------------------------
    # Mandatory narrative fields
    # -------------------------------------------------------------

    for field in NARRATIVE_FIELDS:
        value = facts.get(field)

        if value is None:
            continue

        if not isinstance(value, str):
            drop(field, "the answer must be meaningful text")
            continue

        if (
            is_placeholder(value)
            or len(value.strip()) < MIN_NARRATIVE
        ):
            drop(
                field,
                "the answer looks like a placeholder or is too short",
            )

    # -------------------------------------------------------------
    # Prerequisites
    # -------------------------------------------------------------
    # "nothing" is a legitimate answer for prerequisites.

    if "prerequisites" in facts:
        prerequisites = facts.get("prerequisites")

        if not isinstance(prerequisites, list):
            facts["prerequisites"] = [NO_PREREQUISITES]
        else:
            cleaned = clean_list(prerequisites)

            facts["prerequisites"] = (
                cleaned or [NO_PREREQUISITES]
            )

    # -------------------------------------------------------------
    # Symptoms
    # -------------------------------------------------------------

    if "symptoms" in facts:
        symptoms = facts.get("symptoms")

        if not isinstance(symptoms, list):
            drop("symptoms", "symptoms must be provided as a list")
        else:
            cleaned = clean_list(symptoms)

            if cleaned:
                facts["symptoms"] = cleaned
            else:
                drop("symptoms", "the symptoms look like placeholders")

    # -------------------------------------------------------------
    # Optional troubleshooting
    # -------------------------------------------------------------

    if "troubleshooting" in facts:
        troubleshooting = facts.get("troubleshooting")

        if isinstance(troubleshooting, list):
            cleaned = clean_list(troubleshooting)

            if cleaned:
                facts["troubleshooting"] = cleaned
            else:
                facts.pop("troubleshooting", None)

    # -------------------------------------------------------------
    # Steps
    # -------------------------------------------------------------

    for field in ("steps", "resolution_steps"):
        if field not in facts:
            continue

        steps = facts.get(field)

        if not isinstance(steps, list):
            drop(field, "steps must be provided as a list")
            continue

        cleaned_steps = [
            step
            for step in steps
            if is_valid_step(step)
        ]

        if cleaned_steps:
            facts[field] = cleaned_steps
        else:
            drop(field, "the steps look like placeholders")

    # -------------------------------------------------------------
    # Optional fields
    # -------------------------------------------------------------

    for field in (
        "rollback",
        "prevention",
        "related_ticket",
    ):
        value = facts.get(field)

        if isinstance(value, str) and is_placeholder(value):
            facts.pop(field, None)

    # -------------------------------------------------------------
    # Return rejection reasons
    # -------------------------------------------------------------

    return reasons
