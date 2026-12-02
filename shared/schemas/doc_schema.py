"""
shared/schemas/doc_schema.py

Schemas for the Doc Agent.

Layers
------
1. Common building blocks   : ExactValue, FactStep, ImagePlacement, ImageMeta
2. Facts (Stage 1 output)   : HowToFacts, ChangeFacts, FixFacts  (strict, required fields enforced)
3. Composed prose (Stage 2) : ComposedHowTo, ComposedChange, ComposedFix
4. Helpers                  : slot rules, missing-field detection, facts <-> type lookup

Principle: facts are structured data and are NEVER rewritten by the LLM in Stage 2.
Stage 2 produces prose keyed to fact IDs only.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel, Field, StringConstraints, ValidationError, field_validator, model_validator,
)

# --------------------------------------------------------------------------
# 1. Common building blocks
# --------------------------------------------------------------------------

DocType = Literal["how_to", "change", "fix"]

# Required text: must contain something other than whitespace.
# Do NOT use this on ExactValue.value (must stay verbatim, stripping would change it).
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

SCREENSHOTS_SLOT = "screenshots"  # fallback section at the end of every document

# Sections an image can target in "change" docs (steps are not used there).
CHANGE_SLOTS = ("before", "change_made", "after", "validation")


class ExactValue(BaseModel):
    """A value that must appear in the final document exactly as the user gave it."""

    id: str                                   # "ev1", "ev2" ...
    kind: Literal["error_message", "error_code", "ticket_id", "field_name", "value", "url", "other"]
    value: str                                # verbatim, never edited after extraction

    @field_validator("value")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("exact value cannot be blank")
        return v


class FactStep(BaseModel):
    """One action extracted from the user's casual text. `text` is the raw fact, not final prose."""

    id: str                                   # "s1", "s2" ... stable once created
    text: str
    exact_value_ids: list[str] = []           # ExactValues that belong to this step
    result: str | None = None                 # outcome of this step, only when the user stated it

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("step text cannot be blank")
        return v


class ImagePlacement(BaseModel):
    """Stage 1 proposal, validated by code. Stage 2 can never change it."""

    target_slot: str | None = None            # step id (how_to/fix) or section name (change); None = unplaced
    confidence: Literal["high", "low"] = "low"
    reason: str = ""
    locked: bool = False                      # True once validated; kept stable across follow-up rounds


class ImageMeta(BaseModel):
    id: str                                   # "img1", "img2" ...
    order: int                                # upload order, starts at 1
    description: str                          # user's short description
    file_ref: str                             # path/key in private storage
    placement: ImagePlacement = Field(default_factory=ImagePlacement)

    @field_validator("order")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("order starts at 1")
        return v


# --------------------------------------------------------------------------
# 2. Facts (Stage 1 output, strict)
# --------------------------------------------------------------------------

class BaseFacts(BaseModel):
    doc_type: DocType
    title: NonBlank
    system: NonBlank                          # ServiceNow, TRIRIGA ...
    tags: list[str] = []
    related_ticket: str | None = None         # optional
    exact_values: list[ExactValue] = []
    images: list[ImageMeta] = []
    execution_type: Literal["manual", "automated"] = "manual"   # default: a person follows the steps

    @model_validator(mode="after")
    def _unique_ids(self) -> "BaseFacts":
        ev_ids = [e.id for e in self.exact_values]
        if len(ev_ids) != len(set(ev_ids)):
            raise ValueError("duplicate exact value ids")
        img_ids = [i.id for i in self.images]
        if len(img_ids) != len(set(img_ids)):
            raise ValueError("duplicate image ids")
        return self


class HowToFacts(BaseFacts):
    doc_type: Literal["how_to"] = "how_to"
    objective: NonBlank
    prerequisites: list[NonBlank] = Field(min_length=1)
    steps: list[FactStep] = Field(min_length=1)
    expected_result: NonBlank
    troubleshooting: list[str] = []           # optional


class ChangeFacts(BaseFacts):
    doc_type: Literal["change"] = "change"
    before: NonBlank
    requirement: NonBlank
    change_made: NonBlank
    after: NonBlank
    validation: NonBlank
    rollback: str | None = None               # optional


class FixFacts(BaseFacts):
    doc_type: Literal["fix"] = "fix"
    problem: NonBlank
    symptoms: list[NonBlank] = Field(min_length=1)  # include the exact error message
    root_cause: NonBlank
    resolution_steps: list[FactStep] = Field(min_length=1)
    verification: NonBlank
    prevention: str | None = None             # optional


Facts = Annotated[Union[HowToFacts, ChangeFacts, FixFacts], Field(discriminator="doc_type")]

FACTS_MODELS: dict[str, type[BaseFacts]] = {
    "how_to": HowToFacts,
    "change": ChangeFacts,
    "fix": FixFacts,
}

# --------------------------------------------------------------------------
# 3. Composed prose (Stage 2 output)  -- prose only, keyed to fact IDs
# --------------------------------------------------------------------------

class ComposedStep(BaseModel):
    step_id: str                              # must match a FactStep.id exactly
    title: str = ""                           # short heading for the step (wording only)
    text: str                                 # improved wording of the action
    result: str | None = None                 # what the reader sees after the step, only if stated/implied


class ImageCaption(BaseModel):
    image_id: str                             # must match an ImageMeta.id
    caption: str


class ComposedBase(BaseModel):
    summary: str
    image_captions: list[ImageCaption] = []
    # Anything the model adds beyond the facts (general explanation) must go here,
    # never inside the facts. Code can show it, flag it, or drop it.
    ai_added_notes: list[str] = []


class ComposedHowTo(ComposedBase):
    objective: str
    prerequisites: list[str]
    steps: list[ComposedStep]
    expected_result: str
    troubleshooting: list[str] = []


class ComposedChange(ComposedBase):
    before: str
    requirement: str
    change_made: str
    after: str
    validation: str
    rollback: str | None = None


class ComposedFix(ComposedBase):
    problem: str
    symptoms: list[str]
    root_cause: str
    resolution_steps: list[ComposedStep]
    verification: str
    prevention: str | None = None


COMPOSED_MODELS: dict[str, type[ComposedBase]] = {
    "how_to": ComposedHowTo,
    "change": ComposedChange,
    "fix": ComposedFix,
}

# --------------------------------------------------------------------------
# 4. Helpers
# --------------------------------------------------------------------------

def steps_of(facts: BaseFacts) -> list[FactStep]:
    """Return the ordered steps for types that have them, else an empty list."""
    if isinstance(facts, HowToFacts):
        return facts.steps
    if isinstance(facts, FixFacts):
        return facts.resolution_steps
    return []


def valid_slots(facts: BaseFacts) -> set[str]:
    """Slots an image may target for this document, including the fallback section."""
    slots = {SCREENSHOTS_SLOT}
    if isinstance(facts, ChangeFacts):
        slots.update(CHANGE_SLOTS)
    else:
        slots.update(s.id for s in steps_of(facts))
    return slots


def find_missing(doc_type: str, data: dict[str, Any]) -> list[str]:
    """
    Validate a (possibly incomplete) facts dict against the strict model for `doc_type`.
    Returns dotted field paths that are missing or invalid, e.g. ["root_cause", "steps"].
    An empty list means the facts are complete.
    Paths feed the FIELD_QUESTIONS lookup in questions.py (one question per top-level field).
    """
    model = FACTS_MODELS.get(doc_type)
    if model is None:
        return ["doc_type"]
    try:
        model.model_validate({**data, "doc_type": doc_type})
    except ValidationError as exc:
        missing: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"] if p != "doc_type")
            top = loc.split(".")[0] if loc else "doc_type"
            if top not in missing:
                missing.append(top)
        return missing
    return []