"""
agents/doc_agent/doc_placement.py

Stage 1b: decide which screenshot goes under which step / section.

The LLM only PROPOSES. Code validates every proposal against valid_slots();
anything invalid, unknown or unsure goes to the Screenshots section.
Placements are marked locked=True once validated.

Self-test:  python -m agents.doc_agent.doc_placement
"""

from __future__ import annotations

import json
import logging
from typing import Callable, Literal

from pydantic import BaseModel

from agents.doc_agent.doc_extraction import StructuredLLM
from shared.schemas.doc_schema import (
    CHANGE_SLOTS, SCREENSHOTS_SLOT, BaseFacts, ChangeFacts, ImagePlacement, steps_of, valid_slots,
)

log = logging.getLogger(__name__)


class ImagePick(BaseModel):
    image_id: str
    target_slot: str
    confidence: Literal["high", "low"] = "low"
    reason: str = ""


class PlacementProposal(BaseModel):
    placements: list[ImagePick] = []


SYSTEM_PROMPT = """You decide which screenshot belongs under which step or section of an IT document.

RULES
1. The user uploaded the screenshots in the order of the steps, and gave each a short description.
2. For every image return one placement: image_id, target_slot (one of the listed slots) and confidence.
3. confidence = "high" only when the description or upload order clearly matches that slot.
4. If you are not sure, use target_slot "screenshots" with confidence "low". Never guess.
5. Use only the slot names listed. Do not invent slots.
"""


def _slot_lines(facts: BaseFacts) -> list[str]:
    if isinstance(facts, ChangeFacts):
        return [f"{slot}: {getattr(facts, slot)}" for slot in CHANGE_SLOTS]
    return [f"{step.id}: {step.text}" for step in steps_of(facts)]


def _prompt(facts: BaseFacts) -> str:
    images = [{"image_id": i.id, "upload_order": i.order, "description": i.description} for i in facts.images]
    return (
        f"SLOTS (name: content):\n- " + "\n- ".join(_slot_lines(facts))
        + f"\n- {SCREENSHOTS_SLOT}: fallback when unsure"
        + f"\n\nIMAGES:\n{json.dumps(images, ensure_ascii=False, indent=2)}"
    )


def place_images(llm: StructuredLLM, facts: BaseFacts) -> BaseFacts:
    if not facts.images:
        return facts

    proposals: dict[str, ImagePick] = {}
    try:
        result = llm(SYSTEM_PROMPT, _prompt(facts), PlacementProposal)
        proposals = {p.image_id: p for p in result.placements}  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 - placement is best-effort, never blocks the document
        log.warning("image placement failed, using Screenshots for all: %s", exc)

    slots = valid_slots(facts)
    placed = []
    for img in facts.images:
        if img.placement.locked:                      # already validated in an earlier round
            placed.append(img)
            continue
        pick = proposals.get(img.id)
        if pick and pick.target_slot in slots and pick.target_slot != SCREENSHOTS_SLOT:
            placement = ImagePlacement(
                target_slot=pick.target_slot, confidence=pick.confidence,
                reason=pick.reason, locked=True,
            )
        else:
            placement = ImagePlacement(
                target_slot=SCREENSHOTS_SLOT, confidence="low",
                reason="no confident match", locked=True,
            )
        placed.append(img.model_copy(update={"placement": placement}))
    return facts.model_copy(update={"images": placed})


def make_place_images(llm: StructuredLLM) -> Callable[[BaseFacts], BaseFacts]:
    """Returns the one-argument hook that handle(..., place_images=...) expects."""
    return lambda facts: place_images(llm, facts)


# --------------------------------------------------------------------------
# Basic self-test:  python -m agents.doc_agent.doc_placement
# --------------------------------------------------------------------------

def _selftest() -> None:
    from shared.schemas.doc_schema import FixFacts

    def img(n: int) -> dict:
        return {"id": f"img{n}", "order": n, "description": f"pic {n}", "file_ref": f"f{n}.png"}

    facts = FixFacts(
        title="T", system="S", problem="p", symptoms=["x"], root_cause="c",
        resolution_steps=[{"id": "s1", "text": "a"}, {"id": "s2", "text": "b"}], verification="v",
        images=[img(1), img(2), img(3), img(4)],
    )
    proposal = PlacementProposal(placements=[
        ImagePick(image_id="img1", target_slot="s1", confidence="high"),
        ImagePick(image_id="img2", target_slot="s99", confidence="high"),   # invalid slot
        ImagePick(image_id="img3", target_slot="s2", confidence="low"),
        ImagePick(image_id="ghost", target_slot="s1", confidence="high"),   # unknown image
    ])                                                                      # img4 not proposed
    out = place_images(lambda s, u, m: proposal, facts)
    slots = {i.id: i.placement.target_slot for i in out.images}
    assert slots == {"img1": "s1", "img2": "screenshots", "img3": "s2", "img4": "screenshots"}, slots
    assert all(i.placement.locked for i in out.images)
    print("ok 1: valid slots kept; invalid, missing and unknown go to Screenshots; all locked")

    def boom(*a):
        raise RuntimeError("llm down")
    out = place_images(boom, facts)
    assert {i.placement.target_slot for i in out.images} == {"screenshots"}
    print("ok 2: LLM failure puts every image under Screenshots")

    print("\nall doc_placement self-tests passed")


if __name__ == "__main__":
    _selftest()