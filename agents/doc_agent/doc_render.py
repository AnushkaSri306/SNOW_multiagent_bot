
"""
agents/doc_agent/doc_render.py

Production-oriented Knowledge Base DOCX renderer.

Responsibilities:
- Render How-to, Change, and Fix articles.
- Preserve facts and procedural step ordering.
- Render composed wording without fallback to raw facts.
- Validate content before saving.
- Embed screenshots in their assigned sections.
- Produce a consistent, professional DOCX layout.

This module does NOT:
- Generate facts.
- Invent missing information.
- Repair invalid composition.
- Publish documents to ServiceNow.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any, Callable

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from shared.schemas.doc_schema import (
    SCREENSHOTS_SLOT,
    BaseFacts,
    HowToFacts,
    ChangeFacts,
    FixFacts,
    ComposedBase,
    ComposedHowTo,
    ComposedChange,
    ComposedFix,
    ImageMeta,
    steps_of,
    valid_slots,
)


# ============================================================================
# CONFIGURATION
# ============================================================================

DOC_LABELS = {
    "how_to": ("PROCEDURE", "General Procedure / How-To"),
    "change": ("CHANGE", "Change Record"),
    "fix": ("FIX", "Incident Fix / Resolution"),
}

LAYOUTS = {
    "how_to": [
        ("Problem / Objective", "objective", "text"),
        ("Prerequisites", "prerequisites", "bullets"),
        ("Resolution Steps", "steps", "steps"),
        ("Validation / Final Result", "expected_result", "text"),
        ("Troubleshooting", "troubleshooting", "bullets"),
    ],
    "change": [
        ("Requirement / Objective", "requirement", "text"),
        ("Before the Change", "before", "text"),
        ("Change Made", "change_made", "text"),
        ("After the Change", "after", "text"),
        ("Validation / Final Result", "validation", "text"),
        ("Rollback Plan", "rollback", "text"),
    ],
    "fix": [
        ("Problem / Objective", "problem", "text"),
        ("Symptoms", "symptoms", "bullets"),
        ("Root Cause", "root_cause", "text"),
        ("Resolution Steps", "resolution_steps", "steps"),
        ("Validation / Final Result", "verification", "text"),
        ("Prevention", "prevention", "text"),
    ],
}

BLUE = RGBColor(0x36, 0x5F, 0x91)
DARK_BLUE = RGBColor(0x1F, 0x4E, 0x79)
GRAY = RGBColor(0x66, 0x66, 0x66)


# ============================================================================
# VALIDATION
# ============================================================================

def validate_render_input(
    facts: BaseFacts,
    composed: ComposedBase,
) -> None:
    """
    Fail closed.

    The renderer must never silently produce an incomplete document.
    """

    expected_composed = {
        "how_to": ComposedHowTo,
        "change": ComposedChange,
        "fix": ComposedFix,
    }

    expected_facts = {
        "how_to": HowToFacts,
        "change": ChangeFacts,
        "fix": FixFacts,
    }

    if facts.doc_type not in expected_composed:
        raise ValueError(
            f"Unsupported document type: {facts.doc_type}"
        )

    if not isinstance(facts, expected_facts[facts.doc_type]):
        raise TypeError(
            f"Invalid facts model for {facts.doc_type}"
        )

    if not isinstance(
        composed,
        expected_composed[facts.doc_type],
    ):
        raise TypeError(
            f"Invalid composed model for {facts.doc_type}"
        )

    if composed.ai_added_notes:
        raise ValueError(
            "Document contains unsupported AI-added notes. "
            "Composition must be reviewed before rendering."
        )

    # Validate procedural step coverage.
    fact_steps = steps_of(facts)

    composed_steps = []

    if isinstance(composed, ComposedHowTo):
        composed_steps = composed.steps

    elif isinstance(composed, ComposedFix):
        composed_steps = composed.resolution_steps

    if fact_steps:

        expected_ids = [
            step.id for step in fact_steps
        ]

        actual_ids = [
            step.step_id for step in composed_steps
        ]

        if len(actual_ids) != len(set(actual_ids)):
            raise ValueError(
                "Duplicate composed step IDs"
            )

        if set(expected_ids) != set(actual_ids):
            raise ValueError(
                "Composed steps do not match factual steps. "
                f"Expected={expected_ids}, Actual={actual_ids}"
            )

    # Validate captions.
    image_ids = {
        image.id for image in facts.images
    }

    caption_ids = [
        caption.image_id
        for caption in composed.image_captions
    ]

    if len(caption_ids) != len(set(caption_ids)):
        raise ValueError(
            "Duplicate image captions"
        )

    unknown_images = (
        set(caption_ids) - image_ids
    )

    if unknown_images:
        raise ValueError(
            f"Captions reference unknown images: "
            f"{sorted(unknown_images)}"
        )

    # Validate image placement.
    allowed_slots = valid_slots(facts)

    for image in facts.images:

        slot = image.placement.target_slot

        if slot and slot not in allowed_slots:
            raise ValueError(
                f"Invalid image placement for {image.id}: {slot}"
            )


# ============================================================================
# IMAGE HELPERS
# ============================================================================

class _Figures:

    def __init__(self) -> None:
        self.number = 0
        self.captions: list[str] = []


def _images_by_slot(
    facts: BaseFacts,
) -> dict[str, list[ImageMeta]]:

    allowed = valid_slots(facts)

    result: dict[str, list[ImageMeta]] = {}

    for image in sorted(
        facts.images,
        key=lambda item: item.order,
    ):

        slot = image.placement.target_slot

        if slot not in allowed:
            slot = SCREENSHOTS_SLOT

        result.setdefault(slot, []).append(image)

    return result


def _add_figure(
    doc: Document,
    image: ImageMeta,
    captions: dict[str, str],
    figures: _Figures,
) -> None:

    path = Path(image.file_ref)

    # Mandatory image: do not generate a document with a missing screenshot.
    if not path.is_file():
        raise FileNotFoundError(
            f"Image {image.id} does not exist: {path}"
        )

    figures.number += 1

    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run = paragraph.add_run()

    try:
        run.add_picture(
            str(path),
            width=Inches(5.8),
        )
    except Exception as exc:
        raise ValueError(
            f"Unable to embed image {image.id}: {path}"
        ) from exc

    caption = (
        f"Figure {figures.number} — "
        f"{captions.get(image.id) or image.description}"
    )

    caption_paragraph = doc.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    caption_run = caption_paragraph.add_run(caption)
    caption_run.italic = True
    caption_run.font.size = Pt(9)
    caption_run.font.color.rgb = GRAY

    figures.captions.append(caption)


# ============================================================================
# FORMATTING HELPERS
# ============================================================================

def _shade(
    cell: Any,
    fill: str = "D9EAF7",
) -> None:

    tc_pr = cell._tc.get_or_add_tcPr()

    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)

    tc_pr.append(shading)


def _set_cell_margins(
    cell: Any,
    top: int = 100,
    start: int = 120,
    bottom: int = 100,
    end: int = 120,
) -> None:

    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()

    margins = OxmlElement("w:tcMar")

    for margin, value in [
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ]:

        node = OxmlElement(f"w:{margin}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")

        margins.append(node)

    tc_pr.append(margins)


def _table(
    doc: Document,
    rows: list[tuple[str, str]],
) -> None:

    table = doc.add_table(
        rows=0,
        cols=2,
    )

    table.style = "Table Grid"
    table.autofit = False

    table.columns[0].width = Inches(1.8)
    table.columns[1].width = Inches(5.2)

    for label, value in rows:

        cells = table.add_row().cells

        cells[0].width = Inches(1.8)
        cells[1].width = Inches(5.2)

        _shade(cells[0])

        _set_cell_margins(cells[0])
        _set_cell_margins(cells[1])

        label_run = cells[0].paragraphs[0].add_run(label)
        label_run.bold = True

        cells[1].paragraphs[0].add_run(value)

    doc.add_paragraph()


def _bold_line(
    doc: Document,
    label: str,
    text: str,
) -> None:

    paragraph = doc.add_paragraph()

    paragraph.add_run(label).bold = True
    paragraph.add_run(text)


def _slug(title: str) -> str:

    return (
        re.sub(
            r"[^A-Za-z0-9]+",
            "_",
            title,
        ).strip("_")[:60]
        or "document"
    )


def _configure_styles(doc: Document) -> None:

    normal = doc.styles["Normal"]

    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)

    for style_name, size, color in [
        ("Heading 1", 15, DARK_BLUE),
        ("Heading 2", 12, BLUE),
    ]:

        style = doc.styles[style_name]

        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color

        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(5)


def _configure_page(
    doc: Document,
    label: str,
) -> None:

    section = doc.sections[0]

    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)

    header = section.header.paragraphs[0]

    header.text = f"KNOWLEDGE BASE • {label}"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    for run in header.runs:
        run.font.size = Pt(9)
        run.font.bold = True
        run.font.color.rgb = BLUE

    footer = section.footer.paragraphs[0]

    footer.text = "Generated Knowledge Base Article"
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for run in footer.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = GRAY


def _add_title(
    doc: Document,
    facts: BaseFacts,
    label: str,
) -> None:

    paragraph = doc.add_paragraph()

    run = paragraph.add_run(
        f"KNOWLEDGE BASE • {label}"
    )

    run.bold = True
    run.font.size = Pt(9)
    run.font.color.rgb = BLUE

    paragraph = doc.add_paragraph()

    paragraph.paragraph_format.keep_with_next = True

    run = paragraph.add_run(facts.title)

    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = DARK_BLUE

    paragraph = doc.add_paragraph()

    run = paragraph.add_run(
        "Knowledge Base Article"
    )

    run.italic = True
    run.font.size = Pt(10)


# ============================================================================
# BODY RENDERING
# ============================================================================

def _render_steps(
    doc: Document,
    facts: BaseFacts,
    composed: ComposedBase,
    by_slot: dict[str, list[ImageMeta]],
    captions: dict[str, str],
    figures: _Figures,
) -> None:

    composed_steps = []

    if isinstance(composed, ComposedHowTo):
        composed_steps = composed.steps

    elif isinstance(composed, ComposedFix):
        composed_steps = composed.resolution_steps

    by_id = {
        step.step_id: step
        for step in composed_steps
    }

    for number, fact_step in enumerate(
        steps_of(facts),
        start=1,
    ):

        step = by_id[fact_step.id]

        title = step.title.strip()

        heading_text = (
            f"Step {number} — {title}"
            if title
            else f"Step {number}"
        )

        doc.add_heading(
            heading_text,
            level=2,
        )

        doc.add_paragraph(step.text)

        # Result is included only if it was supported by the facts.
        if fact_step.result:

            _bold_line(
                doc,
                "Result: ",
                fact_step.result,
            )

        for image in by_slot.pop(
            fact_step.id,
            [],
        ):

            _add_figure(
                doc,
                image,
                captions,
                figures,
            )


def _render_sections(
    doc: Document,
    facts: BaseFacts,
    composed: ComposedBase,
    by_slot: dict[str, list[ImageMeta]],
    captions: dict[str, str],
    figures: _Figures,
) -> None:

    for title, field, kind in LAYOUTS[facts.doc_type]:

        value = getattr(
            composed,
            field,
            None,
        )

        # Optional sections are omitted when genuinely empty.
        if not value:
            continue

        doc.add_heading(
            title,
            level=1,
        )

        if kind == "text":

            doc.add_paragraph(value)

            for image in by_slot.pop(field, []):

                _add_figure(
                    doc,
                    image,
                    captions,
                    figures,
                )

        elif kind == "bullets":

            for item in value:

                doc.add_paragraph(
                    item,
                    style="List Bullet",
                )

        elif kind == "steps":

            _render_steps(
                doc,
                facts,
                composed,
                by_slot,
                captions,
                figures,
            )


# ============================================================================
# ADDITIONAL SECTIONS
# ============================================================================

def _render_execution(
    doc: Document,
    facts: BaseFacts,
) -> None:

    doc.add_heading(
        "Manual / Automated",
        level=1,
    )

    automated = (
        facts.execution_type == "automated"
    )

    _table(
        doc,
        [
            (
                "Execution",
                facts.execution_type.capitalize(),
            ),
            (
                "Automation Used",
                "Yes" if automated else "No",
            ),
            (
                "User Action Required",
                "No" if automated else "Yes",
            ),
        ],
    )


def _render_notes(
    doc: Document,
    facts: BaseFacts,
) -> None:

    doc.add_heading(
        "Additional Notes",
        level=1,
    )

    if facts.exact_values:

        doc.add_paragraph(
            "Reference values (exact, as provided):"
        )

        for exact_value in facts.exact_values:

            paragraph = doc.add_paragraph(
                style="List Bullet",
            )

            paragraph.add_run(
                f"{exact_value.kind.replace('_', ' ')}: "
            ).bold = True

            run = paragraph.add_run(
                exact_value.value
            )

            run.font.name = "Consolas"
            run.font.size = Pt(9)

    else:

        doc.add_paragraph(
            "No additional reference values."
        )


def _render_evidence(
    doc: Document,
    leftovers: list[ImageMeta],
    captions: dict[str, str],
    figures: _Figures,
) -> None:

    if not leftovers:
        return

    doc.add_heading(
        "Evidence",
        level=1,
    )

    doc.add_paragraph(
        "The following screenshots were not assigned "
        "to a specific step or section."
    )

    for image in leftovers:

        _add_figure(
            doc,
            image,
            captions,
            figures,
        )


# ============================================================================
# MAIN RENDERER
# ============================================================================

def render_docx(
    facts: BaseFacts,
    composed: ComposedBase,
    out_dir: str = "outputs",
) -> str:

    # --------------------------------------------------
    # Fail before creating any document.
    # --------------------------------------------------

    validate_render_input(
        facts,
        composed,
    )

    label, document_type_name = DOC_LABELS[
        facts.doc_type
    ]

    doc = Document()

    _configure_styles(doc)
    _configure_page(doc, label)
    _add_title(doc, facts, label)

    # --------------------------------------------------
    # Information table
    # --------------------------------------------------

    info = [
        (
            "Document Type",
            document_type_name,
        ),
        (
            "Incident ID",
            facts.related_ticket or "N/A",
        ),
        (
            "Application",
            facts.system or "Not specified",
        ),
        (
            "Execution Type",
            facts.execution_type.capitalize(),
        ),
        (
            "Purpose",
            composed.summary,
        ),
    ]

    if facts.tags:

        info.append(
            (
                "Tags",
                ", ".join(facts.tags),
            )
        )

    _table(
        doc,
        info,
    )

    # --------------------------------------------------
    # Body
    # --------------------------------------------------

    captions = {
        caption.image_id: caption.caption
        for caption in composed.image_captions
    }

    by_slot = _images_by_slot(facts)

    figures = _Figures()

    _render_sections(
        doc,
        facts,
        composed,
        by_slot,
        captions,
        figures,
    )

    _render_execution(
        doc,
        facts,
    )

    _render_notes(
        doc,
        facts,
    )

    # --------------------------------------------------
    # Evidence / unplaced screenshots
    # --------------------------------------------------

    leftovers = []

    for images in by_slot.values():
        leftovers.extend(images)

    leftovers.sort(
        key=lambda image: image.order
    )

    _render_evidence(
        doc,
        leftovers,
        captions,
        figures,
    )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    output = Path(out_dir)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        f"{_slug(facts.title)}_"
        f"{uuid.uuid4().hex[:8]}.docx"
    )

    path = output / filename

    doc.save(path)

    return str(path)


# ============================================================================
# PIPELINE HOOK
# ============================================================================

def make_render(
    out_dir: str = "outputs",
) -> Callable[[BaseFacts, ComposedBase], str]:

    return lambda facts, composed: render_docx(
        facts,
        composed,
        out_dir,
    )


if __name__ == "__main__":

    print(
        "doc_render.py loaded successfully. "
        "Use the Doc Agent pipeline for integration tests."
    )
