"""Exercise the actual Office readers, not only paragraph/text-shape fakes."""
from docx import Document
from pptx import Presentation
from pptx.util import Inches
import pytest

from app.services.parser import extract_text


def test_docx_preserves_body_order_and_nested_table_values(tmp_path):
    path = tmp_path / "Minutes + notes.docx"
    doc = Document()
    doc.add_paragraph("Before")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Schedule"
    table.cell(1, 0).text = "Alpha"
    cell = table.cell(1, 1)
    cell.text = "Beta"
    cell.add_table(rows=1, cols=1).cell(0, 0).text = "Gamma"
    doc.add_paragraph("After")
    doc.save(path)

    assert extract_text(path).split() == ["Before", "Schedule", "Alpha", "Beta", "Gamma", "After"]


def test_docx_only_table_including_vertical_merge(tmp_path):
    path = tmp_path / "Plan.docx"
    doc = Document()
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(1, 0)).text = "Phase"
    table.cell(0, 1).text = "One"
    table.cell(1, 1).text = "Two"
    doc.save(path)

    assert extract_text(path).split() == ["Phase", "One", "Two"]


def test_presentation_preserves_grouped_text_and_table_order(tmp_path):
    path = tmp_path / "Plan.pptx"
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    bounds = (Inches(0), Inches(0), Inches(2), Inches(2))
    slide.shapes.add_textbox(*bounds).text = "Before"
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(*bounds).text = "Inside"
    table = slide.shapes.add_table(2, 2, *bounds).table
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(0, 0).text = "Schedule"
    table.cell(1, 0).text = "Alpha"
    table.cell(1, 1).text = "Beta"
    slide.shapes.add_textbox(*bounds).text = "After"
    deck.save(path)

    assert extract_text(path).split() == ["Before", "Inside", "Schedule", "Alpha", "Beta", "After"]


def test_presentation_only_table(tmp_path):
    path = tmp_path / "Table.pptx"
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    table = slide.shapes.add_table(1, 1, Inches(0), Inches(0), Inches(2), Inches(2)).table
    table.cell(0, 0).text = "Only"
    deck.save(path)

    assert extract_text(path).strip() == "Only"


@pytest.mark.parametrize("kind", ["docx", "pptx"])
def test_empty_table_is_not_a_document(kind, tmp_path):
    path = tmp_path / f"Empty.{kind}"
    if kind == "docx":
        doc = Document()
        doc.add_table(rows=2, cols=2)
    else:
        doc = Presentation()
        slide = doc.slides.add_slide(doc.slide_layouts[6])
        slide.shapes.add_table(2, 2, Inches(0), Inches(0), Inches(2), Inches(2))
    doc.save(path)
    with pytest.raises(ValueError, match="No text extracted"):
        extract_text(path)
