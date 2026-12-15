"""Round trips through the real Office file formats, chunk boundaries and replay."""
import copy
import random

import docx
import pytest
from pptx import Presentation
from pptx.util import Inches

from app.services import agent
from app.services.chunker import chunk_with_pages, smart_chunk_text
from app.services.parser import extract_text


def test_docx_preserves_document_order_and_nested_tables(tmp_path):
    path = tmp_path / "Report + A.docx"
    doc = docx.Document()
    doc.add_paragraph("Introduction")
    t = doc.add_table(rows=3, cols=2)
    t.cell(0, 0).merge(t.cell(0, 1)).text = "Inventory"
    t.cell(1, 0).merge(t.cell(2, 0)).text = "Fruit"
    t.cell(1, 1).text = "Apple"
    cell = t.cell(2, 1)
    cell.text = "Pear"
    cell.add_table(rows=1, cols=1).cell(0, 0).text = "Local"
    doc.add_paragraph("After the table")
    doc.save(path)
    text = extract_text(path)
    assert text.split() == [
        "Introduction", "Inventory", "Fruit", "Apple", "Pear", "Local",
        "After", "the", "table",
    ]
    assert "Fruit\tApple" in text


def test_presentation_preserves_grouped_text_and_table_order(tmp_path):
    path = tmp_path / "Report + B.pptx"
    ppt = Presentation()
    slide = ppt.slides.add_slide(ppt.slide_layouts[6])
    heading = slide.shapes.add_textbox(0, 0, Inches(2), Inches(1))
    heading.text = "Before"
    frame = slide.shapes.add_table(2, 2, 0, Inches(1), Inches(4), Inches(2))
    table = frame.table
    slide.shapes.add_group_shape([heading, frame])
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(0, 0).text = "Inventory"
    table.cell(1, 0).text = "Tea"
    table.cell(1, 1).text = "20"
    slide.shapes.add_textbox(0, Inches(3), Inches(2), Inches(1)).text = "After"
    ppt.save(path)
    assert extract_text(path).splitlines() == ["Before", "Inventory", "Tea\t20", "After"]


@pytest.mark.parametrize("ext", ["docx", "pptx"])
def test_table_only_documents_and_empty_table_refusal(tmp_path, ext):
    path = tmp_path / f"Table + C.{ext}"
    if ext == "docx":
        doc = docx.Document()
        table = doc.add_table(rows=1, cols=3)
    else:
        doc = Presentation()
        slide = doc.slides.add_slide(doc.slide_layouts[6])
        table = slide.shapes.add_table(1, 3, 0, 0, Inches(6), Inches(2)).table
    doc.save(path)
    with pytest.raises(ValueError, match="No text extracted"):
        extract_text(path)
    table.cell(0, 0).text = "X"
    table.cell(0, 2).text = "12"
    doc.save(path)
    assert extract_text(path) == "X\t\t12"


def test_zero_overlap_conserves_each_word_exactly_once():
    rng = random.Random(801)
    for size in (10, 17, 23, 40, 100):
        for _ in range(20):
            words = [f"word{i}" for i in range(rng.randrange(10, 40))]
            text = "".join(w + rng.choice([" ", "\n", "\n\n"]) for w in words)
            chunks = smart_chunk_text(text, size, 0)
            assert all(c.strip() and len(c) <= size for c in chunks)
            assert " ".join(chunks).split() == words


def test_oversized_words_are_kept_whole_without_an_empty_leading_chunk():
    word = "n" * 50
    assert [s.strip() for s in smart_chunk_text(word, 10, 4)] == [word]
    assert smart_chunk_text(" \n\n  ", 10, 0) == []


def test_overlap_cannot_displace_the_next_word_or_split_page_markers():
    text = "<page-1/> aa bb cc dd <page-2/> ee ff gg hh"
    for overlap in (0, 5, 14, 30):
        chunks = chunk_with_pages(text, 15, overlap)
        assert [1] in [pages for _, pages in chunks]
        assert [2] in [pages for _, pages in chunks]
        for words, pages in chunks:
            assert len(words) <= 15
            assert set(words.split()) <= {"aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh"}
            assert set(pages) == {1 if w < "ee" else 2 for w in words.split()}


@pytest.mark.asyncio
async def test_switching_to_text_only_replays_text_not_saved_images(monkeypatch):
    signature = {"google": {"thought_signature": "preserve"}}
    shown = set()
    pages = agent.page_images_message([("report.pdf", 1), ("report.pdf", 2)], shown)
    assert agent.page_images_message([("report.pdf", 2)], shown) is None
    messages = [
        {"role": "assistant", "content": None, "extra_content": signature},
        {"role": "tool", "content": "transcript", "tool_call_id": "id"},
        pages,
        {"role": "assistant", "content": "original answer"},
    ]
    saved = copy.deepcopy(messages)
    rendered = {}
    calls = []

    async def render(source, page):
        calls.append((source, page))
        return {"type": "image_url", "image_url": {"url": f"image:{page}"}}

    monkeypatch.setattr(agent, "_render_part", render)
    monkeypatch.setattr(agent.settings, "answer_page_images", False)
    off = await agent.to_wire(messages, rendered)
    assert not calls and not rendered
    assert off[:2] == saved[:2] and off[3:] == saved[3:]
    assert isinstance(off[2]["content"], str)
    assert "report.pdf, page 1" in off[2]["content"] and "page 2" in off[2]["content"]
    assert "attached automatically" not in off[2]["content"]

    monkeypatch.setattr(agent.settings, "answer_page_images", True)
    on = await agent.to_wire(messages, rendered)
    assert [part["type"] for part in on[2]["content"]].count("image_url") == 2
    assert await agent.to_wire(messages, rendered) == on
    assert calls == [("report.pdf", 1), ("report.pdf", 2)]
    monkeypatch.setattr(agent.settings, "answer_page_images", False)
    assert await agent.to_wire(messages, rendered) == off
    assert messages == saved


@pytest.mark.asyncio
async def test_text_only_preserves_unrelated_parts_and_legacy_captions(monkeypatch):
    monkeypatch.setattr(agent.settings, "answer_page_images", False)
    unrelated = {"role": "user", "content": [{"type": "text", "text": "ordinary"}]}
    mixed = {"role": "user", "content": [
        {"type": "text", "text": "previous caption"},
        {"type": "page_image", "source": "paper.pdf", "page": 3},
    ]}
    first, second = await agent.to_wire([unrelated, mixed], {})
    assert first == unrelated
    assert "previous caption" in second["content"] and "page_image" not in second["content"]
