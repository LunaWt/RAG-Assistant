from pathlib import Path

import pytest

import app.services.parser as parser_module
from app.services.parser import extract_text


def test_extract_text_wrong_suffix() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text(file_path="dir/folder/file.csv")


def test_extract_text_success(tmp_path: Path) -> None:
    file_path = tmp_path / "file.txt"
    file_path.write_text("Начали", encoding="utf-8")

    assert extract_text(str(file_path)) == "Начали"


def test_extract_text_reads_markdown(tmp_path: Path) -> None:
    file_path = tmp_path / "notes.md"
    file_path.write_text("# Заголовок\n\nТекст заметки", encoding="utf-8")

    assert extract_text(str(file_path)) == "# Заголовок\n\nТекст заметки"


def test_extract_text_reads_cp1251_text(tmp_path: Path) -> None:
    file_path = tmp_path / "notes.txt"
    file_path.write_bytes("Текст в cp1251".encode("cp1251"))

    assert extract_text(str(file_path)) == "Текст в cp1251"


def test_extract_text_rejects_empty_text_file(tmp_path: Path) -> None:
    file_path = tmp_path / "empty.txt"
    file_path.write_text(" \n\t ", encoding="utf-8")

    with pytest.raises(ValueError, match="No text extracted"):
        extract_text(str(file_path))


def test_extract_text_pdf_goes_through_vision(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_pdf_to_markdown(path: str, on_progress=None, on_page_failed=None) -> str:
        seen["path"] = path
        return "# Heading\n\n| a | b |\n| - | - |"

    monkeypatch.setattr(parser_module.vision, "pdf_to_markdown", fake_pdf_to_markdown)

    assert extract_text("document.pdf") == "# Heading\n\n| a | b |\n| - | - |"
    assert seen["path"] == "document.pdf"


def test_extract_text_pdf_has_no_silent_text_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed transcription must fail the upload, not quietly index flattened text."""

    def fake_pdf_to_markdown(path: str, on_progress=None, on_page_failed=None) -> str:
        raise ValueError("No text extracted")

    monkeypatch.setattr(parser_module.vision, "pdf_to_markdown", fake_pdf_to_markdown)

    with pytest.raises(ValueError, match="No text extracted"):
        extract_text("document.pdf")


def test_extract_text_reads_docx_paragraphs(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeParagraph:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeDocument:
        paragraphs = [
            FakeParagraph(" First paragraph "),
            FakeParagraph(""),
            FakeParagraph("Second paragraph"),
        ]

    monkeypatch.setattr(parser_module.docx, "Document", lambda _: FakeDocument())

    assert extract_text("document.docx") == "First paragraph\nSecond paragraph"


def test_extract_text_rejects_docx_without_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeParagraph:
        text = "  "

    class FakeDocument:
        paragraphs = [FakeParagraph()]

    monkeypatch.setattr(parser_module.docx, "Document", lambda _: FakeDocument())

    with pytest.raises(ValueError, match="No text extracted"):
        extract_text("document.docx")


def test_extract_text_reads_xlsx_sheets(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDataFrame:
        empty = False

        def to_string(self, index: bool) -> str:
            assert index is False
            return " name  score \nAlice     10 "

    monkeypatch.setattr(
        parser_module.pd,
        "read_excel",
        lambda _, sheet_name: {"Scores": FakeDataFrame()},
    )

    assert extract_text("document.xlsx") == "Scores: name  score \nAlice     10"


def test_extract_text_rejects_xlsx_without_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeDataFrame:
        empty = True

    monkeypatch.setattr(
        parser_module.pd,
        "read_excel",
        lambda _, sheet_name: {"Empty sheet": FakeDataFrame()},
    )

    with pytest.raises(ValueError, match="No text extracted"):
        extract_text("document.xlsx")


def test_extract_text_reads_pptx_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    class TextShape:
        def __init__(self, text: str) -> None:
            self.text = text

    class ImageShape:
        pass

    class FakeSlide:
        shapes = [TextShape("Title"), ImageShape(), TextShape("Slide body")]

    class FakePresentation:
        slides = [FakeSlide()]

    monkeypatch.setattr(parser_module, "Presentation", lambda _: FakePresentation())

    assert extract_text("document.pptx") == "Title\nSlide body"


def test_extract_text_rejects_pptx_without_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TextShape:
        text = ""

    class FakeSlide:
        shapes = [TextShape()]

    class FakePresentation:
        slides = [FakeSlide()]

    monkeypatch.setattr(parser_module, "Presentation", lambda _: FakePresentation())

    with pytest.raises(ValueError, match="No text extracted"):
        extract_text("document.pptx")


def test_extract_text_reads_real_workbook(tmp_path: Path) -> None:
    from openpyxl import Workbook

    path = tmp_path / "Scores.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "Scores"
    sheet.append(["Name", "Score"])
    sheet.append(["Alice", 10])
    book.save(path)

    text = extract_text(str(path))
    assert "Scores:" in text
    assert "Alice 10" in " ".join(text.split())
