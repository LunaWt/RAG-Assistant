import docx
from docx.table import Table
import pandas as pd
from pptx import Presentation
from pathlib import Path

from app.services import vision

SUPPORTED_SUFFIXES = frozenset({'.pdf', '.md', '.txt', '.docx', '.xlsx', '.pptx'})


def _read_text_file(file_path: str) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
        try:
            with open(file_path, encoding=encoding) as file:
                text = file.read()
                if text.strip():
                    return text
        except UnicodeDecodeError:
            continue
    raise ValueError("No text extracted")


def _docx_text(container):
    """Paragraphs and tables in body order, including tables nested in a cell."""
    for block in container.iter_inner_content():
        if isinstance(block, Table):
            # A merged cell can appear in several grid positions and rows. Cell
            # wrappers are recreated per row, so compare the underlying XML nodes.
            seen = set()
            for row in block.rows:
                values = []
                for cell in row.cells:
                    if cell._tc in seen:
                        continue
                    seen.add(cell._tc)
                    values.append("\n".join(_docx_text(cell)))
                if any(values):
                    yield "\t".join(values)
        elif text := block.text.strip():
            yield text


def _slide_text(shapes):
    """Walk the shape tree in slide order; a table is not a text frame."""
    for shape in shapes:
        if hasattr(shape, "shapes"):
            yield from _slide_text(shape.shapes)
        elif getattr(shape, "has_table", False):
            for row in shape.table.rows:
                values = [cell.text.strip() for cell in row.cells if not cell.is_spanned]
                if any(values):
                    yield "\t".join(values)
        elif text := getattr(shape, "text", ""):
            if text.strip():
                yield text


def extract_text(file_path: str, on_progress=None, on_page_failed=None) -> str:

    suffix = Path(file_path).suffix

    # Every PDF goes through vision, not only the ones pdfplumber cannot read. Measured
    # 2026-09-14 on page 10 of a 49-page arXiv paper: pdfplumber returned non-empty text for
    # that page, so a fallback-on-empty trigger would never have fired, and the text it
    # returned had the table rows flattened and the rotated axis labels reversed (") ( ssoL").
    # Extraction succeeding is not extraction being right.
    if suffix == '.pdf':
        return vision.pdf_to_markdown(str(file_path), on_progress, on_page_failed)

    elif suffix in ('.md', '.txt'):
        return _read_text_file(file_path)

    elif suffix == '.docx':
        doc = docx.Document(file_path)
        text = "\n".join(_docx_text(doc))
        if not text:
            raise ValueError('No text extracted')
        return text

    elif suffix == '.xlsx':
        df_dict = pd.read_excel(file_path, sheet_name=None)
        text = [f'{sheet_name}: {df.to_string(index=False).strip()}' 
                for sheet_name, df in df_dict.items() 
                if not df.empty
        ]
        if text:
            return '\n\n'.join(text)
        else:
            raise ValueError('No text extracted')

    elif suffix == '.pptx':
        presentation = Presentation(file_path)
        text = "\n".join(
            value for slide in presentation.slides for value in _slide_text(slide.shapes)
        )
        if not text:
            raise ValueError('No text extracted')
        return text

    else:
        raise ValueError('Unsupported file type')
    