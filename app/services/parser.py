import docx
import docx.table
import pandas as pd
from pptx import Presentation
from pathlib import Path

from app.services import vision

SUPPORTED_SUFFIXES = frozenset({'.pdf', '.md', '.txt', '.docx', '.xlsx', '.pptx'})


def _word_lines(container):
    """Walk paragraphs and tables together, including tables nested in a cell."""
    blocks = (
        container.iter_inner_content()
        if hasattr(container, 'iter_inner_content') else container.paragraphs
    )
    for block in blocks:
        if not isinstance(block, docx.table.Table):
            if text := block.text.strip():
                yield text
            continue
        # Word repeats the same XML cell in each position of a merged range, sometimes
        # via different Python proxies. Keep the underlying nodes, not their transient ids.
        seen = set()
        for row in block.rows:
            fields = [''] * row.grid_cols_before
            for cell in row.cells:
                if cell._tc in seen:
                    fields.append('')
                    continue
                seen.add(cell._tc)
                fields.append(' '.join(_word_lines(cell)))
            text = '\t'.join(fields).rstrip()
            if text:
                yield text


def _slide_lines(shapes):
    """Grouped shapes have their own reading order; merged cells have a single origin."""
    for shape in shapes:
        if hasattr(shape, 'shapes'):
            yield from _slide_lines(shape.shapes)
        elif getattr(shape, 'has_table', False):
            for row in shape.table.rows:
                text = '\t'.join(
                    '' if cell.is_spanned else cell.text.strip() for cell in row.cells
                ).rstrip()
                if text:
                    yield text
        elif (text := getattr(shape, 'text', '')) and text.strip():
            yield text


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
        paragraphs = list(_word_lines(doc))
        if paragraphs:
            return '\n'.join(paragraphs)
        else:
            raise ValueError('No text extracted')
    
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
        slides = [
            text
            for slide in presentation.slides
            for text in _slide_lines(slide.shapes)
        ]
        if slides:
            return '\n'.join(slides)
        else:
            raise ValueError('No text extracted')
    
    else:
        raise ValueError('Unsupported file type')
    