import re
import simpleeval
import trafilatura
import asyncio
from collections.abc import Callable
from trafilatura.settings import use_config
from simpleeval import simple_eval, InvalidExpression, NameNotDefined, FunctionNotDefined
from ddgs import DDGS
from ddgs.exceptions import DDGSException


from app.services.llm_client import generate_summary
from app.services.vector_db import vector_db


new_config = use_config()

new_config.set('DEFAULT', 'DOWNLOAD_TIMEOUT', '5')
simpleeval.MAX_POWER = 1000


class ToolError(Exception):
    """A safe reply for the user and model, optionally with local diagnostic detail."""

    def __init__(self, public_message: str, *, detail: str | None = None) -> None:
        super().__init__(detail if detail is not None else public_message)
        self.public_message = public_message


def search_knowledge_base(
    query: str, 
    filename: str | None = None,
    seen: Callable[[str], bool] = lambda block: False,
    ) -> tuple[str, list[dict]]:
    """Rag system search with cosine similarity retrieval.

    A chunk whose labelled block `seen` reports as already in the conversation comes back
    as a one-line reference instead of its text. The hits keep its pages either way.
    """

    try:
        if filename:
            chunks = vector_db.rag_search(query, filename)
        else:
            chunks = vector_db.rag_search(query)
    except Exception as e:
        raise ToolError(
            'Knowledge base search failed. Try web_search or answer from your own knowledge.',
            detail=f'Knowledge base search failed: {e}. Try web_search or answer from your own knowledge.',
        ) from e
    hits = [
        {
            'title': chunk['source'],
            'snippet': ' '.join(chunk['text'].split())[:240],
            'pages': chunk.get('pages', []),
        }
        for chunk in chunks
    ]
    blocks = []
    for chunk in chunks:
        block = f"{_label(chunk)}\n{chunk['text']}"
        if seen(block):
            block = f'{_label(chunk)} already shown above: "{_first_sentence(chunk["text"])}"'
        blocks.append(block)
    return '\n\n'.join(blocks), hits


def _label(chunk: dict) -> str:
    """[file #number, pages], so the model can match a chunk to its page image, and
    recognise it when a later search finds it again."""
    pages = chunk.get('pages')
    where = f", page {', '.join(map(str, pages))}" if pages else ''
    return f"[{chunk['source']} #{chunk['chunk']}{where}]"


def _first_sentence(text: str) -> str:
    flat = ' '.join(text.split())
    return re.split(r'(?<=[.!?])\s', flat, maxsplit=1)[0][:200]


def calculator(expression: str):
    """Evaluate a simple arithmetic expression, e.g. "2 + 2" or "2 + 1 * 9 / 16".

    Only numeric literals and arithmetic operators (+ - * / ** %) are allowed:
    no variables, no function calls (sqrt, sin etc. are NOT available).
    Expression must be a string up to 100 characters; powers are limited.
    Result is rounded to 4 decimal places."""
    
    if not isinstance(expression, str):
        raise ToolError('Expression must be a string')
    if len(expression) > 100:
        raise ToolError("Expression is too long")
    try:
        return round(
                number=simple_eval(expr=expression),
                ndigits=4)
    except (NameNotDefined, FunctionNotDefined) as e:
        raise ToolError(
            'Forbidden variables or functions. Use numeric arithmetic only.',
            detail=f'Forbidden variables or functions: {e}',
        ) from e
    except InvalidExpression as e:
        raise ToolError(
            'Error in expression. Check the arithmetic.', detail=f'Error in expression: {e}'
        ) from e
    except SyntaxError as e:
        raise ToolError('Syntax error in expression') from e
    except Exception as e:
        raise ToolError('Could not calculate the expression.', detail=f'Error: {e}') from e


def _ddg_search(query: str) -> list[dict]:
    return list(DDGS().text(
        query,
        region='wt-wt',
        safesearch='off',
        timelimit='y',
        max_results=5,
    ))
def _fetch_and_extract(url: str) -> str | None:
    downloaded = trafilatura.fetch_url(url, config=new_config)
    if not downloaded:
        return None
    return trafilatura.extract(downloaded, include_comments=False)
async def web_search(query: str) -> tuple[str, list[dict]]:
    try:
        search = await asyncio.to_thread(_ddg_search, query)
        searches_list = [{"title": i.get("title", ""), 
                          "href": i["href"]} 
                          for i in search if i.get("href")]
        texts = await asyncio.gather(*[
            asyncio.to_thread(_fetch_and_extract, item['href'])
            for item in search
            if item.get('href')
        ])
        combined = '\n\n'.join(t for t in texts if t)
        if not combined:
            return "No text were extracted", []
        return await generate_summary(combined), searches_list
    except DDGSException as e:
        raise ToolError(
            'Web search failed. Try again later.', detail=f'ddgs search error {e}'
        ) from e
    except Exception as e:
        raise ToolError(
            'Web search failed. Try again later.', detail=f'Some system error: {e}'
        ) from e
