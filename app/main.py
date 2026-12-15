import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from urllib.parse import unquote_plus

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, model_validator
from sqlalchemy import and_, delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import Block, ChatSession, Message, SessionLocal, init_db
from app.services.vector_db import vector_db
from app.config import settings
from app.services.agent import agent_loop
from app.services.chunker import chunk_with_pages, smart_chunk_text
from app.services.jobs import jobs
from app.services.llm_client import generate_title
from app.services.parser import SUPPORTED_SUFFIXES, extract_text

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    warmup = asyncio.create_task(asyncio.to_thread(vector_db.warm_up))
    _background_tasks.add(warmup)
    warmup.add_done_callback(_background_tasks.discard)
    yield


app = FastAPI(
    version="1.0", description="Fastapi endpoints for RAG-agent", lifespan=lifespan
)


def as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


async def get_db():
    async with SessionLocal() as db:
        yield db


class ChatRequest(BaseModel):
    query: str
    history: list[dict] = []
    session_id: int | None = None
    retry: bool = False


class SessionUpdate(BaseModel):
    title: str | None = None
    pinned: bool | None = None

    @model_validator(mode="after")
    def changes_something(self):
        if self.title is None and self.pinned is None:
            raise ValueError("Send a title, pinned, or both")
        return self


def normalize_filename(raw: str | None) -> str:
    """Decode legacy Streamlit query names: URL-encoding and '+' as spaces."""
    if not raw:
        raise ValueError("Missing filename")
    return Path(unquote_plus(raw, encoding="utf-8", errors="replace")).name


def sanitize_filename(raw: str | None) -> str:
    """Strip path traversal while keeping literal '+' and '%' intact."""
    if not raw:
        raise ValueError("Missing filename")
    name = Path(raw.replace("\\", "/")).name
    if not name or name in {".", ".."}:
        raise ValueError("Missing filename")
    return name


TEXT_TYPES = {".txt", ".md"}
DEFAULT_TEXT_PAGE_SIZE = 100 * 1024


def _text_page_bounds(path: Path, page_size: int) -> list[tuple[int, int]]:
    """Compute (start, end) byte ranges <= page_size aligned to newlines or UTF-8 boundaries."""
    total_bytes = path.stat().st_size
    if total_bytes == 0:
        return [(0, 0)]
    if total_bytes <= page_size:
        return [(0, total_bytes)]

    bounds: list[tuple[int, int]] = []
    lookback = min(4096, page_size // 2)
    with path.open("rb") as f:
        start = 0
        while start < total_bytes:
            target = start + page_size
            if target >= total_bytes:
                bounds.append((start, total_bytes))
                break
            window_start = max(start + 1, target - lookback)
            f.seek(window_start)
            window = f.read(target - window_start)
            nl = window.rfind(b"\n")
            if nl != -1:
                end = window_start + nl + 1
            else:
                probe_start = max(start, target - 4)
                f.seek(probe_start)
                tail = f.read(min(total_bytes - probe_start, (target - probe_start) + 4))
                rel = target - probe_start
                while rel > 0 and rel < len(tail) and (tail[rel] & 0xC0) == 0x80:
                    rel -= 1
                end = probe_start + rel
                if end <= start:
                    rel = target - probe_start
                    while rel < len(tail) and (tail[rel] & 0xC0) == 0x80:
                        rel += 1
                    end = probe_start + rel
            bounds.append((start, end))
            start = end
    return bounds


@app.get("/documents")
def search_uploaded_documents(filename: str | None = None, limit: int | None = None):
    if filename:
        return vector_db.get_documents(filename=filename)
    elif limit:
        return vector_db.get_documents(limit=limit)
    else:
        return vector_db.get_documents()


@app.get("/documents/sources")
def list_document_sources():
    return {"sources": vector_db.list_sources()}


# Shown in the browser's own viewer; every other type downloads.
INLINE_TYPES = {".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/plain"}


def indexed_name(raw: str | None) -> str:
    """A filename from the client that names an indexed document, or an HTTP error.

    storage_dir also holds chat.db and the Chroma files, so a bare filename is not enough:
    only names the knowledge base knows are served.
    """
    try:
        name = sanitize_filename(raw)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if not vector_db.has_source(name):
        raise HTTPException(status_code=404, detail=f"Document not found: {name}")
    return name


@app.get("/documents/files")
def list_document_files():
    """Indexed documents with type, size and upload time, newest first.

    Size and time come from the stored original; a document whose file is missing still
    lists, with nulls, and sorts last.
    """
    files = []
    for name in vector_db.list_sources():
        path = Path(settings.storage_dir) / name
        try:
            stat = path.stat() if path.is_file() else None
        except OSError:
            stat = None
        files.append({
            "name": name,
            "type": Path(name).suffix.lower().lstrip("."),
            "size": stat.st_size if stat else None,
            "uploaded_at": (
                datetime.fromtimestamp(stat.st_mtime, timezone.utc) if stat else None
            ),
        })
    files.sort(key=lambda f: f["uploaded_at"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return {"files": files}


@app.get("/documents/file")
def get_document_file(filename: str):
    name = indexed_name(filename)
    path = Path(settings.storage_dir) / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not stored: {name}")
    media_type = INLINE_TYPES.get(path.suffix.lower())
    if media_type == "text/plain":
        media_type = "text/plain; charset=utf-8"
    return FileResponse(
        path,
        media_type=media_type,
        filename=name,
        content_disposition_type="inline" if media_type else "attachment",
    )


@app.get("/documents/file-text")
def get_document_file_text(
    filename: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(DEFAULT_TEXT_PAGE_SIZE, ge=1024, le=512 * 1024),
):
    name = indexed_name(filename)
    path = Path(settings.storage_dir) / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not stored: {name}")
    if path.suffix.lower() not in TEXT_TYPES:
        raise HTTPException(status_code=415, detail=f"Not a text document: {name}")
    bounds = _text_page_bounds(path, page_size)
    total_pages = len(bounds)
    if page > total_pages:
        raise HTTPException(
            status_code=404, detail=f"Page {page} out of range (1..{total_pages})"
        )
    start, end = bounds[page - 1]
    with path.open("rb") as f:
        f.seek(start)
        raw = f.read(end - start)
    return {
        "filename": name,
        "page": page,
        "total_pages": total_pages,
        "total_bytes": path.stat().st_size,
        "page_size": page_size,
        "content": raw.decode("utf-8", errors="replace"),
    }


@app.get("/documents/chunks")
def get_document_chunks(
    filename: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
):
    name = indexed_name(filename)
    total, chunks = vector_db.document_chunks(name, offset=offset, limit=limit)
    return {"filename": name, "total": total, "offset": offset, "chunks": chunks}


@app.get("/documents/preview")
def preview_document_chunks(filename: str, limit: int = 2):
    try:
        name = normalize_filename(filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    chunks = vector_db.preview_chunks(name, limit=limit)
    if not chunks:
        raise HTTPException(status_code=404, detail=f"No chunks for {name}")
    return {"filename": name, "chunks": chunks}


@app.delete("/documents")
def delete_document(filename: str):
    try:
        name = sanitize_filename(filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    removed = vector_db.delete_document(name)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Document not found: {name}")

    file_path = Path(settings.storage_dir) / name
    file_path.unlink(missing_ok=True)

    return {
        "status": "success",
        "filename": name,
        "chunks_removed": removed,
        "message": f"Deleted {name} ({removed} chunks)",
    }


STAGING_DIR = ".staging"

_name_locks: dict[str, threading.Lock] = {}
_name_locks_guard = threading.Lock()


def name_lock(filename: str) -> threading.Lock:
    """One lock per document name, so two uploads of the same name commit in turn."""
    with _name_locks_guard:
        return _name_locks.setdefault(filename, threading.Lock())


def clear_staging(staged_path: Path) -> None:
    try:
        staged_path.unlink(missing_ok=True)
        staged_path.parent.rmdir()
    except OSError:
        logger.warning("Could not clear staging directory %s", staged_path.parent)


def index_document(staged_path: Path, filename: str, job_id: str) -> None:
    """Parse, chunk and embed off the event loop, reporting progress into the job store.

    The terminal status is published last, after the staging directory is gone: a client
    that polls until done or error has to be able to trust that nothing is still moving.
    """
    result: dict
    try:
        jobs.update(job_id, status="running", stage="parsing")
        text = extract_text(
            staged_path,
            on_progress=lambda done, total: jobs.update(
                job_id, done_pages=done, total_pages=total
            ),
            on_page_failed=lambda number, count: jobs.update(
                job_id, failed_pages=count
            ),
        )
        jobs.update(job_id, stage="chunking")
        # Only vision transcripts carry page markers; in any other file the text is literal.
        if staged_path.suffix.lower() == ".pdf":
            chunks = chunk_with_pages(text, settings.chunk_size, settings.overlap)
        else:
            chunks = [(c, []) for c in smart_chunk_text(text, settings.chunk_size, settings.overlap)]
        jobs.update(job_id, stage="embedding", total_chunks=len(chunks))
        with name_lock(filename):
            vector_db.add_document_to_db(
                [chunk for chunk, _ in chunks],
                filename,
                on_progress=lambda done, total: jobs.update(
                    job_id, done_chunks=done, total_chunks=total
                ),
                pages=[pages for _, pages in chunks],
            )
            staged_path.replace(Path(settings.storage_dir) / filename)
        result = {"status": "done", "stage": "done", "chunks": len(chunks)}
    except ValueError as e:
        logger.warning("Indexing refused %s: %s", filename, e)
        result = {"status": "error", "stage": "failed", "error": str(e)}
    except Exception:
        logger.exception("Indexing failed for %s", filename)
        result = {"status": "error", "stage": "failed", "error": "Server error"}
    try:
        clear_staging(staged_path)
    finally:
        jobs.update(job_id, **result)


@app.post("/upload-document", status_code=202)
async def upload_document(file: UploadFile = File()):
    try:
        filename = sanitize_filename(file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if Path(filename).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=422, detail="Unsupported file type")

    save_dir = Path(settings.storage_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    job_id = jobs.create(filename)
    staged_path = save_dir / STAGING_DIR / job_id / filename
    try:
        staged_path.parent.mkdir(parents=True, exist_ok=True)
        content = await file.read()
        await asyncio.to_thread(staged_path.write_bytes, content)
    except OSError as e:
        jobs.update(job_id, status="error", stage="failed", error="Server error")
        raise HTTPException(status_code=500, detail="Server error") from e

    task = asyncio.create_task(
        asyncio.to_thread(index_document, staged_path, filename, job_id)
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

    return {"job_id": job_id, "filename": filename, "status": "pending"}


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    job = jobs.snapshot(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job


@app.post("/sessions")
async def create_chat_session(db: AsyncSession = Depends(get_db)):
    chat = ChatSession()
    db.add(chat)
    await db.commit()
    return session_json(chat, None)


def session_json(chat: ChatSession, last_activity: datetime | None) -> dict:
    return {
        "id": chat.id,
        "title": chat.title,
        "created_at": as_utc(chat.created_at),
        "pinned": chat.pinned,
        "last_activity": as_utc(last_activity) if last_activity else None,
    }


@app.get("/sessions")
async def list_chat_sessions(db: AsyncSession = Depends(get_db)):
    """Sessions by their latest message, newest first; sessions without messages go last.

    Only a message counts as activity (Luna, 17 Oct 2026): an empty session has a null
    last_activity and sorts after every session with one, newest created first.
    """
    # Probe the end of each session's (session_id, created_at) index range rather
    # than grouping the entire messages table. SQLite puts NULLs last under DESC.
    last_message = (
        select(func.max(Message.created_at))
        .where(Message.session_id == ChatSession.id)
        .scalar_subquery()
        .label("last_activity")
    )
    rows = await db.execute(
        select(ChatSession, last_message)
        .order_by(last_message.desc(), ChatSession.created_at.desc(), ChatSession.id.desc())
    )
    return [session_json(chat, at) for chat, at in rows]


@app.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: int, db: AsyncSession = Depends(get_db)):
    # The display timeline never consumes provider transcripts. Fetch just the visible
    # columns in display order; both kinds of empty parent survive the outer joins.
    rows = (await db.execute(
        select(ChatSession.title, Message.id, Message.role, Block.type, Block.content)
        .select_from(ChatSession)
        .outerjoin(Message, Message.session_id == ChatSession.id)
        .outerjoin(Block, Block.message_id == Message.id)
        .where(ChatSession.id == session_id)
        .order_by(Message.id, Block.position)
    )).all()
    if not rows:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    messages = []
    for _, message_id, role, kind, content in rows:
        if message_id is None:
            continue
        if not messages or messages[-1]["id"] != message_id:
            messages.append({"id": message_id, "role": role, "blocks": []})
        if kind is not None:
            messages[-1]["blocks"].append({"type": kind, "content": content})
    return {"id": session_id, "title": rows[0].title, "messages": messages}


@app.put("/sessions/{session_id}")
async def rename_chat_session(
    session_id: int, body: SessionUpdate, db: AsyncSession = Depends(get_db)
):
    chat = await db.get(ChatSession, session_id)
    if chat is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    if body.title is not None:
        title = body.title.strip()
        if not title:
            raise HTTPException(status_code=422, detail="Title cannot be empty")
        chat.title = title[:60]
    if body.pinned is not None:
        chat.pinned = body.pinned
    await db.commit()
    return {"id": chat.id, "title": chat.title, "pinned": chat.pinned}


@app.post("/sessions/{session_id}/stop")
async def stop_chat_session(session_id: int):
    await _cancel_session_tasks(session_id, include_title=False)
    return {"status": "stopped", "id": session_id}


@app.delete("/sessions/{session_id}")
async def delete_chat_session(session_id: int, db: AsyncSession = Depends(get_db)):
    chat = await db.get(ChatSession, session_id)
    if chat is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    await _cancel_session_tasks(session_id, include_title=True)
    msg_ids = select(Message.id).where(Message.session_id == session_id)
    await db.execute(delete(Block).where(Block.message_id.in_(msg_ids)))
    await db.execute(delete(Message).where(Message.session_id == session_id))
    await db.execute(delete(ChatSession).where(ChatSession.id == session_id))
    await db.commit()
    return {"status": "success", "id": session_id}


def apply_event_to_blocks(blocks: list[dict], event: dict) -> None:
    """Server-side mirror of UI timeline: glue deltas, keep each tool round as JSON."""
    t = event["type"]
    if t == "thought_delta":
        if blocks and blocks[-1]["type"] == "thought":
            blocks[-1]["content"] += event["text"]
        else:
            blocks.append({"type": "thought", "content": event["text"]})
    elif t == "text_delta":
        if blocks and blocks[-1]["type"] == "answer":
            blocks[-1]["content"] += event["text"]
        else:
            blocks.append({"type": "answer", "content": event["text"]})
    elif t == "tool_start":
        blocks.append(_tool_block(event["name"], event["args"]))
    elif t == "tool_result":
        # Results follow their round's tool_start directly. Raising on anything else would
        # kill the producer and lose the whole answer over one tool card.
        if blocks and blocks[-1]["type"] == "tool":
            data = json.loads(blocks[-1]["content"])
            data["results"][event["index"]] = event["result"]
            blocks[-1]["content"] = json.dumps(data, ensure_ascii=False)


def _tool_block(names: list[str], args: list[dict]) -> dict:
    data = {"names": names, "args": args, "results": [None] * len(names)}
    return {"type": "tool", "content": json.dumps(data, ensure_ascii=False)}


async def load_history(session_id: int) -> list[dict] | None:
    """History for the agent: user text, and per answer its stored context, or the answer
    text when it has none. None = no such session."""
    # An answer with a context needs exactly one row regardless of the number of
    # displayed blocks. Only legacy answers and user messages need block contents.
    async with SessionLocal() as db:
        rows = (await db.execute(
            select(Message.id, Message.role, Message.context, Block.content)
            .select_from(ChatSession)
            .outerjoin(Message, Message.session_id == ChatSession.id)
            .outerjoin(Block, and_(
                Block.message_id == Message.id,
                Message.context.is_(None) | (Message.context == ""),
                Block.type.in_(("user-query", "answer")),
            ))
            .where(ChatSession.id == session_id)
            .order_by(Message.id, Block.position)
        )).all()
    if not rows:
        return None
    history: list[dict] = []
    for message_id, group in groupby(rows, key=lambda row: row.id):
        if message_id is None:  # Existing session with no messages.
            continue
        blocks = list(group)
        message = blocks[0]
        if message.context:
            history.append({"role": message.role, "context": json.loads(message.context)})
            continue
        text = "\n".join(b.content for b in blocks if b.content)
        if text:
            history.append({"role": message.role, "content": text})
    return history


async def set_session_title(session_id: int, query: str) -> None:
    """Name a fresh session via the LLM; fall back to truncation if it fails."""
    try:
        title = (await generate_title(query)).strip()
    except Exception:
        title = ""
    if not title:
        title = " ".join(query.split())[:40] or "New chat"
    title = title[:60]
    async with SessionLocal() as db:
        await db.execute(
            update(ChatSession)
            .where(ChatSession.id == session_id, ChatSession.title == "New chat")
            .values(title=title)
        )
        await db.commit()


async def save_message(
    session_id: int, role: str, blocks: list[dict], context: list[dict] | None = None
) -> bool:
    async with SessionLocal() as db:
        if await db.get(ChatSession, session_id) is None:
            return False
        db.add(
            Message(
                session_id=session_id,
                role=role,
                context=json.dumps(context, ensure_ascii=False) if context else None,
                blocks=[
                    Block(type=b["type"], content=b["content"], position=i)
                    for i, b in enumerate(blocks)
                ],
            )
        )
        try:
            await db.commit()
            return True
        except IntegrityError:
            await db.rollback()
            return False


_background_tasks: set[asyncio.Task] = set()
_session_tasks: dict[int, set[asyncio.Task]] = {}
_session_title_tasks: dict[int, set[asyncio.Task]] = {}


def _track_task(
    registry: dict[int, set[asyncio.Task]], session_id: int, task: asyncio.Task
) -> None:
    tasks = registry.setdefault(session_id, set())
    tasks.add(task)

    def _cleanup(done: asyncio.Task) -> None:
        bucket = registry.get(session_id)
        if bucket is not None:
            bucket.discard(done)
            if not bucket:
                registry.pop(session_id, None)

    task.add_done_callback(_cleanup)


def _track_session_task(session_id: int, task: asyncio.Task) -> None:
    _track_task(_session_tasks, session_id, task)


async def _cancel_session_tasks(session_id: int, *, include_title: bool = False) -> None:
    tasks = list(_session_tasks.pop(session_id, ()))
    if include_title:
        tasks.extend(_session_title_tasks.pop(session_id, ()))
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def run_agent_to_queue(
    query: str,
    history: list[dict],
    session_id: int | None,
    queue: asyncio.Queue,
) -> None:
    """Producer: run the agent independently of the HTTP connection.

    Streams events into the queue AND owns the DB write, so a dropped client
    never loses the answer. `None` on the queue signals end of stream.
    """
    blocks: list[dict] = []
    context: list[dict] = []
    async for event in agent_loop(query, history=history, context=context):
        t = event["type"]
        if t == "stream_reset":
            blocks.clear()
        elif t == "done":
            if session_id is not None and blocks:
                await save_message(session_id, "assistant", blocks, context)
        else:
            apply_event_to_blocks(blocks, event)
        await queue.put(event)


@app.post("/chat")
async def chat_rag_bot(body: ChatRequest) -> StreamingResponse:
    # A context is replayed verbatim, tool replies and page paths included, so it is taken
    # only from the database and never from what the client sends.
    history = [{k: v for k, v in m.items() if k != "context"} for m in body.history]
    if body.session_id is not None:
        await _cancel_session_tasks(body.session_id, include_title=False)
        history = await load_history(body.session_id)
        if history is None:
            raise HTTPException(
                status_code=404, detail=f"Session not found: {body.session_id}"
            )
        retrying_last_user = (
            body.retry
            and bool(history)
            and history[-1].get("role") == "user"
            and history[-1].get("content") == body.query
        )
        if retrying_last_user:
            # The unanswered question is already saved as the last message: drop it from
            # history (agent_loop appends `query`) and avoid storing a duplicate user row.
            history = history[:-1]
        else:
            saved = await save_message(
                body.session_id, "user", [{"type": "user-query", "content": body.query}]
            )
            if not saved:
                raise HTTPException(
                    status_code=404, detail=f"Session not found: {body.session_id}"
                )
            if (
                not history
            ):  # was empty before this message → first message, title in background
                title_task = asyncio.create_task(
                    set_session_title(body.session_id, body.query)
                )
                _background_tasks.add(title_task)
                title_task.add_done_callback(_background_tasks.discard)
                _track_task(_session_title_tasks, body.session_id, title_task)

    queue: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(
        run_agent_to_queue(body.query, history, body.session_id, queue)
    )
    task.add_done_callback(lambda _: queue.put_nowait(None))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    if body.session_id is not None:
        _track_session_task(body.session_id, task)

    async def event_stream():
        while True:
            event = await queue.get()
            if event is None:
                break
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(event_stream(), media_type="text/x-ndjson")
