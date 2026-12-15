"""Check work bounds and response equivalence without relying on wall-clock timings."""
import json
import random

import pytest
import pytest_asyncio
from fastapi import HTTPException
from sqlalchemy import event, inspect
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app import db, main
from app.services.chunker import split_page_markers


@pytest_asyncio.fixture
async def store(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'fixture.db'}")
    db.enable_sqlite_foreign_keys(engine.sync_engine)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(main, "SessionLocal", factory)
    try:
        # create_all skips existing tables, just as on an upgrade.
        async with engine.begin() as conn:
            await conn.exec_driver_sql(
                "CREATE TABLE sessions (id INTEGER PRIMARY KEY, title TEXT, created_at DATETIME)"
            )
            await conn.exec_driver_sql(
                "CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id INTEGER "
                "REFERENCES sessions(id) ON DELETE CASCADE, role TEXT, created_at DATETIME)"
            )
            await conn.exec_driver_sql(
                "CREATE TABLE blocks (id INTEGER PRIMARY KEY, message_id INTEGER "
                "REFERENCES messages(id) ON DELETE CASCADE, type TEXT, content TEXT, position INTEGER)"
            )
            await conn.exec_driver_sql(
                "INSERT INTO sessions VALUES (1, 'Preserved', '2026-01-02'), (2, 'Empty', '2026-01-03')"
            )
        await db.init_db()
        await db.init_db()
        ctx = [{"role": "assistant", "content": "a" * 10_000, "extra_content": {"k": 3}}]
        async with factory() as session:
            session.add_all([
                db.Message(id=7, role="assistant", context=json.dumps(ctx), session_id=1, blocks=[
                    db.Block(type="thought", content="thought", position=0),
                    db.Block(type="answer", content="shown", position=1),
                ]),
                db.Message(id=2, role="user", session_id=1, blocks=[
                    db.Block(type="user-query", content="later", position=1),
                    db.Block(type="user-query", content="first", position=0),
                ]),
                db.Message(id=8, role="assistant", session_id=1, blocks=[]),
                db.Message(id=9, role="assistant", session_id=1, context="", blocks=[
                    db.Block(type="answer", content="legacy", position=1),
                    db.Block(type="thought", content="not on the wire", position=0),
                ]),
            ])
            await session.commit()
        statements = []

        @event.listens_for(engine.sync_engine, "before_cursor_execute")
        def collect(_conn, _cursor, statement, _params, _ctx, _many):
            if statement.lstrip().upper().startswith("SELECT"):
                statements.append(statement.lower())

        yield engine, factory, ctx, statements
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_existing_database_gets_lookup_indexes_and_keeps_its_sessions(store):
    engine, factory, _, _ = store
    async with engine.connect() as conn:
        for table, columns in (
            ("messages", ["session_id"]),
            ("messages", ["session_id", "created_at"]),
            ("blocks", ["message_id", "position"]),
        ):
            indexes = await conn.run_sync(lambda c: inspect(c).get_indexes(table))
            assert [i["column_names"] for i in indexes].count(columns) == 1
        assert (await conn.exec_driver_sql("PRAGMA foreign_keys")).scalar() == 1
    async with factory() as session:
        sessions = await main.list_chat_sessions(db=session)
    assert [(s["id"], s["title"]) for s in sessions] == [(1, "Preserved"), (2, "Empty")]
    assert sessions[1]["last_activity"] is None


@pytest.mark.asyncio
async def test_timeline_is_one_projection_without_the_replay_payload(store):
    _, factory, _, statements = store
    async with factory() as session:
        timeline = await main.get_session_messages(1, db=session)
        rows = timeline["messages"]
        assert [m["id"] for m in rows] == [2, 7, 8, 9]
        assert [b["content"] for b in rows[0]["blocks"]] == ["first", "later"]
        assert [b["content"] for b in rows[1]["blocks"]] == ["thought", "shown"]
        assert rows[2] == {"id": 8, "role": "assistant", "blocks": []}
        assert len(statements) == 1 and "messages.context" not in statements[0]
        assert await main.get_session_messages(2, db=session) == {
            "id": 2, "title": "Empty", "messages": [],
        }
        with pytest.raises(HTTPException) as missing:
            await main.get_session_messages(3, db=session)
        assert missing.value.status_code == 404


@pytest.mark.asyncio
async def test_replay_does_not_duplicate_context_per_display_block(store):
    _, _, ctx, statements = store
    assert await main.load_history(1) == [
        {"role": "user", "content": "first\nlater"},
        {"role": "assistant", "context": ctx},
        {"role": "assistant", "content": "legacy"},
    ]
    assert len(statements) == 1
    assert await main.load_history(2) == []
    assert await main.load_history(3) is None


def test_preview_only_requests_one_matching_id(monkeypatch):
    calls = []

    def lookup(**kwargs):
        calls.append(kwargs)
        return {"ids": ["existing"] if kwargs.get("where") == {"source": "C++.txt"} else []}

    monkeypatch.setattr(main.vector_db.collection, "get", lookup)
    assert main.indexed_name("C++.txt") == "C++.txt"
    with pytest.raises(HTTPException) as missing:
        main.indexed_name("absent.txt")
    assert missing.value.status_code == 404
    assert calls == [
        {"where": {"source": name}, "include": [], "limit": 1}
        for name in ("C++.txt", "absent.txt")
    ]


def test_marker_order_with_repeated_and_skipped_pages():
    rng = random.Random(7)
    for _ in range(50):
        numbers = rng.sample(range(1, 2001), 50)
        chunks, expected = [], []
        for i, current in enumerate(numbers):
            chunks.extend([f"<page-{current}/>new", "continued"])
            expected.extend([("new", [current]), ("continued", [current])])
            if i:
                j = rng.randrange(1, i + 1)
                chunks.append(f"before<page-{numbers[j]}/>after")
                expected.append(("beforeafter", [numbers[j - 1], numbers[j]]))
                chunks.append("following")
                expected.append(("following", [current]))
        assert split_page_markers(chunks) == expected
