"""Check the read and task boundaries while removing duplicated work."""
import json
import subprocess
import sys

import pytest
from fastapi import HTTPException

from app import main
from app.services import agent
from tests.fakes import ScriptedClient, call_chunk, text_chunk


def test_chunker_does_not_initialize_provider_settings():
    # Use a new interpreter: other test modules have already imported app.config.
    subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; from app.services.chunker import page_marker; "
         "assert page_marker(10) == '<page-10/>'; assert 'app.config' not in sys.modules"],
        check=True,
    )


@pytest.mark.parametrize(("filename", "limit", "expected"), [
    (None, None, {}),
    ("", 0, {}),
    (None, 5, {"limit": 5}),
    ("file.txt", 5, {"where": {"source": "file.txt"}}),
])
def test_document_listing_keeps_filename_precedence(monkeypatch, filename, limit, expected):
    calls = []

    def get(**kwargs):
        calls.append(kwargs)
        return {"ids": []}

    monkeypatch.setattr(main.vector_db.collection, "get", get)
    assert main.search_uploaded_documents(filename, limit) == {"ids": []}
    assert calls == [{"include": ["metadatas"], **expected}]


@pytest.mark.asyncio
async def test_only_knowledge_base_rounds_need_the_seen_text(monkeypatch):
    client = ScriptedClient(turns=[
        [call_chunk("calculator", expression="10-3")],
        [call_chunk("search_knowledge_base", query="item")],
        [text_chunk("Conclusion")],
    ])
    monkeypatch.setattr(agent, "client", client)
    monkeypatch.setattr(agent, "build_system_instruction", lambda: "Test")
    observed = []

    def seen(messages):
        observed.append([m["content"] for m in messages if m["role"] == "tool"])
        return lambda text: text == "7"

    def lookup(query, seen):
        assert query == "item" and seen("7")
        return "item", []

    monkeypatch.setattr(agent, "_seen_in", seen)
    monkeypatch.setitem(agent.TOOLS, "search_knowledge_base", lookup)
    events = [event async for event in agent.agent_loop("calculate and search")]
    assert events[-1]["type"] == "done"
    assert observed == [["7"]]
    assert [m["content"] for m in client.sent[-1] if m["role"] == "tool"] == ["7", "item"]


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, 314])
async def test_exactly_one_history_source_and_no_client_context(monkeypatch, session_id):
    visits = []

    class ClientEntry(dict):
        def items(self):
            visits.append(True)
            return super().items()

    async def load(session):
        assert session == 314
        return [{"role": "user", "content": "question"}]

    delivered = []

    async def consume(query, history, session, queue):
        delivered.append((query, history, session))
        await queue.put({"type": "done"})

    monkeypatch.setattr(main, "load_history", load)
    monkeypatch.setattr(main, "run_agent_to_queue", consume)
    body = main.ChatRequest(query="question", session_id=session_id, retry=True)
    body.history.append(ClientEntry(role="user", content="prior", context=[]))
    response = await main.chat_rag_bot(body)
    assert [json.loads(chunk) async for chunk in response.body_iterator] == [{"type": "done"}]
    expected = [{"role": "user", "content": "prior"}] if session_id is None else []
    assert delivered == [("question", expected, session_id)]
    assert len(visits) == int(session_id is None)
    assert 314 not in main._session_tasks


def test_delete_uses_only_matching_ids(monkeypatch):
    fetched, deleted = [], []

    def ids(**kwargs):
        fetched.append(kwargs)
        return {"ids": ["a", "b"]}

    db = main.vector_db
    monkeypatch.setattr(db.collection, "get", ids)
    monkeypatch.setattr(db.collection, "delete", lambda **kwargs: deleted.append(kwargs))
    assert db.delete_document("sample.txt") == 2
    assert fetched == [{"where": {"source": "sample.txt"}, "include": []}]
    assert deleted == [{"ids": ["a", "b"]}]


@pytest.mark.asyncio
async def test_budget_uses_one_ordered_batch_and_never_stores_unanswered_calls(monkeypatch):
    client = ScriptedClient(turns=[
        [
            call_chunk("calculator", index=2, expression="2+2"),
            call_chunk("calculator", index=0, expression="1+1"),
        ],
        [text_chunk("Conclusion"), call_chunk("calculator", expression="3+3")],
    ])
    monkeypatch.setattr(agent, "MAX_ITERATIONS", 0)
    monkeypatch.setattr(agent, "client", client)
    monkeypatch.setattr(agent, "build_system_instruction", lambda: "Test")
    sorts = []
    ordered = agent.Turn.ordered

    def counted(turn):
        sorts.append(list(turn.calls))
        return ordered(turn)

    monkeypatch.setattr(agent.Turn, "ordered", counted)
    saved = []
    events = [event async for event in agent.agent_loop("calculate", context=saved)]
    assert events[-1]["type"] == "done"
    assert saved[-1] == {"role": "assistant", "content": "Conclusion"}
    ids = [call["id"] for call in saved[0]["tool_calls"]]
    assert ids == ["call_0_calculator", "call_2_calculator"]
    assert [m["tool_call_id"] for m in saved if m["role"] == "tool"] == ids
    assert sorts == [[2, 0]]


def test_default_turn_serialization_still_sorts_and_preserves_signatures():
    later = agent.ToolCall(id="b", name="calculator", raw_args="{}", extra_content={"id": 2})
    earlier = agent.ToolCall(id="a", name="calculator", raw_args="{}")
    turn = agent.Turn(raw="result", calls={5: later, 2: earlier}, extra_content={"id": 1})
    message = turn.as_message()
    assert [c["id"] for c in message["tool_calls"]] == ["a", "b"]
    assert message["extra_content"] == {"id": 1}
    assert message["tool_calls"][1]["extra_content"] == {"id": 2}


def test_empty_preview_and_utf8_boundaries(tmp_path):
    path = tmp_path / "source.txt"
    path.write_bytes(b"")
    assert main._text_page_bounds(path, 1024) == [(0, 0)]
    # A deliberately tiny window exercises the fallback for a multibyte character.
    path.write_bytes("📖a".encode())
    assert main._text_page_bounds(path, 1) == [(0, 4), (4, 5)]


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_history", [None, []])
async def test_missing_session_never_falls_back_to_caller_history(monkeypatch, saved_history):
    async def load(session):
        return saved_history

    async def deleted_before_save(*args):
        return False

    monkeypatch.setattr(main, "load_history", load)
    monkeypatch.setattr(main, "save_message", deleted_before_save)
    request = main.ChatRequest(query="question", session_id=314, history=[{"content": "prior"}])
    with pytest.raises(HTTPException) as missing:
        await main.chat_rag_bot(request)
    assert missing.value.status_code == 404
    assert 314 not in main._session_tasks
