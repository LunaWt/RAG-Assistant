import asyncio
import copy
import json
from typing import Any

import httpx2
import pytest
from openai import APIConnectionError, APIStatusError

import app.services.agent as agent_module
import app.services.tools as tools_module
from app.services.agent import TOOLS, ToolCall, run_tool, to_messages
from app.services.tools import ToolError
from tests.fakes import (
    LoopingClient,
    ScriptedClient,
    call_chunk,
    call_fragment,
    chunk,
    text_chunk,
    thought_chunk,
)

NUDGE = "Give final answer based on what you get, you're out of tool calls"


def install_client(monkeypatch: pytest.MonkeyPatch, client: Any) -> None:
    """Point agent_loop at a scripted client and a fixed system instruction."""
    monkeypatch.setattr(agent_module, "client", client)
    monkeypatch.setattr(
        agent_module, "build_system_instruction", lambda: "Test system instruction"
    )


def call(name: str, index: int = 0, **args: Any) -> ToolCall:
    return ToolCall(id=f"call_{index}_{name}", name=name, raw_args=json.dumps(args))


def api_error(status: int) -> APIStatusError:
    request = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
    return APIStatusError(
        "boom", response=httpx2.Response(status, request=request), body=None
    )


@pytest.fixture
def fake_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(agent_module.asyncio, "sleep", fake_sleep)
    return sleeps


@pytest.mark.asyncio
async def test_run_tool_unknown_tool_name():
    message, outcome = await run_tool(call("nonexistent_tool", query="hi"))

    assert message["tool_call_id"] == "call_0_nonexistent_tool"
    assert "Tool not found" in message["content"]
    assert outcome == {"status": "error", "hits": [], "error": message["content"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_args", ["{}", ""])
async def test_run_tool_empty_args(raw_args):
    message, outcome = await run_tool(
        ToolCall(id="c0", name="calculator", raw_args=raw_args)
    )

    assert "Tool not found or no arguments provided" in message["content"]
    assert outcome["status"] == "error"


@pytest.mark.asyncio
async def test_run_tool_reports_broken_json_instead_of_crashing():
    """A truncated argument stream must come back as a message the model can act on."""
    message, outcome = await run_tool(
        ToolCall(id="c0", name="calculator", raw_args='{"expression": "2 +')
    )

    assert "not a valid JSON object" in message["content"]
    assert outcome["status"] == "error"


@pytest.mark.asyncio
async def test_run_tool_wrong_arg_names():
    message, outcome = await run_tool(call("calculator", foo="2 + 2"))

    assert message["content"].startswith("Error running tool")
    assert outcome["status"] == "error"


@pytest.mark.asyncio
async def test_run_tool_passes_a_tool_error_to_the_model_verbatim():
    """A tool's own failure text reaches the model unchanged, and the UI sees an error."""
    message, outcome = await run_tool(call("calculator", expression="1 +"))

    assert message["content"] == "Syntax error in expression"
    assert outcome == {
        "status": "error",
        "hits": [],
        "error": "Syntax error in expression",
    }


@pytest.mark.asyncio
async def test_run_tool_sync_tool_success():
    message, outcome = await run_tool(call("calculator", expression="2 + 2"))

    assert message == {
        "role": "tool",
        "tool_call_id": "call_0_calculator",
        "content": "4",
    }
    assert outcome == {"status": "ok", "hits": []}


@pytest.mark.asyncio
async def test_run_tool_zero_is_a_valid_result():
    message, _ = await run_tool(call("calculator", expression="2 - 2"))

    assert message["content"] == "0"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hits, status",
    [([{"title": "Weather", "href": "https://example.com/ca"}], "ok"), ([], "empty")],
)
async def test_run_tool_async_tool_success(
    monkeypatch: pytest.MonkeyPatch, hits: list[dict], status: str
):
    async def fake_web_search(query: str) -> tuple[str, list[dict]]:
        return "В Калифорнии сегодня солнечно!", hits

    monkeypatch.setitem(TOOLS, "web_search", fake_web_search)

    message, outcome = await run_tool(
        call("web_search", query="Какая погода в калифорнии?")
    )

    assert message["content"] == "В Калифорнии сегодня солнечно!"
    assert outcome == {"status": status, "hits": hits}


def test_maps_user_and_assistant_roles():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    assert to_messages(history) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_falls_back_to_answer_blocks():
    history = [
        {
            "role": "assistant",
            "blocks": [
                {"type": "thought", "text": "thinking..."},  # not an answer -> ignored
                {"type": "answer", "text": "final answer"},  # used
            ],
        },
    ]

    assert to_messages(history) == [{"role": "assistant", "content": "final answer"}]


def test_skips_blank_messages():
    history = [
        {"role": "user", "content": "real"},
        {"role": "assistant", "content": "   "},  # whitespace only -> skipped
        {"role": "user", "content": ""},  # empty -> skipped
    ]

    assert to_messages(history) == [{"role": "user", "content": "real"}]


def test_empty_history_returns_empty_list():
    assert to_messages([]) == []
    assert to_messages(None) == []


def test_an_earlier_answer_is_replayed_with_its_thoughts_and_signatures():
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "calculator", "arguments": "{}"},
        "extra_content": {"google": {"thought_signature": "sig_call"}},
    }
    context = [
        {"role": "assistant", "content": "<thought>need math</thought>", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "4"},
        {
            "role": "assistant",
            "content": "<thought>ok</thought>It is 4.",
            "extra_content": {"google": {"thought_signature": "sig_text"}},
        },
    ]

    assert to_messages([{"role": "assistant", "context": context}]) == context


@pytest.mark.asyncio
async def test_agent_loop_happy_path(monkeypatch: pytest.MonkeyPatch):
    client = ScriptedClient([[thought_chunk("Проверяю вопрос"), text_chunk("Готовый ответ")]])
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Тестовый вопрос")]

    assert events == [
        {"type": "thought_delta", "text": "Проверяю вопрос"},
        {"type": "text_delta", "text": "Готовый ответ"},
        {"type": "done"},
    ]
    assert client.sent[0] == [
        {"role": "system", "content": "Test system instruction"},
        {"role": "user", "content": "Тестовый вопрос"},
    ]


@pytest.mark.asyncio
async def test_agent_loop_sends_history_between_system_and_query(
    monkeypatch: pytest.MonkeyPatch,
):
    client = ScriptedClient([[text_chunk("Ответ")]])
    install_client(monkeypatch, client)

    history = [{"role": "user", "content": "первый"}, {"role": "assistant", "content": "ответ"}]
    [event async for event in agent_module.agent_loop("второй", history=history)]

    assert [m["role"] for m in client.sent[0]] == ["system", "user", "assistant", "user"]
    assert client.sent[0][-1]["content"] == "второй"


@pytest.mark.asyncio
async def test_agent_loop_tool_turn(monkeypatch: pytest.MonkeyPatch):
    client = ScriptedClient(
        turns=[
            [
                thought_chunk('I need to call "calculator"'),
                call_chunk("calculator", expression="2+2"),
                text_chunk("Сейчас посмотрю"),
            ],
            [thought_chunk("I have the answer!"), text_chunk("4")],
        ]
    )
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Тестовый вопрос")]

    assert events == [
        {"type": "thought_delta", "text": 'I need to call "calculator"'},
        {"type": "text_delta", "text": "Сейчас посмотрю"},
        {
            "type": "tool_start",
            "name": ["calculator"],
            "args": [{"expression": "2+2"}],
        },
        {"type": "tool_result", "index": 0, "result": {"status": "ok", "hits": []}},
        {"type": "thought_delta", "text": "I have the answer!"},
        {"type": "text_delta", "text": "4"},
        {"type": "done"},
    ]
    assert client.tool_replies(1) == [
        {"role": "tool", "tool_call_id": "call_0_calculator", "content": "4"}
    ]


@pytest.mark.asyncio
async def test_agent_loop_reports_search_hits_in_the_call_result(
    monkeypatch: pytest.MonkeyPatch,
):
    """Search results reach the UI as their own event, separate from tool_start."""
    hits = [{"title": "Weather in California", "href": "https://example.com/ca"}]

    async def fake_web_search(query: str) -> tuple[str, list[dict]]:
        return "Сегодня солнечно", hits

    monkeypatch.setitem(TOOLS, "web_search", fake_web_search)

    client = ScriptedClient(
        turns=[
            [call_chunk("web_search", query="погода в Калифорнии")],
            [text_chunk("В Калифорнии солнечно")],
        ]
    )
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Какая погода?")]

    assert events == [
        {
            "type": "tool_start",
            "name": ["web_search"],
            "args": [{"query": "погода в Калифорнии"}],
        },
        {"type": "tool_result", "index": 0, "result": {"status": "ok", "hits": hits}},
        {"type": "text_delta", "text": "В Калифорнии солнечно"},
        {"type": "done"},
    ]
    assert client.tool_replies(1)[0]["content"] == "Сегодня солнечно"


@pytest.mark.asyncio
async def test_retrieved_pages_reach_the_model_as_images_once_per_answer(
    monkeypatch: pytest.MonkeyPatch,
):
    found = iter([[4, 5], [5, 12]])

    def fake_search(query: str, seen=None) -> tuple[str, list[dict]]:
        pages = next(found)
        return "chunk text", [{"title": "report.pdf", "snippet": "", "pages": pages}]

    rendered: list[int] = []

    def fake_render(path: str, index: int) -> bytes:
        rendered.append(index)
        return f"png{index}".encode()

    monkeypatch.setitem(TOOLS, "search_knowledge_base", fake_search)
    monkeypatch.setattr(agent_module, "render_page", fake_render)
    monkeypatch.setattr(agent_module.settings, "answer_page_images", True)
    client = ScriptedClient(
        turns=[
            [call_chunk("search_knowledge_base", query="figure")],
            [call_chunk("search_knowledge_base", query="figure again")],
            [text_chunk("done")],
        ]
    )
    install_client(monkeypatch, client)

    _ = [event async for event in agent_module.agent_loop("What does the figure show?")]

    def page_labels(call_index: int) -> list[list[str]]:
        return [
            [part["text"] for part in m["content"][1:] if part["type"] == "text"]
            for m in client.sent[call_index]
            if m["role"] == "user" and isinstance(m["content"], list)
        ]

    assert rendered == [3, 4, 11]
    assert page_labels(1) == [["report.pdf, page 4:", "report.pdf, page 5:"]]
    assert page_labels(2) == [
        ["report.pdf, page 4:", "report.pdf, page 5:"],
        ["report.pdf, page 12:"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["../secret.pdf", "C:/Users/someone/secret.pdf"])
async def test_a_page_reference_outside_storage_is_never_rendered(
    monkeypatch: pytest.MonkeyPatch, source: str
):
    rendered: list[str] = []
    monkeypatch.setattr(
        agent_module, "render_page", lambda path, index: rendered.append(path) or b"png"
    )
    message = {"role": "user", "content": [{"type": "page_image", "source": source, "page": 1}]}

    wire = await agent_module.to_wire([message], {})

    assert rendered == []
    assert wire[0]["content"] == [{"type": "text", "text": "[page image unavailable]"}]


@pytest.mark.asyncio
async def test_a_chunk_found_again_later_in_the_session_comes_back_as_a_reference(
    monkeypatch: pytest.MonkeyPatch,
):
    chunk = {
        "text": "Figure 1 compares AdamW and Nexus. Nine plots follow.",
        "source": "report.pdf",
        "chunk": 12,
        "pages": [4],
    }
    monkeypatch.setattr(tools_module.vector_db, "rag_search", lambda query: [chunk])
    monkeypatch.setattr(agent_module, "render_page", lambda path, index: b"png")
    monkeypatch.setattr(agent_module.settings, "answer_page_images", True)
    client = ScriptedClient(
        turns=[
            [call_chunk("search_knowledge_base", query="figure")],
            [text_chunk("Nine plots.")],
            [call_chunk("search_knowledge_base", query="figure again")],
            [text_chunk("Same figure.")],
        ]
    )
    install_client(monkeypatch, client)

    context: list[dict] = []
    _ = [e async for e in agent_module.agent_loop("Figure?", context=context)]
    history = [
        {"role": "user", "content": "Figure?"},
        {"role": "assistant", "context": context},
    ]
    _ = [e async for e in agent_module.agent_loop("Again?", history=history)]

    def image_messages(call_index: int) -> int:
        return sum(
            any(part.get("type") == "image_url" for part in m["content"])
            for m in client.sent[call_index]
            if isinstance(m["content"], list)
        )

    assert client.tool_replies(3)[-1]["content"] == (
        '[report.pdf #12, page 4] already shown above: "Figure 1 compares AdamW and Nexus."'
    )
    assert image_messages(3) == 1


@pytest.mark.asyncio
async def test_agent_loop_runs_two_tool_rounds_in_sequence(
    monkeypatch: pytest.MonkeyPatch,
):
    """The model may keep calling tools; every round gets its own tool_start."""
    client = ScriptedClient(
        turns=[
            [call_chunk("calculator", expression="2 + 2")],
            [call_chunk("calculator", expression="4 * 10")],
            [text_chunk("Итого 40")],
        ]
    )
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Посчитай")]

    ok = {"type": "tool_result", "index": 0, "result": {"status": "ok", "hits": []}}
    assert events == [
        {"type": "tool_start", "name": ["calculator"], "args": [{"expression": "2 + 2"}]},
        ok,
        {"type": "tool_start", "name": ["calculator"], "args": [{"expression": "4 * 10"}]},
        ok,
        {"type": "text_delta", "text": "Итого 40"},
        {"type": "done"},
    ]
    # Each round's real result must reach the model before the next turn.
    assert [m["content"] for m in client.tool_replies(1)] == ["4"]
    assert [m["content"] for m in client.tool_replies(2)] == ["4", "40"]


@pytest.mark.asyncio
async def test_parallel_calls_report_by_index_as_they_finish(
    monkeypatch: pytest.MonkeyPatch,
):
    """Call 0 fails only after call 1 has already reported. Each outcome carries its own
    index, and the model still gets both replies in call order, told apart by id."""
    hit = {"title": "Nevada weather", "href": "https://example.com/nv"}
    first_reported = asyncio.Event()

    async def fake_web_search(query: str) -> tuple[str, list[dict]]:
        if query == "slow":
            await asyncio.wait_for(first_reported.wait(), timeout=1)
            raise ToolError("ddgs search error timeout")
        return "Nevada is dry", [hit]

    monkeypatch.setitem(TOOLS, "web_search", fake_web_search)
    client = ScriptedClient(
        turns=[
            [
                call_chunk("web_search", index=0, query="slow"),
                call_chunk("web_search", index=1, query="fast"),
            ],
            [text_chunk("Готово")],
        ]
    )
    install_client(monkeypatch, client)

    events = []
    async for event in agent_module.agent_loop("Погода"):
        events.append(event)
        if event["type"] == "tool_result":
            first_reported.set()

    assert events == [
        {
            "type": "tool_start",
            "name": ["web_search", "web_search"],
            "args": [{"query": "slow"}, {"query": "fast"}],
        },
        {"type": "tool_result", "index": 1, "result": {"status": "ok", "hits": [hit]}},
        {
            "type": "tool_result",
            "index": 0,
            "result": {"status": "error", "hits": [], "error": "ddgs search error timeout"},
        },
        {"type": "text_delta", "text": "Готово"},
        {"type": "done"},
    ]
    assert client.tool_replies(1) == [
        {"role": "tool", "tool_call_id": "call_0_web_search", "content": "ddgs search error timeout"},
        {"role": "tool", "tool_call_id": "call_1_web_search", "content": "Nevada is dry"},
    ]


@pytest.mark.asyncio
async def test_tool_call_arguments_are_joined_by_index(monkeypatch: pytest.MonkeyPatch):
    """Arguments arrive as string fragments of two interleaved calls; only index separates them."""
    client = ScriptedClient(
        turns=[
            [
                chunk(tool_calls=[
                    call_fragment(0, id="a", name="calcu", arguments='{"expression": "2'),
                ]),
                chunk(tool_calls=[
                    call_fragment(1, id="b", name="calcu", arguments='{"expression": "10'),
                ]),
                chunk(tool_calls=[
                    call_fragment(0, name="lator", arguments=' + 2"}'),
                    call_fragment(1, name="lator", arguments=' / 4"}'),
                ]),
            ],
            [text_chunk("готово")],
        ]
    )
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Посчитай оба")]

    assert events[0] == {
        "type": "tool_start",
        "name": ["calculator", "calculator"],
        "args": [{"expression": "2 + 2"}, {"expression": "10 / 4"}],
    }
    assert client.tool_replies(1) == [
        {"role": "tool", "tool_call_id": "a", "content": "4"},
        {"role": "tool", "tool_call_id": "b", "content": "2.5"},
    ]


@pytest.mark.asyncio
async def test_whole_tool_calls_without_an_index_stay_separate(
    monkeypatch: pytest.MonkeyPatch,
):
    """Google sends each call whole with index None; two of them must not merge into one."""
    client = ScriptedClient(
        turns=[
            [
                chunk(tool_calls=[
                    call_fragment(None, id="a", name="calculator", arguments='{"expression": "2 + 2"}'),
                ]),
                chunk(tool_calls=[
                    call_fragment(None, id="b", name="calculator", arguments='{"expression": "10 / 4"}'),
                ]),
            ],
            [text_chunk("готово")],
        ]
    )
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Посчитай оба")]

    assert events[0] == {
        "type": "tool_start",
        "name": ["calculator", "calculator"],
        "args": [{"expression": "2 + 2"}, {"expression": "10 / 4"}],
    }
    assert [m["content"] for m in client.tool_replies(1)] == ["4", "2.5"]


@pytest.mark.asyncio
async def test_thinking_tagged_in_the_content_is_a_thought(monkeypatch: pytest.MonkeyPatch):
    """Gemma's <thought> text is shown as reasoning, not as the answer, also when a marker
    arrives cut across two chunks; both the tool call's and the plain-text answer's
    thought_signature (ignoring per-chunk thought=True markers) survive in context and replay."""
    call_signature = {"google": {"thought_signature": "EiYK"}}
    answer_signature = {"google": {"thought_signature": "EmAK"}}
    thought_marker = {"google": {"thought": True}}
    client = ScriptedClient(
        turns=[
            [
                chunk(content="<thou", extra_content=thought_marker),
                chunk(content="ght>need the", extra_content=thought_marker),
                chunk(content=" calculator\n", extra_content=thought_marker),
                chunk(content="</thought>", extra_content=thought_marker),
                chunk(tool_calls=[call_fragment(
                    id="call_0", name="calculator", arguments='{"expression": "2 + 2"}',
                    extra_content=call_signature,
                )]),
            ],
            [
                chunk(content="<thought>got 4\n</th", extra_content=thought_marker),
                chunk(content="ought>2 + 2 = 4", extra_content=answer_signature),
            ],
            [text_chunk("Done")],
        ]
    )
    install_client(monkeypatch, client)

    context: list[dict] = []
    events = [event async for event in agent_module.agent_loop("Посчитай", context=context)]

    assert [e for e in events if e["type"] in ("thought_delta", "text_delta")] == [
        {"type": "thought_delta", "text": "need the"},
        {"type": "thought_delta", "text": " calculator\n"},
        {"type": "thought_delta", "text": "got 4\n"},
        {"type": "text_delta", "text": "2 + 2 = 4"},
    ]
    assistant_turn = client.sent[1][-2]
    assert assistant_turn == {
        "role": "assistant",
        "content": "<thought>need the calculator\n</thought>",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "calculator", "arguments": '{"expression": "2 + 2"}'},
                "extra_content": call_signature,
            }
        ],
    }
    assert context[-1] == {
        "role": "assistant",
        "content": "<thought>got 4\n</thought>2 + 2 = 4",
        "extra_content": answer_signature,
    }

    history = [
        {"role": "user", "content": "Посчитай"},
        {"role": "assistant", "context": context},
    ]
    _ = [event async for event in agent_module.agent_loop("Дальше", history=history)]
    assert client.sent[2][-2] == {
        "role": "assistant",
        "content": "<thought>got 4\n</thought>2 + 2 = 4",
        "extra_content": answer_signature,
    }


@pytest.mark.asyncio
async def test_agent_loop_finishes_on_an_empty_stream(monkeypatch: pytest.MonkeyPatch):
    """A model turn with no chunks still terminates with done and nothing else."""
    install_client(monkeypatch, ScriptedClient(turns=[[]]))

    events = [event async for event in agent_module.agent_loop("Тишина")]

    assert events == [{"type": "done"}]


@pytest.mark.asyncio
async def test_agent_does_not_retry_programming_error(monkeypatch: pytest.MonkeyPatch):
    class BrokenClient(ScriptedClient):
        async def _create(self, **kwargs):
            self.sent.append(kwargs["messages"])
            raise TypeError("'NoneType' object is not iterable")

    client = BrokenClient(turns=[])
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Test TypeError")]

    assert client.calls == 1
    assert [e["type"] for e in events] == ["stream_reset", "error"]
    assert events[1]["message"] == (
        "Something went wrong on our side. The request cannot be completed."
    )


@pytest.mark.asyncio
async def test_agent_ends_on_retryable_errors(
    monkeypatch: pytest.MonkeyPatch, fake_sleeps: list[float]
):
    class BrokenClient(ScriptedClient):
        async def _create(self, **kwargs):
            self.sent.append(kwargs["messages"])
            raise api_error(408)

    client = BrokenClient(turns=[])
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Test retries")]

    assert client.calls == agent_module.RETRIES
    assert len(events) == agent_module.RETRIES + 1
    assert events[-1]["message"] == (
        "The model is unavailable right now, please try again in a moment."
    )
    assert fake_sleeps == [1.0, 2.0, 4.0, 8.0]


def test_is_retryable():
    request = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")

    assert agent_module.is_retryable(TypeError("boom")) is False
    assert agent_module.is_retryable(APIConnectionError(request=request)) is True
    assert agent_module.is_retryable(api_error(503)) is True
    assert agent_module.is_retryable(api_error(429)) is True
    assert agent_module.is_retryable(api_error(400)) is False


@pytest.mark.asyncio
async def test_agent_successful_retry_after_errors(
    monkeypatch: pytest.MonkeyPatch, fake_sleeps: list[float]
):
    class FlakyClient(ScriptedClient):
        attempts = 0

        async def _create(self, **kwargs):
            self.attempts += 1
            if self.attempts < 3:
                raise api_error(408)
            return await super()._create(**kwargs)

    client = FlakyClient(turns=[[text_chunk("Answer")]])
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Test answer after retries")]

    assert events == [
        {"type": "stream_reset"},
        {"type": "stream_reset"},
        {"type": "text_delta", "text": "Answer"},
        {"type": "done"},
    ]
    assert fake_sleeps == [1.0, 2.0]


@pytest.mark.asyncio
async def test_retry_restarts_from_the_original_messages(
    monkeypatch: pytest.MonkeyPatch, fake_sleeps: list[float]
):
    """A retry resends the original conversation, not the half-built one.

    agent_loop appends the assistant turn and the tool replies into `messages` as it goes,
    so the list is only safe to reuse if it is rebuilt inside the retry loop. The other
    retry tests fail on the very first model call, before any append, and cannot see this.
    """

    class FailsAfterFirstToolRound(ScriptedClient):
        attempts = 0

        async def _create(self, **kwargs):
            self.attempts += 1
            if self.attempts == 2:
                self.sent.append(copy.deepcopy(kwargs["messages"]))
                raise api_error(503)
            return await super()._create(**kwargs)

    client = FailsAfterFirstToolRound(
        turns=[
            [call_chunk("calculator", expression="2 + 2")],
            [call_chunk("calculator", expression="2 + 2")],
            [text_chunk("4")],
        ]
    )
    install_client(monkeypatch, client)
    history = [{"role": "user", "content": "раньше"}]

    events = [event async for event in agent_module.agent_loop("Посчитай", history=history)]

    # The failing call really did carry the half-built conversation...
    assert [m["role"] for m in client.sent[1]] == ["system", "user", "user", "assistant", "tool"]
    # ...and the retry went back to exactly what the first call sent.
    assert client.sent[2] == client.sent[0]
    assert events[-1] == {"type": "done"}
    assert fake_sleeps == [1.0]


@pytest.mark.asyncio
async def test_agent_loop_stops_at_the_iteration_limit(monkeypatch: pytest.MonkeyPatch):
    """A model that never stops calling tools is cut off at exactly MAX_ITERATIONS rounds."""
    client = LoopingClient(call_chunk("calculator", expression="2 + 2"))
    install_client(monkeypatch, client)

    events = [event async for event in agent_module.agent_loop("Считай без остановки")]

    tool_rounds = [event for event in events if event["type"] == "tool_start"]
    assert len(tool_rounds) == agent_module.MAX_ITERATIONS
    # Opening turn + one per tool round + the final "you're out of tool calls" nudge.
    assert client.calls == agent_module.MAX_ITERATIONS + 2
    assert events[-1] == {"type": "done"}


@pytest.mark.asyncio
async def test_iteration_limit_answers_every_pending_call(
    monkeypatch: pytest.MonkeyPatch,
):
    """The nudge follows an assistant turn with tool_calls, which the protocol says
    must be answered first; an unanswered id makes the provider reject the request. The
    stored context must not leave one either: the final turn's calls are never run."""
    client = LoopingClient(
        text_chunk("still counting"),
        call_chunk("calculator", index=0, expression="2 + 2"),
        call_chunk("calculator", index=1, expression="10 / 4"),
    )
    install_client(monkeypatch, client)
    context: list[dict] = []

    [event async for event in agent_module.agent_loop("Считай без остановки", context=context)]

    nudge = client.sent[-1]
    # Only replies that come after the last assistant turn count: every round reuses
    # the same call ids, so scanning the whole list would find round 1's replies.
    last = max(i for i, m in enumerate(nudge) if m.get("tool_calls"))
    pending = {c["id"] for c in nudge[last]["tool_calls"]}
    answered = {m["tool_call_id"] for m in nudge[last + 1:] if m["role"] == "tool"}

    assert pending and pending <= answered
    assert nudge[-1] == {"role": "user", "content": NUDGE}
    assert client.requests[-1].get("tools") is None
    assert context[-1] == {"role": "assistant", "content": "still counting"}
