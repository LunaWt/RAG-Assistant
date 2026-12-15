import copy

import pytest

import app.services.agent as agent
from tests.fakes import ScriptedClient, call_chunk, text_chunk


@pytest.mark.asyncio
async def test_switching_to_text_only_omits_prior_page_attachments_without_erasing_history(monkeypatch):
    def search(query, seen):
        return "Text result", [{"title": "fig.pdf", "pages": [2]}]

    client = ScriptedClient([
        [call_chunk("search_knowledge_base", query="chart")],
        [text_chunk("Blue.")],
        [call_chunk("search_knowledge_base", query="later")],
        [text_chunk("Still blue.")],
        [text_chunk("Again.")],
    ])
    monkeypatch.setattr(agent, "client", client)
    monkeypatch.setattr(agent, "build_system_instruction", lambda: "Test")
    monkeypatch.setitem(agent.TOOLS, "search_knowledge_base", search)
    renders = []
    monkeypatch.setattr(agent, "render_page", lambda path, page: renders.append(page) or b"page")
    monkeypatch.setattr(agent.settings, "answer_page_images", True)
    context = []
    first = [e async for e in agent.agent_loop("What color?", context=context)]
    assert first[-1]["type"] == "done"
    assert renders == [1]
    context[0]["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": "tool"}}
    context[-1]["extra_content"] = {"google": {"thought_signature": "answer"}}
    stored = copy.deepcopy(context)
    history = [{"role": "user", "content": "What color?"}, {"role": "assistant", "context": context}]

    monkeypatch.setattr(agent.settings, "answer_page_images", False)
    second = [e async for e in agent.agent_loop("What now?", history)]
    assert second[-1]["type"] == "done"
    assert renders == [1]
    assert client.sent[2] == [
        {"role": "system", "content": "Test"}, history[0],
        stored[0], stored[1], stored[-1], {"role": "user", "content": "What now?"},
    ]
    assert all(not isinstance(m["content"], list) for m in client.sent[3])
    assert context == stored

    monkeypatch.setattr(agent.settings, "answer_page_images", True)
    third = [e async for e in agent.agent_loop("Again?", history)]
    assert third[-1]["type"] == "done"
    assert renders == [1, 1]
    assert sum(p["type"] == "image_url" for m in client.sent[-1]
               if isinstance(m["content"], list) for p in m["content"]) == 1
    assert context == stored
