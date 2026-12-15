"""Policy checks: only application-authored messages cross the tool and job boundaries."""
import json

import httpx2
import pytest
from ddgs.exceptions import DDGSException
from openai import NotFoundError
from pydantic import ValidationError

from app import main
from app.config import Settings
from app.services import agent, tools, vision
from app.services.jobs import JobStore

ENDPOINTS = ("llm_base_url", "vision_base_url", "vision_third_base_url")


def config(**kwargs):
    return Settings(_env_file=None, llm_api_key="test-key", hf_token="test-token", **kwargs)


def test_settings_diagnostics_omit_credentials_but_clients_can_read_them():
    for key in ("llm_api_key", "hf_token", "vision_api_key", "vision_third_api_key",
                "llm_proxy_url", "vision_proxy_url", *ENDPOINTS):
        assert Settings.model_fields[key].repr is False
    settings = config()
    assert settings.llm_api_key == "test-key"
    assert settings.hf_token == "test-token"
    assert "test-key" not in repr(settings)
    assert "test-token" not in str(settings)


@pytest.mark.parametrize("field", ENDPOINTS)
@pytest.mark.parametrize("url", [
    "https://api.example.org/v1/", "https://api.example.org:9443/a/b",
    "http://localhost:8000", "http://127.0.0.1:8000/v1", "http://[::1]:8000",
])
def test_provider_contract_accepts_tls_and_local_http_without_rewriting(field, url):
    assert getattr(config(**{field: url}), field) == url


@pytest.mark.parametrize("field", ENDPOINTS)
@pytest.mark.parametrize("url", [
    "http://api.example.org", "https:", "api.example.org/v1", "https://api.example.org:abc",
    "https://api.example.org:70000", "ftp://localhost", "https://api.example.org/#notes",
    "https://operator@api.example.org", "https://bad host.example.org",
])
def test_provider_contract_rejects_non_endpoints_without_quoting_input(field, url):
    with pytest.raises(ValidationError) as error:
        config(**{field: url})
    assert field in str(error.value)
    # Pydantic also adds an unrelated https: link to its documentation.
    assert url not in str(error.value).partition("For further information visit")[0]
    assert url not in error.value.errors(include_input=False)[0]["msg"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "error", "expected"), [
    ("search_knowledge_base", RuntimeError("fixture"), "Knowledge base search failed"),
    ("web_search", DDGSException("fixture"), "Web search failed"),
    ("web_search", RuntimeError("fixture"), "Web search failed"),
])
async def test_dependency_failures_have_one_public_reply(monkeypatch, tool, error, expected):
    def offline(*args):
        raise error

    monkeypatch.setattr(tools.vector_db, "rag_search", offline)
    monkeypatch.setattr(tools, "_ddg_search", offline)
    call = agent.ToolCall(id="c1", name=tool, raw_args=json.dumps({"query": "news"}))
    message, card = await agent.run_tool(call)
    text = message["content"]
    assert text.startswith(expected) and "fixture" not in text
    assert message == {"role": "tool", "tool_call_id": "c1", "content": text}
    assert card == {"status": "error", "hits": [], "error": text}


@pytest.mark.asyncio
async def test_unexpected_error_is_generic_but_expected_calculator_hints_survive(monkeypatch):
    call = agent.ToolCall(id="c", name="calculator", raw_args='{"expression":"1 +"}')
    assert (await agent.run_tool(call))[0]["content"] == "Syntax error in expression"

    def offline(expression):
        raise RuntimeError("fixture")

    monkeypatch.setitem(agent.TOOLS, "calculator", offline)
    reply, card = await agent.run_tool(call)
    assert reply["content"] == card["error"] == "Error running tool. Check the arguments or try again."


@pytest.mark.parametrize(("refused", "expected"), [(False, "Server error"), (True, "No text extracted")])
def test_index_publishes_only_authored_document_errors(tmp_path, monkeypatch, refused, expected):
    store = JobStore()
    monkeypatch.setattr(main, "jobs", store)
    job = store.create("notes.txt")
    stage = tmp_path / job
    stage.mkdir()
    path = stage / "notes.txt"
    path.write_text("   ", encoding="utf-8")
    if not refused:
        def offline(*args, **kwargs):
            raise ValueError("fixture")

        monkeypatch.setattr(main, "extract_text", offline)
    main.index_document(path, path.name, job)
    status = store.snapshot(job)
    assert status["status"] == "error"
    assert status["error"] == expected
    assert status["stage"] == "failed"
    assert not stage.exists()


@pytest.mark.asyncio
async def test_vision_model_names_remain_actionable_without_provider_text(monkeypatch):
    response = httpx2.Response(404, request=httpx2.Request("POST", "https://vision.test"))
    missing = NotFoundError("fixture", response=response, body=None)

    async def offline(*args):
        raise missing

    monkeypatch.setattr(vision, "_transcribe", offline)
    with pytest.raises(ValueError) as error:
        await vision.pages_to_markdown(None, [b"page"], models=["one", "two"])
    assert str(error.value) == "No configured vision model is available (one, two)"
    assert error.value.__cause__ is missing
