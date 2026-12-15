"""Provider settings policy, using synthetic labels and no network calls."""
import pytest
from pydantic import ValidationError

from app.config import Settings


LABELS = {
    "llm_api_key": "sample-chat",
    "vision_api_key": "sample-vision",
    "vision_third_api_key": "sample-backup",
    "hf_token": "sample-encoder",
    "llm_proxy_url": "http://sample-forwarder.test",
    "vision_proxy_url": "http://sample-images.test",
}


@pytest.mark.parametrize("render", [str, repr])
def test_config_display_keeps_provider_and_proxy_values_private(render):
    settings = Settings(_env_file=None, **LABELS)
    displayed = render(settings)
    assert "main_model" in displayed
    for field, value in LABELS.items():
        assert value not in displayed
        assert getattr(settings, field) == value


@pytest.fixture(params=["vision_base_url", "vision_third_base_url", "llm_base_url"])
def endpoint(request):
    return request.param


@pytest.mark.parametrize("url", [
    "https://provider.example/v1/",
    "https://local.example:8443/chat/v1",
    "http://localhost:11434/v1",
    "http://127.0.0.1:8000/v1",
    "http://[::1]:8080/v1",
])
def test_permitted_endpoints_are_not_rewritten(endpoint, url):
    configured = Settings(_env_file=None, **LABELS, **{endpoint: url})
    assert getattr(configured, endpoint) == url
    assert url not in repr(configured)


@pytest.mark.parametrize("url", [
    "http://provider.example/v1",
    "ftp://localhost/v1",
    "https://",
    "https://provider.example:invalid/v1",
    "https://provider.example:70000/v1",
    "https://member@provider.example/v1",
    "https://two words.example/v1",
    "unset endpoint",
])
def test_invalid_config_reports_the_field_not_the_value(endpoint, url):
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None, **LABELS, **{endpoint: url})
    message = str(error.value)
    assert endpoint.upper() in message
    # Pydantic appends its own https://errors.pydantic.dev help URL.
    assert "input_value=" not in message
    assert url not in error.value.errors()[0]["msg"]
    assert url not in message.partition("For further information visit")[0]
    for value in LABELS.values():
        assert value not in message
