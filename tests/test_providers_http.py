import base64
import json

import httpx
import pytest

from speech_compare.core.config import Settings
from speech_compare.core.errors import ProviderError
from speech_compare.providers.dashscope import DashScopeProvider
from speech_compare.providers.openai_like import OpenAICompatibleProvider


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


async def test_openai_multipart_request(wav_fixture):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["content_type"] = request.headers.get("content-type", "")
        seen["auth"] = request.headers.get("authorization", "")
        seen["body"] = request.content
        return httpx.Response(
            200,
            json={
                "text": "你好",
                "segments": [{"start": 0.0, "end": 1.0, "text": "你好"}],
                "language": "zh",
            },
        )

    provider = OpenAICompatibleProvider(
        _settings(),
        transport=httpx.MockTransport(handler),
        api_key="k",
        base_url="https://x/v1",
        model="whisper-1",
    )
    transcript = await provider.transcribe(wav_fixture, language="zh", timeout=5)
    assert transcript.text == "你好"
    assert len(transcript.segments) == 1
    assert seen["url"].endswith("/audio/transcriptions")
    assert "multipart/form-data" in seen["content_type"]
    assert seen["auth"] == "Bearer k"
    assert b'name="model"' in seen["body"] and b'name="file"' in seen["body"]
    assert b"whisper-1" in seen["body"] and b"verbose_json" in seen["body"]


async def test_openai_auth_error_not_retryable(wav_fixture):
    provider = OpenAICompatibleProvider(
        _settings(),
        transport=httpx.MockTransport(lambda r: httpx.Response(401, text="invalid key")),
        api_key="k",
        base_url="https://x/v1",
        model="whisper-1",
    )
    with pytest.raises(ProviderError) as excinfo:
        await provider.transcribe(wav_fixture, language="zh", timeout=5)
    assert excinfo.value.retryable is False
    assert "鉴权" in excinfo.value.message


async def test_openai_server_error_retryable(wav_fixture):
    provider = OpenAICompatibleProvider(
        _settings(),
        transport=httpx.MockTransport(lambda r: httpx.Response(503, text="busy")),
        api_key="k",
        base_url="https://x/v1",
        model="whisper-1",
    )
    with pytest.raises(ProviderError) as excinfo:
        await provider.transcribe(wav_fixture, language="zh", timeout=5)
    assert excinfo.value.retryable is True


async def test_openai_timeout_retryable(wav_fixture):
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    provider = OpenAICompatibleProvider(
        _settings(),
        transport=httpx.MockTransport(timeout_handler),
        api_key="k",
        base_url="https://x/v1",
        model="whisper-1",
    )
    with pytest.raises(ProviderError) as excinfo:
        await provider.transcribe(wav_fixture, language="zh", timeout=5)
    assert excinfo.value.retryable is True


def test_openai_available_requires_key():
    provider = OpenAICompatibleProvider(_settings(openai_api_key=""))
    ok, reason = provider.available()
    assert ok is False and "OPENAI_API_KEY" in (reason or "")


async def test_dashscope_base64_payload(wav_fixture):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization", "")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "你好世界"}}]}
        )

    settings = _settings(dashscope_api_key="sk-test")
    provider = DashScopeProvider(settings, transport=httpx.MockTransport(handler))
    transcript = await provider.transcribe(wav_fixture, language="zh", timeout=5)

    assert transcript.text == "你好世界"
    assert seen["url"].endswith("/compatible-mode/v1/chat/completions")
    assert seen["auth"] == "Bearer sk-test"
    encoded = seen["body"]["messages"][0]["content"][0]["input_audio"]["data"]
    assert base64.b64decode(encoded)[:4] == b"RIFF"
    assert "sk-test" not in json.dumps(seen["body"])


async def test_dashscope_content_array(wav_fixture):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": [{"text": "分段"}, {"text": "结果"}]}}]},
        )

    provider = DashScopeProvider(
        _settings(dashscope_api_key="k"), transport=httpx.MockTransport(handler)
    )
    transcript = await provider.transcribe(wav_fixture, language="zh", timeout=5)
    assert transcript.text == "分段结果"


def test_dashscope_available_requires_key():
    provider = DashScopeProvider(_settings(dashscope_api_key=""))
    ok, reason = provider.available()
    assert ok is False and "DASHSCOPE_API_KEY" in (reason or "")
