import pytest

from speech_compare.core.config import Settings
from speech_compare.providers.local_whisper import LocalWhisperProvider
from speech_compare.providers.mock import MockProvider


async def test_mock_returns_segments(wav_fixture):
    r = await MockProvider().transcribe(wav_fixture, language="zh", timeout=5)
    assert r.text
    assert len(r.segments) == 3
    assert r.segments[0].start == 0.0
    assert r.segments[-1].end == pytest.approx(1.0, rel=0.2)


async def test_mock_english(wav_fixture):
    r = await MockProvider().transcribe(wav_fixture, language="en", timeout=5)
    assert r.language == "en"
    assert "mock" in r.text


async def test_mock_works_with_missing_file(tmp_dir):
    r = await MockProvider().transcribe(tmp_dir / "nope.wav", language=None, timeout=5)
    assert r.text


def test_mock_capabilities():
    p = MockProvider()
    ok, reason = p.available()
    assert ok is True and reason is None
    assert p.capabilities.needs_key is False
    assert p.describe()["id"] == "mock"


def test_whisper_missing_local_path_unavailable(tmp_dir):
    s = Settings(_env_file=None, whisper_model=str(tmp_dir / "no-model"))
    p = LocalWhisperProvider(s)
    ok, reason = p.available()
    assert ok is False
    assert "不存在" in (reason or "")


def test_whisper_available_by_default():
    p = LocalWhisperProvider(Settings(_env_file=None))
    ok, _ = p.available()
    assert ok is True
    assert p.capabilities.max_seconds is None
