import pytest
from pydantic import ValidationError

from speech_compare.core.models import ProviderResult, Transcript


def test_provider_result_rtf():
    r = ProviderResult(provider="mock", status="ok", transcript=Transcript(text="x"),
                       latency_ms=2000, audio_seconds=4.0)
    assert r.rtf == 0.5


def test_rtf_zero_audio():
    r = ProviderResult(provider="mock", status="failed", latency_ms=10, audio_seconds=0)
    assert r.rtf == 0.0


def test_ok_requires_transcript():
    with pytest.raises(ValidationError):
        ProviderResult(provider="mock", status="ok")


def test_rtf_serialized():
    r = ProviderResult(provider="mock", status="ok", transcript=Transcript(text="x"),
                       latency_ms=1000, audio_seconds=2.0)
    assert r.model_dump()["rtf"] == 0.5
