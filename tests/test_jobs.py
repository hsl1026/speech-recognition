import pytest

from speech_compare.core.audio import probe
from speech_compare.core.config import Settings
from speech_compare.core.errors import ProviderError
from speech_compare.core.jobs import JobManager
from speech_compare.core.models import Segment, Transcript
from speech_compare.core.registry import build_registry
from speech_compare.providers.base import Capabilities, Provider
from speech_compare.providers.mock import MockProvider


class BoomProvider(Provider):
    id = "boom"
    label = "总是失败"
    capabilities = Capabilities(max_seconds=None, needs_key=False)

    async def transcribe(self, audio, *, language=None, timeout=60.0):
        raise ProviderError("炸了")


class CountingProvider(Provider):
    id = "counter"
    label = "计数"
    capabilities = Capabilities(max_seconds=0.4, needs_key=False)

    def __init__(self) -> None:
        self.calls: list = []

    async def transcribe(self, audio, *, language=None, timeout=60.0):
        self.calls.append(audio)
        return Transcript(
            text="一", segments=[Segment(start=0.0, end=0.2, text="一")]
        )


def _settings(tmp_dir, **kwargs) -> Settings:
    base = dict(
        providers="mock,boom,counter",
        baseline="mock",
        data_dir=tmp_dir / "data",
        whisper_model_dir=str(tmp_dir / "models"),
    )
    base.update(kwargs)
    return Settings(_env_file=None, **base)


def test_build_registry_follows_config_order(tmp_dir):
    settings = Settings(_env_file=None, providers="mock,local_whisper")
    registry = build_registry(settings)
    assert list(registry) == ["mock", "local_whisper"]


def test_build_registry_injects_overrides(tmp_dir):
    settings = Settings(_env_file=None, providers="mock")
    registry = build_registry(settings, providers=[CountingProvider()])
    assert isinstance(registry["mock"], MockProvider)
    assert registry["counter"].id == "counter"


def test_job_isolates_failure(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock,boom", baseline="mock")
    registry = build_registry(settings, providers=[BoomProvider()])
    manager = JobManager(registry, settings)
    job = manager.create(audio=wav_fixture, filename="a.wav", provider_ids=["mock", "boom"])
    report = manager.wait(job.id, timeout=10)

    statuses = {r.provider: r.status for r in report.results}
    assert statuses == {"mock": "ok", "boom": "failed"}
    assert report.baseline == "mock"
    # 只有一家成功，没有可比的对手
    assert report.comparisons == []
    failed = next(r for r in report.results if r.provider == "boom")
    assert failed.error and "炸了" in failed.error


def test_job_chunks_when_over_limit(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock,counter", baseline="mock")
    counter = CountingProvider()
    registry = build_registry(settings, providers=[counter])
    manager = JobManager(registry, settings)
    job = manager.create(audio=wav_fixture, filename="a.wav", provider_ids=["mock", "counter"])
    report = manager.wait(job.id, timeout=10)

    counter_result = next(r for r in report.results if r.provider == "counter")
    assert counter_result.status == "ok"
    assert counter_result.chunks == 3
    assert len(counter.calls) == 3
    # 段内时间被平移到全局时间轴
    assert [s.start for s in counter_result.transcript.segments] == [0.0, 0.4, 0.8]


def test_job_skips_provider_without_key(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock,dashscope", baseline="mock")
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    job = manager.create(audio=wav_fixture, filename="a.wav", provider_ids=["mock", "dashscope"])
    report = manager.wait(job.id, timeout=10)

    skipped = next(r for r in report.results if r.provider == "dashscope")
    assert skipped.status == "skipped"
    assert "DASHSCOPE_API_KEY" in (skipped.error or "")


def test_job_baseline_falls_back_when_requested_failed(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="boom,mock", baseline="boom")
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    job = manager.create(audio=wav_fixture, filename="a.wav", provider_ids=["boom", "mock"])
    report = manager.wait(job.id, timeout=10)
    assert report.baseline == "mock"


def test_job_writes_report_file(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock", baseline="mock")
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    job = manager.create(audio=wav_fixture, filename="a.wav", provider_ids=["mock"])
    manager.wait(job.id, timeout=10)
    report_path = settings.jobs_dir() / job.id / "report.json"
    assert report_path.exists()
    assert '"job_id"' in report_path.read_text(encoding="utf-8")


def test_job_metadata(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock", baseline="mock")
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    job = manager.create(audio=wav_fixture, filename="录音.wav", provider_ids=["mock"], source="record")
    report = manager.wait(job.id, timeout=10)
    assert report.audio.filename == "录音.wav"
    assert report.audio.source == "record"
    assert report.audio.duration_seconds == pytest.approx(1.0, rel=0.05)
    assert len(report.audio.sha256) == 64


def test_job_rejects_too_many_pending(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock", baseline="mock", max_pending_jobs=0)
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    with pytest.raises(RuntimeError):
        manager.create(audio=wav_fixture, filename="a.wav")
