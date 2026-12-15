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


MOCK_TEXT = "这是一个用于演示的模拟语音识别结果它不调用任何外部服务"


def _settings(tmp_dir, **kwargs) -> Settings:
    base = dict(
        providers="mock,boom,counter",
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
    settings = _settings(tmp_dir, providers="mock,boom")
    registry = build_registry(settings, providers=[BoomProvider()])
    manager = JobManager(registry, settings)
    job = manager.create(
        audio=wav_fixture,
        filename="a.wav",
        provider_ids=["mock", "boom"],
        reference_text=MOCK_TEXT,
    )
    report = manager.wait(job.id, timeout=10)

    statuses = {r.provider: r.status for r in report.results}
    assert statuses == {"mock": "ok", "boom": "failed"}
    # 只有 mock 成功，它仍然与源文本对比计分
    assert [c.provider for c in report.comparisons] == ["mock"]
    assert report.comparisons[0].cer == 0.0
    failed = next(r for r in report.results if r.provider == "boom")
    assert failed.error and "炸了" in failed.error


def test_job_chunks_when_over_limit(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock,counter")
    counter = CountingProvider()
    registry = build_registry(settings, providers=[counter])
    manager = JobManager(registry, settings)
    job = manager.create(
        audio=wav_fixture,
        filename="a.wav",
        provider_ids=["mock", "counter"],
        reference_text=MOCK_TEXT,
    )
    report = manager.wait(job.id, timeout=10)

    counter_result = next(r for r in report.results if r.provider == "counter")
    assert counter_result.status == "ok"
    assert counter_result.chunks == 3
    assert len(counter.calls) == 3
    # 段内时间被平移到全局时间轴
    assert [s.start for s in counter_result.transcript.segments] == [0.0, 0.4, 0.8]


def test_job_skips_provider_without_key(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock,dashscope")
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    job = manager.create(
        audio=wav_fixture,
        filename="a.wav",
        provider_ids=["mock", "dashscope"],
        reference_text=MOCK_TEXT,
    )
    report = manager.wait(job.id, timeout=10)

    skipped = next(r for r in report.results if r.provider == "dashscope")
    assert skipped.status == "skipped"
    assert "DASHSCOPE_API_KEY" in (skipped.error or "")


def test_job_scores_each_provider_against_reference(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="boom,mock")
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    reference = "你好世界"
    job = manager.create(
        audio=wav_fixture,
        filename="a.wav",
        provider_ids=["boom", "mock"],
        reference_text=reference,
    )
    report = manager.wait(job.id, timeout=10)

    assert report.reference_text == reference
    mock_cmp = next(c for c in report.comparisons if c.provider == "mock")
    assert mock_cmp.ref_len == 4
    assert mock_cmp.hits == 0
    assert mock_cmp.substitutions == 4
    errors = mock_cmp.substitutions + mock_cmp.deletions + mock_cmp.insertions
    assert mock_cmp.cer == pytest.approx(errors / mock_cmp.ref_len)
    assert all(c.provider != "boom" for c in report.comparisons)


def test_job_requires_reference_text(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock")
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    with pytest.raises(ValueError):
        manager.create(audio=wav_fixture, filename="a.wav", reference_text="   ")


def test_job_writes_report_file(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock")
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    job = manager.create(
        audio=wav_fixture, filename="a.wav", provider_ids=["mock"], reference_text=MOCK_TEXT
    )
    manager.wait(job.id, timeout=10)
    report_path = settings.jobs_dir() / job.id / "report.json"
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert '"job_id"' in content
    assert '"reference_text"' in content


def test_job_metadata(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock")
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    job = manager.create(
        audio=wav_fixture,
        filename="录音.wav",
        provider_ids=["mock"],
        reference_text=MOCK_TEXT,
        source="record",
    )
    report = manager.wait(job.id, timeout=10)
    assert report.audio.filename == "录音.wav"
    assert report.audio.source == "record"
    assert report.audio.duration_seconds == pytest.approx(1.0, rel=0.05)
    assert len(report.audio.sha256) == 64


def test_job_rejects_too_many_pending(tmp_dir, wav_fixture):
    settings = _settings(tmp_dir, providers="mock", max_pending_jobs=0)
    registry = build_registry(settings)
    manager = JobManager(registry, settings)
    with pytest.raises(RuntimeError):
        manager.create(audio=wav_fixture, filename="a.wav", reference_text=MOCK_TEXT)
