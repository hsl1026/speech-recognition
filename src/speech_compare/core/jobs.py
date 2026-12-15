"""任务调度：并发跑多家提供方，隔离失败，汇总成一份对比报告。"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..providers.base import Provider
from .align import align
from .audio import (
    AudioMeta,
    Chunk,
    convert,
    energy_curve,
    plan_chunks,
    probe,
    read_pcm,
    sha256_file,
    split,
)
from .config import Settings
from .errors import BadAudioError, ProviderError
from .metrics import cer, diff_ops, wer
from .models import (
    AudioInfo,
    ComparisonReport,
    PairComparison,
    ProviderResult,
    Segment,
    Transcript,
)

MAX_WORKERS = 6
LONG_TEXT_CHARS = 20000


@dataclass
class Job:
    id: str
    audio_path: Path
    filename: str
    source: str = "upload"
    language: str | None = None
    reference_text: str = ""
    provider_ids: list[str] = field(default_factory=list)
    strip_punct: bool = True
    status: str = "queued"
    progress: float = 0.0
    results: dict[str, ProviderResult] = field(default_factory=dict)
    report: ComparisonReport | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)

    def snapshot(self) -> dict:
        return {
            "job_id": self.id,
            "status": self.status,
            "progress": round(self.progress, 3),
            "error": self.error,
            "per_provider": {
                name: {
                    "status": result.status,
                    "error": result.error,
                    "latency_ms": result.latency_ms,
                }
                for name, result in self.results.items()
            },
            "report": self.report.model_dump() if self.report else None,
        }


class JobManager:
    """内存任务表 + 线程池。demo 用，重启即丢，报告已落盘。"""

    def __init__(self, registry: dict[str, Provider], settings: Settings) -> None:
        self.registry = registry
        self.settings = settings
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="asr")

    # ---------------- 对外接口 ----------------

    def create(
        self,
        *,
        audio: Path,
        filename: str,
        provider_ids: list[str] | None = None,
        language: str | None = None,
        reference_text: str,
        source: str = "upload",
        strip_punct: bool = True,
    ) -> Job:
        reference = (reference_text or "").strip()
        if not reference:
            raise ValueError("请填写录音的源文本")
        pending = sum(1 for job in self._jobs.values() if job.status in ("queued", "running"))
        if pending >= self.settings.max_pending_jobs:
            raise RuntimeError("当前排队任务过多，请稍后再试")

        selected = [p for p in (provider_ids or list(self.registry)) if p in self.registry]
        if not selected:
            selected = list(self.registry)

        job = Job(
            id=uuid.uuid4().hex[:12],
            audio_path=Path(audio),
            filename=filename,
            source=source,
            language=language or self.settings.language or None,
            reference_text=reference,
            provider_ids=selected,
            strip_punct=strip_punct,
        )
        with self._lock:
            self._jobs[job.id] = job
        self._pool.submit(self._run, job)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def wait(self, job_id: str, timeout: float = 30.0) -> ComparisonReport:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self._jobs[job_id]
            if job.status in ("done", "failed"):
                if job.report is not None:
                    return job.report
                raise ProviderError(job.error or "任务失败")
            time.sleep(0.02)
        raise TimeoutError(f"任务 {job_id} 在 {timeout}s 内未完成")

    def describe_providers(self) -> list[dict]:
        return [p.describe() for p in self.registry.values()]

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ---------------- 执行 ----------------

    def _run(self, job: Job) -> None:
        try:
            with self._lock:
                job.status = "running"
            job_dir = self.settings.jobs_dir() / job.id
            job_dir.mkdir(parents=True, exist_ok=True)

            audio_info, pcm = self._prepare_audio(job, job_dir)
            done = 0
            for provider_id in job.provider_ids:
                provider = self.registry[provider_id]
                result = self._run_provider(job, provider, pcm, job_dir, audio_info)
                with self._lock:
                    job.results[provider_id] = result
                    done += 1
                    job.progress = done / max(1, len(job.provider_ids))

            report = self._build_report(job, audio_info)
            # 先落盘再置完成态，避免调用方看到 done 却读不到报告文件
            (job_dir / "report.json").write_text(
                json.dumps(report.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            with self._lock:
                job.report = report
                job.status = "done"
                job.progress = 1.0
        except BadAudioError as exc:
            self._fail(job, str(exc))
        except Exception as exc:  # noqa: BLE001 - 任务失败要落成状态，而不是吞掉
            self._fail(job, f"{type(exc).__name__}: {exc}")

    def _fail(self, job: Job, message: str) -> None:
        with self._lock:
            job.status = "failed"
            job.error = message

    def _prepare_audio(self, job: Job, job_dir: Path) -> tuple[AudioInfo, object]:
        meta: AudioMeta = probe(job.audio_path)
        if meta.duration_seconds <= 0.2:
            raise BadAudioError("音频时长不足 0.2 秒")
        normalized = job_dir / "audio16k.wav"
        convert(job.audio_path, normalized)
        pcm = read_pcm(normalized)
        info = AudioInfo(
            filename=job.filename,
            source=job.source,  # type: ignore[arg-type]
            duration_seconds=meta.duration_seconds,
            sample_rate=16000,
            channels=1,
            format=meta.format,
            sha256=sha256_file(job.audio_path),
        )
        return info, pcm

    def _chunks_for(self, provider: Provider, duration: float, pcm) -> list[Chunk]:
        max_seconds = provider.capabilities.max_seconds
        plan = plan_chunks(duration, max_seconds)
        if len(plan) <= 1:
            return plan
        energy = energy_curve(pcm)
        return plan_chunks(duration, max_seconds, energy)

    def _run_provider(
        self, job: Job, provider: Provider, pcm, job_dir: Path, audio_info: AudioInfo
    ) -> ProviderResult:
        available, reason = provider.available()
        if not available:
            return ProviderResult(
                provider=provider.id,
                status="skipped",
                error=reason or "不可用",
                audio_seconds=audio_info.duration_seconds,
            )

        plan = self._chunks_for(provider, audio_info.duration_seconds, pcm)
        chunk_dir = job_dir / "chunks" / provider.id
        if len(plan) <= 1:
            files = [job_dir / "audio16k.wav"]
        else:
            files = split(job_dir / "audio16k.wav", plan, chunk_dir, samples=pcm)

        budget = 60.0 + 30.0 * len(files)
        started = time.monotonic()
        try:
            transcript = asyncio.run(
                asyncio.wait_for(
                    self._transcribe_all(provider, files, plan, job.language), budget
                )
            )
        except (asyncio.TimeoutError, TimeoutError):
            return ProviderResult(
                provider=provider.id,
                status="failed",
                error=f"总耗时超过 {budget:.0f}s 预算",
                latency_ms=int((time.monotonic() - started) * 1000),
                audio_seconds=audio_info.duration_seconds,
                chunks=len(files),
            )
        except ProviderError as exc:
            return ProviderResult(
                provider=provider.id,
                status="failed",
                error=exc.message,
                latency_ms=int((time.monotonic() - started) * 1000),
                audio_seconds=audio_info.duration_seconds,
                chunks=len(files),
            )
        except Exception as exc:  # noqa: BLE001 - 单家异常不能拖垮整个任务
            return ProviderResult(
                provider=provider.id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=int((time.monotonic() - started) * 1000),
                audio_seconds=audio_info.duration_seconds,
                chunks=len(files),
            )

        latency_ms = int((time.monotonic() - started) * 1000)
        return ProviderResult(
            provider=provider.id,
            status="ok",
            transcript=transcript,
            latency_ms=latency_ms,
            audio_seconds=audio_info.duration_seconds,
            chunks=len(files),
        )

    async def _transcribe_all(
        self, provider: Provider, files: list[Path], plan: list[Chunk], language
    ) -> Transcript:
        texts: list[str] = []
        segments: list[Segment] = []
        for index, path in enumerate(files):
            chunk = plan[index] if index < len(plan) else Chunk(0.0, 0.0)
            transcript = await self._transcribe_with_retry(
                provider, path, language, self.settings.provider_timeout
            )
            texts.append(transcript.text)
            for segment in transcript.segments:
                segments.append(
                    Segment(
                        start=round(chunk.start + segment.start, 3),
                        end=round(chunk.start + segment.end, 3),
                        text=segment.text,
                    )
                )
        return Transcript(text="".join(texts).strip(), segments=segments, language=language)

    async def _transcribe_with_retry(
        self, provider: Provider, path: Path, language, timeout: float
    ) -> Transcript:
        try:
            return await provider.transcribe(path, language=language, timeout=timeout)
        except ProviderError as exc:
            if not exc.retryable:
                raise
            await asyncio.sleep(0.5)
            return await provider.transcribe(path, language=language, timeout=timeout)

    # ---------------- 汇总 ----------------

    def _build_report(self, job: Job, audio_info: AudioInfo) -> ComparisonReport:
        ordered = [job.results[p] for p in job.provider_ids if p in job.results]
        ok_results = [
            r for r in ordered if r.status == "ok" and r.transcript is not None
        ]

        comparisons = [
            self._compare(
                job.reference_text,
                result.transcript,
                result.provider,
                strip_punct=job.strip_punct,
            )
            for result in ok_results
        ]

        alignment = []
        anchor_id = ""
        anchor = next(
            (r for r in ok_results if r.transcript.segments),
            ok_results[0] if ok_results else None,
        )
        if anchor is not None and anchor.transcript is not None:
            anchor_id = anchor.provider
            others = {
                r.provider: r.transcript
                for r in ok_results
                if r.provider != anchor_id and r.transcript is not None
            }
            alignment = align(anchor.transcript, others)

        return ComparisonReport(
            job_id=job.id,
            audio=audio_info,
            reference_text=job.reference_text,
            language=job.language,
            results=ordered,
            comparisons=comparisons,
            alignment_anchor=anchor_id,
            alignment=alignment,
        )

    @staticmethod
    def _compare(
        reference_text: str,
        other: Transcript,
        provider_id: str,
        *,
        strip_punct: bool = True,
    ) -> PairComparison:
        cer_result = cer(reference_text, other.text, strip_punct=strip_punct)
        wer_result = wer(reference_text, other.text, strip_punct=strip_punct)
        ops = diff_ops(reference_text, other.text, strip_punct=strip_punct)
        return PairComparison(
            provider=provider_id,
            cer=cer_result.value,
            wer=wer_result.value,
            hits=cer_result.hits,
            substitutions=cer_result.substitutions,
            deletions=cer_result.deletions,
            insertions=cer_result.insertions,
            ref_len=cer_result.ref_len,
            diff=ops,
        )
