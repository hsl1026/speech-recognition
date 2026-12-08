"""模拟提供方：不联网、不需要密钥，用于无 Key 演示与前端联调。"""

from __future__ import annotations

from pathlib import Path

from ..core.audio import probe
from ..core.models import Segment, Transcript
from .base import Capabilities, Provider

_DEFAULT_DURATION = 3.0


class MockProvider(Provider):
    id = "mock"
    label = "模拟数据"
    capabilities = Capabilities(
        max_seconds=None, supports_url=False, needs_key=False, note="不联网的演示数据"
    )

    async def transcribe(
        self, audio: Path, *, language: str | None = None, timeout: float = 60.0
    ) -> Transcript:
        try:
            duration = probe(audio).duration_seconds if Path(audio).exists() else _DEFAULT_DURATION
        except Exception:  # noqa: BLE001 - 模拟提供方不允许因音频问题失败
            duration = _DEFAULT_DURATION
        duration = max(duration, 0.3)

        pieces = ["这是一个用于演示的", "模拟语音识别结果", "它不调用任何外部服务"]
        if language and language.startswith("en"):
            pieces = ["this is a mock", "speech recognition result", "for demo only"]

        step = duration / len(pieces)
        segments = [
            Segment(start=round(i * step, 3), end=round((i + 1) * step, 3), text=text)
            for i, text in enumerate(pieces)
        ]
        return Transcript(
            text="".join(pieces), segments=segments, language=language or "zh"
        )
