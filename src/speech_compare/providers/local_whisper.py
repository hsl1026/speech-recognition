"""本地 faster-whisper 提供方：CPU 可跑，模型首次使用时下载。"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from pathlib import Path

# Windows 下创建符号链接通常需要管理员权限或开发者模式，HuggingFace 本来就会退化成复制；
# 提前关掉它的软链探测，可以避免在受限目录里探测失败导致模型下载中断。
# （必须在导入 huggingface_hub 之前设置，它的常量为模块级读取）
if sys.platform == "win32":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

from ..core.config import Settings  # noqa: E402
from ..core.errors import ProviderError  # noqa: E402
from ..core.models import Segment, Transcript  # noqa: E402
from .base import Capabilities, Provider  # noqa: E402


def _looks_like_path(value: str) -> bool:
    return any(sep in value for sep in ("/", "\\", ":")) or value.startswith(".")


class LocalWhisperProvider(Provider):
    id = "local_whisper"
    label = "本地 Whisper"
    capabilities = Capabilities(
        max_seconds=None,
        supports_url=False,
        needs_key=False,
        note="faster-whisper，CPU 推理，无需联网",
    )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._lock = threading.Lock()

    def available(self) -> tuple[bool, str | None]:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False, "未安装 faster-whisper"
        model = self.settings.whisper_model
        if _looks_like_path(model) and not Path(model).exists():
            return False, f"模型路径不存在：{model}"
        return True, None

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel

            try:
                self._model = WhisperModel(
                    self.settings.whisper_model,
                    device=self.settings.whisper_device,
                    compute_type=self.settings.whisper_compute_type,
                    download_root=self.settings.whisper_model_dir,
                )
            except Exception as exc:  # noqa: BLE001 - 加载失败原因直接给用户看
                raise ProviderError(f"本地模型加载失败：{exc}") from exc
            return self._model

    def _transcribe_sync(self, audio: Path, language: str | None) -> Transcript:
        model = self._load()
        try:
            segments_iter, info = model.transcribe(
                str(audio),
                language=language or None,
                beam_size=self.settings.whisper_beam_size,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            items = [
                Segment(start=round(float(s.start), 3), end=round(float(s.end), 3), text=s.text.strip())
                for s in segments_iter
            ]
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"本地识别失败：{exc}") from exc
        text = "".join(item.text for item in items).strip()
        return Transcript(text=text, segments=items, language=getattr(info, "language", None))

    async def transcribe(
        self, audio: Path, *, language: str | None = None, timeout: float = 60.0
    ) -> Transcript:
        return await asyncio.to_thread(self._transcribe_sync, Path(audio), language)
