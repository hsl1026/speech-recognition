"""提供方统一契约。厂商差异只能出现在本目录的子模块里。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field

from ..core.models import Transcript


class Capabilities(BaseModel):
    """提供方能力声明，core 据此决定是否切段、是否需要公网 URL。"""

    max_seconds: float | None = Field(
        None, description="单次请求音频时长上限；None 表示不限"
    )
    supports_url: bool = Field(False, description="是否接受公网可访问的音频 URL")
    needs_key: bool = Field(True, description="是否必须配置密钥")
    languages: list[str] | None = Field(None, description="支持的语言；None 表示不限")
    note: str = Field("", description="UI 上展示的一句话说明")

    @classmethod
    def unlimited(cls, **kwargs) -> "Capabilities":
        return cls(max_seconds=None, **kwargs)


class Provider(ABC):
    """一个识别提供方。实现者只需关心「一段已规整的 wav 怎么变文本」。"""

    id: ClassVar[str] = ""
    label: ClassVar[str] = ""
    capabilities: Capabilities = Capabilities()

    def available(self) -> tuple[bool, str | None]:
        """(是否可用, 不可用原因)。默认可用。"""
        return True, None

    def describe(self) -> dict:
        ok, reason = self.available()
        return {
            "id": self.id,
            "label": self.label,
            "available": ok,
            "reason": reason,
            "capabilities": self.capabilities.model_dump(),
        }

    @abstractmethod
    async def transcribe(
        self, audio: Path, *, language: str | None = None, timeout: float = 60.0
    ) -> Transcript:
        """识别单段音频。入参保证是 16k 单声道 wav。"""
        raise NotImplementedError
