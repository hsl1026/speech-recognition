"""OpenAI / 任何兼容 /audio/transcriptions 协议的服务。"""

from __future__ import annotations

from pathlib import Path

import httpx

from ..core.config import Settings
from ..core.errors import ProviderError
from ..core.models import Segment, Transcript
from .base import Capabilities, Provider, http_error


class OpenAICompatibleProvider(Provider):
    id = "openai_like"
    label = "OpenAI 兼容"
    capabilities = Capabilities(
        max_seconds=600,
        supports_url=True,
        needs_key=True,
        note="任意兼容 /audio/transcriptions 的服务",
    )

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        label: str | None = None,
    ) -> None:
        self.settings = settings
        self._transport = transport
        self._api_key = api_key if api_key is not None else settings.openai_api_key
        self._base_url = (base_url or settings.openai_base_url).rstrip("/")
        self._model = model or settings.openai_asr_model
        if label:
            self.label = label

    def available(self) -> tuple[bool, str | None]:
        if not self._api_key:
            return False, "未配置 OPENAI_API_KEY"
        if not self._base_url:
            return False, "未配置 OPENAI_BASE_URL"
        return True, None

    async def transcribe(
        self, audio: Path, *, language: str | None = None, timeout: float = 60.0
    ) -> Transcript:
        audio = Path(audio)
        data: dict[str, str] = {"model": self._model, "response_format": "verbose_json"}
        if language:
            data["language"] = language
        files = {"file": (audio.name, audio.read_bytes(), "audio/wav")}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        url = f"{self._base_url}/audio/transcriptions"

        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as client:
                response = await client.post(url, headers=headers, data=data, files=files)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"请求超时（{timeout:.0f}s）", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"网络错误：{exc}", retryable=True) from exc

        if response.status_code >= 400:
            raise http_error(response, self.label)

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(f"响应不是 JSON：{response.text[:200]}") from exc

        text = str(payload.get("text") or "").strip()
        segments = [
            Segment(
                start=float(item.get("start", 0.0)),
                end=float(item.get("end", 0.0)),
                text=str(item.get("text", "")).strip(),
            )
            for item in (payload.get("segments") or [])
            if isinstance(item, dict)
        ]
        return Transcript(text=text, segments=segments, language=payload.get("language"))
