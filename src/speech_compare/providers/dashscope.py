"""阿里云百炼（DashScope）：qwen3-asr-flash，走 OpenAI 兼容的 chat/completions。"""

from __future__ import annotations

import base64
from pathlib import Path

import httpx

from ..core.config import Settings
from ..core.errors import ProviderError
from ..core.models import Transcript
from .base import Capabilities, Provider, http_error


def _extract_text(payload: dict) -> tuple[str, str | None]:
    """从 chat/completions 响应里取文本与语言，content 可能是字符串或分段数组。"""
    choices = payload.get("choices") or []
    if not choices:
        raise ProviderError(f"响应缺少 choices：{str(payload)[:200]}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    else:
        text = ""
    language = message.get("language") or payload.get("language")
    return text.strip(), language


class DashScopeProvider(Provider):
    id = "dashscope"
    label = "阿里云百炼"
    capabilities = Capabilities(
        max_seconds=300,
        supports_url=False,
        needs_key=True,
        note="千问 ASR，音频以 base64 随请求上传",
    )

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self._transport = transport

    def available(self) -> tuple[bool, str | None]:
        if not self.settings.dashscope_api_key:
            return False, "未配置 DASHSCOPE_API_KEY"
        return True, None

    async def transcribe(
        self, audio: Path, *, language: str | None = None, timeout: float = 60.0
    ) -> Transcript:
        audio = Path(audio)
        encoded = base64.b64encode(audio.read_bytes()).decode("ascii")
        url = f"{self.settings.dashscope_base_url.rstrip('/')}/compatible-mode/v1/chat/completions"
        payload = {
            "model": self.settings.dashscope_asr_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": encoded, "format": "wav"},
                        }
                    ],
                }
            ],
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.dashscope_api_key}",
            "Content-Type": "application/json",
        }
        if self.settings.dashscope_workspace:
            headers["X-DashScope-WorkSpace"] = self.settings.dashscope_workspace
        if language:
            payload["parameters"] = {"language": language}

        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"请求超时（{timeout:.0f}s）", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"网络错误：{exc}", retryable=True) from exc

        if response.status_code >= 400:
            raise http_error(response, self.label)

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"响应不是 JSON：{response.text[:200]}") from exc
        text, lang = _extract_text(data)
        return Transcript(text=text, segments=[], language=lang or language)
