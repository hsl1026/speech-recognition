"""讯飞开放平台语音转写（lfasr）。

流程：prepare -> upload（单分片）-> merge -> getProgress 轮询 -> getResult。
文档：https://www.xfyun.cn/doc/asr/lfasr/API.html
鉴权：signa = base64(HMAC-SHA1(MD5(app_id + ts), secret_key))
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx

from ..core.config import Settings
from ..core.errors import ProviderError
from ..core.models import Segment, Transcript
from .base import Capabilities, Provider, clip

BASE_URL = "https://raasr.xfyun.cn/api/"
SLICE_SEED = "aaaaaaaaaa"


def xfyun_signature(app_id: str, ts: str | int, secret_key: str) -> str:
    """按官方公式生成 signa：base64(HmacSHA1(MD5(app_id+ts), secret_key))。"""
    digest = hashlib.md5(f"{app_id}{ts}".encode("utf-8")).hexdigest()
    mac = hmac.new(secret_key.encode("utf-8"), digest.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(mac).decode("ascii")


def next_slice_id(current: str = SLICE_SEED) -> str:
    """讯飞要求的分片序号：aaaaaaaaaa -> aaaaaaaaab -> ..."""
    chars = list(current)
    index = len(chars) - 1
    while index >= 0:
        if chars[index] != "z":
            chars[index] = chr(ord(chars[index]) + 1)
            return "".join(chars)
        chars[index] = "a"
        index -= 1
    return "".join(chars)


class XfyunProvider(Provider):
    id = "xfyun"
    label = "讯飞"
    capabilities = Capabilities(
        max_seconds=3600 * 5,
        supports_url=False,
        needs_key=True,
        note="语音转写 lfasr，分片上传后轮询，适合长音频",
    )

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        poll_interval: float = 3.0,
        base_url: str = BASE_URL,
    ) -> None:
        self.settings = settings
        self._transport = transport
        self._poll_interval = poll_interval
        self._base_url = base_url

    def available(self) -> tuple[bool, str | None]:
        missing = [
            name
            for name, value in (
                ("XFYUN_APP_ID", self.settings.xfyun_app_id),
                ("XFYUN_API_KEY", self.settings.xfyun_api_key),
                ("XFYUN_API_SECRET", self.settings.xfyun_api_secret),
            )
            if not value
        ]
        if missing:
            return False, f"未配置 {', '.join(missing)}"
        return True, None

    def _signed(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        ts = str(int(time.time()))
        data: dict[str, Any] = {
            "app_id": self.settings.xfyun_app_id,
            "signa": xfyun_signature(self.settings.xfyun_app_id, ts, self.settings.xfyun_api_secret),
            "ts": ts,
        }
        if extra:
            data.update(extra)
        return data

    @staticmethod
    def _unwrap(response: httpx.Response, label: str) -> Any:
        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(f"{label} 响应不是 JSON：{clip(response.text)}") from exc
        if payload.get("ok") != 0:
            failed = payload.get("failed") or "未知错误"
            code = payload.get("err_no")
            retryable = code in (26603, 26605)
            raise ProviderError(f"{label} 返回错误 {code}：{failed}", retryable=retryable)
        return payload.get("data")

    async def transcribe(
        self, audio: Path, *, language: str | None = None, timeout: float = 60.0
    ) -> Transcript:
        audio = Path(audio)
        raw = audio.read_bytes()
        lang = "en" if (language or "").startswith("en") else "cn"

        async with httpx.AsyncClient(
            timeout=max(10.0, min(timeout, 120.0)), transport=self._transport
        ) as client:
            prepared = await client.post(
                urljoin(self._base_url, "prepare"),
                data=self._signed(
                    {
                        "file_len": str(len(raw)),
                        "file_name": audio.name,
                        "slice_num": 1,
                        "lfasr_type": 0,
                        "language": lang,
                    }
                ),
            )
            task_id = self._unwrap(prepared, "讯飞预处理")
            if not task_id:
                raise ProviderError("讯飞预处理未返回 task_id")

            uploaded = await client.post(
                urljoin(self._base_url, "upload"),
                data=self._signed({"task_id": task_id, "slice_id": next_slice_id()}),
                files={"content": (audio.name, raw, "application/octet-stream")},
            )
            self._unwrap(uploaded, "讯飞上传")

            merged = await client.post(
                urljoin(self._base_url, "merge"), data=self._signed({"task_id": task_id})
            )
            self._unwrap(merged, "讯飞合并")

            deadline = time.monotonic() + max(timeout, 30.0)
            while True:
                progress = await client.post(
                    urljoin(self._base_url, "getProgress"),
                    data=self._signed({"task_id": task_id}),
                )
                raw_progress = self._unwrap(progress, "讯飞进度")
                detail = json.loads(raw_progress) if isinstance(raw_progress, str) else raw_progress
                status = int((detail or {}).get("status", 0))
                if status == 9:
                    break
                if status < 0:
                    raise ProviderError(f"讯飞转写失败：{(detail or {}).get('desc')}")
                if time.monotonic() > deadline:
                    raise ProviderError(f"讯飞轮询超时（{timeout:.0f}s）", retryable=True)
                await asyncio.sleep(self._poll_interval)

            result = await client.post(
                urljoin(self._base_url, "getResult"), data=self._signed({"task_id": task_id})
            )
            raw_result = self._unwrap(result, "讯飞结果")

        items = json.loads(raw_result) if isinstance(raw_result, str) else (raw_result or [])
        segments: list[Segment] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                start = float(item.get("bg", 0)) / 1000.0
                end = float(item.get("ed", 0)) / 1000.0
            except (TypeError, ValueError):
                start = end = 0.0
            segments.append(
                Segment(start=round(start, 3), end=round(end, 3), text=str(item.get("onebest", "")).strip())
            )
        text = "".join(s.text for s in segments).strip()
        return Transcript(text=text, segments=segments, language=language)
