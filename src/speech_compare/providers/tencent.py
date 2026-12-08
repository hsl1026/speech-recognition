"""腾讯云录音文件识别：TC3-HMAC-SHA256 签名 + CreateRecTask/DescribeTaskStatus 轮询。

官方文档：https://cloud.tencent.com/document/product/1093/37823
音频以 base64 放在请求体（SourceType=1），单次上限 5MB，因此切段长度控制在 150s 内。
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from ..core.config import Settings
from ..core.errors import ProviderError
from ..core.models import Segment, Transcript
from .base import Capabilities, Provider, clip

HOST = "asr.tencentcloudapi.com"
SERVICE = "asr"
VERSION = "2019-06-14"
CONTENT_TYPE = "application/json; charset=utf-8"


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hmac_sha256(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def tc3_authorization(
    *,
    secret_id: str,
    secret_key: str,
    action: str,
    payload: bytes,
    timestamp: int,
    service: str = SERVICE,
    host: str = HOST,
    region: str = "",
    content_type: str = CONTENT_TYPE,
) -> tuple[str, dict[str, str]]:
    """返回 (Authorization, 需要随请求发送的公共头)。"""
    date = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")

    canonical_headers = (
        f"content-type:{content_type.lower()}\n"
        f"host:{host.lower()}\n"
        f"x-tc-action:{action.lower()}\n"
    )
    signed_headers = "content-type;host;x-tc-action"
    canonical_request = "\n".join(
        [
            "POST",
            "/",
            "",
            canonical_headers,
            signed_headers,
            _sha256_hex(payload),
        ]
    )

    scope = f"{date}/{service}/tc3_request"
    string_to_sign = "\n".join(
        ["TC3-HMAC-SHA256", str(timestamp), scope, _sha256_hex(canonical_request.encode("utf-8"))]
    )

    secret_date = _hmac_sha256(f"TC3{secret_key}".encode("utf-8"), date)
    secret_service = _hmac_sha256(secret_date, service)
    secret_signing = _hmac_sha256(secret_service, "tc3_request")
    signature = hmac.new(
        secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256
    ).hexdigest()

    authorization = (
        f"TC3-HMAC-SHA256 Credential={secret_id}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    headers = {
        "Authorization": authorization,
        "Content-Type": content_type,
        "Host": host,
        "X-TC-Action": action,
        "X-TC-Timestamp": str(timestamp),
        "X-TC-Version": VERSION,
    }
    if region:
        headers["X-TC-Region"] = region
    return authorization, headers


class TencentProvider(Provider):
    id = "tencent"
    label = "腾讯云"
    capabilities = Capabilities(
        max_seconds=150,
        supports_url=False,
        needs_key=True,
        note="录音文件识别，base64 上传，异步轮询",
    )

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        poll_interval: float = 2.0,
        host: str = HOST,
    ) -> None:
        self.settings = settings
        self._transport = transport
        self._poll_interval = poll_interval
        self._host = host

    def available(self) -> tuple[bool, str | None]:
        if not self.settings.tencent_secret_id:
            return False, "未配置 TENCENT_SECRET_ID"
        if not self.settings.tencent_secret_key:
            return False, "未配置 TENCENT_SECRET_KEY"
        return True, None

    async def _call(
        self, client: httpx.AsyncClient, action: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        body = httpx.Request("POST", f"https://{self._host}", json=payload).content
        _, headers = tc3_authorization(
            secret_id=self.settings.tencent_secret_id,
            secret_key=self.settings.tencent_secret_key,
            action=action,
            payload=body,
            timestamp=int(time.time()),
            host=self._host,
            region=self.settings.tencent_region,
        )
        try:
            response = await client.post(
                f"https://{self._host}", content=body, headers=headers
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"网络错误：{exc}", retryable=True) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(f"响应不是 JSON：{clip(response.text)}") from exc

        error = (data.get("Response") or {}).get("Error")
        if error:
            code = error.get("Code", "Unknown")
            message = error.get("Message", "")
            retryable = "RequestLimitExceeded" in code or code.startswith("InternalError")
            raise ProviderError(f"{self.label} {code}：{message}", retryable=retryable)
        if response.status_code >= 400:
            raise ProviderError(f"{self.label} HTTP {response.status_code}：{clip(response.text)}")
        return data.get("Response") or {}

    async def transcribe(
        self, audio: Path, *, language: str | None = None, timeout: float = 60.0
    ) -> Transcript:
        audio = Path(audio)
        raw = audio.read_bytes()
        payload = {
            "EngineModelType": self.settings.tencent_engine,
            "ChannelNum": 1,
            "ResTextFormat": 0,
            "SourceType": 1,
            "Data": base64.b64encode(raw).decode("ascii"),
            "DataLen": len(raw),
        }

        async with httpx.AsyncClient(
            timeout=max(10.0, min(timeout, 60.0)), transport=self._transport
        ) as client:
            created = await self._call(client, "CreateRecTask", payload)
            task_id = ((created.get("Data") or {}).get("TaskId"))
            if not task_id:
                raise ProviderError(f"{self.label} 未返回 TaskId：{clip(str(created))}")

            deadline = time.monotonic() + max(timeout, 30.0)
            while True:
                status = await self._call(
                    client, "DescribeTaskStatus", {"TaskId": int(task_id)}
                )
                data = status.get("Data") or {}
                state = data.get("Status")
                if state == 2:
                    break
                if state == 3:
                    raise ProviderError(
                        f"{self.label} 识别失败：{data.get('ErrorMsg') or data.get('StatusStr') or '未知原因'}"
                    )
                if time.monotonic() > deadline:
                    raise ProviderError(f"{self.label} 轮询超时（{timeout:.0f}s）", retryable=True)
                await asyncio.sleep(self._poll_interval)

        text = str(data.get("Result") or "").strip()
        segments = [
            Segment(
                start=round(float(item.get("StartMs", 0)) / 1000.0, 3),
                end=round(float(item.get("EndMs", 0)) / 1000.0, 3),
                text=str(item.get("Text", "")).strip(),
            )
            for item in (data.get("ResultDetail") or [])
            if isinstance(item, dict)
        ]
        return Transcript(text=text, segments=segments, language=language)
