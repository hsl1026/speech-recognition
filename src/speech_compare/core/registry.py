"""提供方注册表：把配置变成可用的 Provider 实例，并保持配置里的顺序。"""

from __future__ import annotations

import httpx

from ..providers.base import Provider
from ..providers.dashscope import DashScopeProvider
from ..providers.local_whisper import LocalWhisperProvider
from ..providers.mock import MockProvider
from ..providers.openai_like import OpenAICompatibleProvider
from ..providers.tencent import TencentProvider
from ..providers.xfyun import XfyunProvider
from .config import Settings

_FACTORIES = {
    "local_whisper": lambda s, t: LocalWhisperProvider(s),
    "mock": lambda s, t: MockProvider(),
    "dashscope": lambda s, t: DashScopeProvider(s, transport=t),
    "openai_like": lambda s, t: OpenAICompatibleProvider(s, transport=t),
    "tencent": lambda s, t: TencentProvider(s, transport=t),
    "xfyun": lambda s, t: XfyunProvider(s, transport=t),
}


def build_registry(
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    providers: list[Provider] | None = None,
) -> dict[str, Provider]:
    """按配置顺序构建提供方。providers 里的实例优先级最高（测试注入用）。"""
    overrides = {p.id: p for p in (providers or [])}
    registry: dict[str, Provider] = {}
    for provider_id in settings.provider_list():
        if provider_id in overrides:
            registry[provider_id] = overrides[provider_id]
            continue
        factory = _FACTORIES.get(provider_id)
        if factory is None:
            continue
        registry[provider_id] = factory(settings, transport)
    for provider_id, provider in overrides.items():
        registry.setdefault(provider_id, provider)
    return registry
