"""项目内的异常类型。Web 层据此翻译成对用户可读的错误。"""

from __future__ import annotations


class SpeechCompareError(Exception):
    """所有业务异常的基类。"""


class BadAudioError(SpeechCompareError):
    """音频无法解码、为空、超限或格式不支持 —— 对应 HTTP 400。"""


class ProviderError(SpeechCompareError):
    """提供方调用失败。retryable 决定 core 是否重试一次。"""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable
