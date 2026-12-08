"""共享夹具。

注意：不使用 pytest 内置的 tmp_path —— 本机受约束环境里用户临时目录中的
`pytest-of-*` 目录可能不可读写。这里自己在用户临时目录下建唯一目录并清理。
"""

from __future__ import annotations

import math
import shutil
import struct
import tempfile
import uuid
import wave
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def _session_dir() -> Path:
    # 不用 tempfile.mkdtemp：它以 0700 建目录，在本机受约束环境下会导致子目录不可写
    base = Path(tempfile.gettempdir()) / f"speech-cmp-{uuid.uuid4().hex[:8]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


@pytest.fixture
def tmp_dir(_session_dir: Path) -> Path:
    """每个用例一个独立目录，替代 tmp_path。"""
    path = _session_dir / f"case-{uuid.uuid4().hex[:8]}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def write_wav(
    path: Path,
    *,
    seconds: float = 1.0,
    rate: int = 16000,
    freq: float = 440.0,
    amplitude: float = 0.3,
    channels: int = 1,
) -> Path:
    """写一个 16-bit PCM wav。freq=0 时输出静音。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    total = int(seconds * rate)
    for i in range(total):
        value = amplitude * math.sin(2 * math.pi * freq * i / rate) if freq else 0.0
        sample = struct.pack("<h", int(max(-1.0, min(1.0, value)) * 32767))
        frames += sample * channels
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(frames))
    return path


@pytest.fixture
def wav_fixture(tmp_dir: Path) -> Path:
    return write_wav(tmp_dir / "tone.wav", seconds=1.0, freq=440.0)


@pytest.fixture
def silence_wav(tmp_dir: Path) -> Path:
    return write_wav(tmp_dir / "silence.wav", seconds=1.0, freq=0.0)


@pytest.fixture
def settings(tmp_dir: Path):
    from speech_compare.core.config import Settings

    return Settings(
        _env_file=None,
        data_dir=tmp_dir / "data",
        whisper_model_dir=str(tmp_dir / "models"),
    )
