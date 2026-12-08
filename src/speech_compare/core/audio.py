"""音频处理：解码、重采样、时长探测、切段计划与实际切片。

统一目标格式：16 kHz / 单声道 / 16-bit PCM wav。
解码用 PyAV（随 faster-whisper 一起安装），不依赖系统 ffmpeg 可执行文件。
"""

from __future__ import annotations

import hashlib
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import av
import numpy as np

from .errors import BadAudioError

TARGET_RATE = 16000
ENERGY_WINDOW_SECONDS = 0.2
MIN_CHUNK_SECONDS = 1.0
MIN_TAIL_SECONDS = 0.2


@dataclass(frozen=True)
class AudioMeta:
    duration_seconds: float
    sample_rate: int
    channels: int
    format: str


@dataclass(frozen=True)
class Chunk:
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return max(0.0, self.end - self.start)


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for data in iter(lambda: handle.read(block), b""):
            digest.update(data)
    return digest.hexdigest()


def _open(path: Path) -> av.container.InputContainer:
    try:
        return av.open(str(path))
    except (av.error.FFmpegError, OSError, ValueError) as exc:  # pragma: no cover - 依赖具体文件
        raise BadAudioError(f"无法解码音频：{exc}") from exc


def probe(path: Path) -> AudioMeta:
    """只读元数据探测时长，不解码整段音频。"""
    container = _open(path)
    try:
        if not container.streams.audio:
            raise BadAudioError("文件里没有音频轨")
        stream = container.streams.audio[0]
        duration = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = float(container.duration / av.time_base)
        if duration <= 0 and stream.frames:
            duration = stream.frames / float(stream.rate or TARGET_RATE)
        if duration <= 0:
            # 容器没有可靠时长信息，退化为解码计数
            duration = len(read_pcm(path)) / TARGET_RATE
        return AudioMeta(
            duration_seconds=round(duration, 3),
            sample_rate=int(stream.rate or TARGET_RATE),
            channels=int(stream.channels or 1),
            format=(container.format.name or path.suffix.lstrip(".") or "unknown").split(",")[0],
        )
    finally:
        container.close()


def read_pcm(path: Path) -> np.ndarray:
    """把任意音频解码成 16k 单声道 int16 数组。"""
    container = _open(path)
    frames: list[np.ndarray] = []
    try:
        if not container.streams.audio:
            raise BadAudioError("文件里没有音频轨")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=TARGET_RATE)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                frames.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            frames.append(out.to_ndarray().reshape(-1))
    finally:
        container.close()
    if not frames:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(frames).astype(np.int16, copy=False)


def write_pcm(samples: np.ndarray, dest: Path, rate: int = TARGET_RATE) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
    return dest


def convert(src: Path, dest: Path) -> Path:
    """解码并统一为 16k 单声道 wav。"""
    samples = read_pcm(src)
    if samples.size == 0:
        raise BadAudioError("音频为空")
    write_pcm(samples, dest)
    return dest


def energy_curve(samples: np.ndarray, window_seconds: float = ENERGY_WINDOW_SECONDS) -> list[float]:
    """按固定窗口计算 RMS 能量，用于挑选切点。"""
    size = max(1, int(window_seconds * TARGET_RATE))
    count = max(1, (samples.size + size - 1) // size)
    curve: list[float] = []
    for index in range(count):
        block = samples[index * size : (index + 1) * size]
        if block.size == 0:
            curve.append(0.0)
            continue
        curve.append(float(np.sqrt(np.mean(block.astype(np.float64) ** 2))))
    return curve


def _quietest(energy: Sequence[float], start: float, end: float) -> float:
    """在 [start, end] 区间内找能量最低的窗口，返回其时间点。"""
    if not energy:
        return end
    lo = max(0, math.ceil(start / ENERGY_WINDOW_SECONDS))
    hi = min(len(energy) - 1, math.floor(end / ENERGY_WINDOW_SECONDS))
    if hi < lo:
        return end
    best = lo
    for index in range(lo, hi + 1):
        if energy[index] < energy[best]:
            best = index
    return best * ENERGY_WINDOW_SECONDS


def plan_chunks(
    duration: float,
    max_seconds: float | None,
    energy: Sequence[float] | None = None,
) -> list[Chunk]:
    """决定切段方案。未超限或没有上限时整段返回。"""
    if duration <= 0:
        return []
    if max_seconds is None or duration <= max_seconds + 1e-6:
        return [Chunk(0.0, round(duration, 3))]

    chunks: list[Chunk] = []
    cursor = 0.0
    while duration - cursor > max_seconds + 1e-6:
        target = cursor + max_seconds
        if energy:
            cut = _quietest(energy, cursor + max_seconds * 0.85, min(target, duration))
            # 切点太靠前会让本段明显偏短，宁可按上限定长切
            if cut - cursor < max_seconds * 0.85 or cut >= duration:
                cut = target
        else:
            cut = target
        chunks.append(Chunk(round(cursor, 3), round(cut, 3)))
        cursor = cut
    tail = duration - cursor
    if tail >= MIN_TAIL_SECONDS - 1e-6:
        chunks.append(Chunk(round(cursor, 3), round(duration, 3)))
    elif chunks and tail > 0:
        # 尾巴太短，并入最后一段（超出上限 < 0.2s）
        last = chunks.pop()
        chunks.append(Chunk(last.start, round(duration, 3)))
    return [c for c in chunks if c.seconds > 0]


def split(src: Path, chunks: Iterable[Chunk], out_dir: Path, *, samples: np.ndarray | None = None) -> list[Path]:
    """按切段方案写出 seg_000.wav ... 返回文件路径列表。"""
    pcm = read_pcm(src) if samples is None else samples
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for index, chunk in enumerate(chunks):
        lo = int(chunk.start * TARGET_RATE)
        hi = int(chunk.end * TARGET_RATE)
        files.append(write_pcm(pcm[lo:hi], out_dir / f"seg_{index:03d}.wav"))
    return files


def merge_segments(segments: list[tuple[float, list]]) -> list:
    """把逐段识别的 segments 平移到全局时间轴（保留段内相对时间）。"""
    merged = []
    for offset, items in segments:
        for item in items:
            merged.append(
                type(item)(start=round(offset + item.start, 3), end=round(offset + item.end, 3), text=item.text)
            )
    return merged
