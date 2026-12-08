import wave
from pathlib import Path

import numpy as np
import pytest

from speech_compare.core.audio import (
    TARGET_RATE,
    Chunk,
    convert,
    energy_curve,
    plan_chunks,
    probe,
    read_pcm,
    sha256_file,
    split,
)
from speech_compare.core.errors import BadAudioError


def _wav_info(path: Path) -> tuple[int, int]:
    with wave.open(str(path)) as handle:
        return handle.getframerate(), handle.getnchannels()


def test_probe_duration(silence_wav):
    meta = probe(silence_wav)
    assert meta.duration_seconds == pytest.approx(1.0, rel=1e-2)
    assert meta.sample_rate == 16000
    assert meta.channels == 1


def test_convert_to_16k_mono(tmp_dir):
    # 先造一个 8k 立体声文件，再验证统一成 16k 单声道
    from conftest import write_wav

    src = write_wav(tmp_dir / "8k.wav", seconds=0.5, rate=8000, channels=2)
    out = convert(src, tmp_dir / "out.wav")
    assert _wav_info(out) == (16000, 1)


def test_convert_bad_file_raises(tmp_dir):
    bad = tmp_dir / "bad.wav"
    bad.write_bytes(b"not an audio file at all")
    with pytest.raises(BadAudioError):
        convert(bad, tmp_dir / "out.wav")


def test_read_pcm_shape(silence_wav):
    pcm = read_pcm(silence_wav)
    assert pcm.dtype == np.int16
    assert pcm.size == pytest.approx(TARGET_RATE, rel=1e-2)


def test_plan_chunks_fixed_when_no_silence():
    chunks = plan_chunks(130.0, max_seconds=60.0, energy=None)
    assert [(c.start, c.end) for c in chunks] == [(0.0, 60.0), (60.0, 120.0), (120.0, 130.0)]


def test_plan_chunks_silence_split():
    energy = [1.0] * 600
    energy[291] = 0.0  # 58.2s 处最安静
    chunks = plan_chunks(120.0, max_seconds=60.0, energy=energy)
    assert 58.0 <= chunks[0].end <= 60.0
    assert chunks[0].start == 0.0


def test_plan_chunks_no_limit():
    chunks = plan_chunks(600.0, max_seconds=None)
    assert len(chunks) == 1 and chunks[0].end == pytest.approx(600.0)


def test_plan_chunks_merges_tiny_tail():
    chunks = plan_chunks(60.1, max_seconds=60.0)
    assert len(chunks) == 1
    assert chunks[0].end == pytest.approx(60.1)


def test_plan_chunks_zero_duration():
    assert plan_chunks(0.0, max_seconds=60.0) == []


def test_split_writes_files(silence_wav, tmp_dir):
    files = split(silence_wav, plan_chunks(1.0, max_seconds=0.4), tmp_dir / "seg")
    assert len(files) == 3
    assert all(f.exists() for f in files)
    assert files[0].name == "seg_000.wav"


def test_energy_curve_monotonic_for_silence(silence_wav):
    curve = energy_curve(read_pcm(silence_wav))
    assert curve and all(value == 0.0 for value in curve)


def test_sha256_stable(silence_wav):
    assert sha256_file(silence_wav) == sha256_file(silence_wav)
    assert len(sha256_file(silence_wav)) == 64


def test_chunk_seconds():
    assert Chunk(1.0, 3.5).seconds == 2.5
