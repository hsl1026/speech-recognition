"""领域模型：Web 层、指标层、提供方之间唯一的交换格式。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, computed_field, model_validator

Status = Literal["ok", "failed", "skipped"]
SourceKind = Literal["upload", "record", "url"]


class Segment(BaseModel):
    start: float = 0.0
    end: float = 0.0
    text: str = ""


class Transcript(BaseModel):
    text: str
    segments: list[Segment] = Field(default_factory=list)
    language: str | None = None


class ProviderResult(BaseModel):
    provider: str
    status: Status
    transcript: Transcript | None = None
    latency_ms: int = 0
    audio_seconds: float = 0.0
    chunks: int = 1
    error: str | None = None
    raw: dict | None = None

    @model_validator(mode="after")
    def _ok_needs_transcript(self) -> "ProviderResult":
        if self.status == "ok" and self.transcript is None:
            raise ValueError("status=ok 时必须提供 transcript")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rtf(self) -> float:
        if self.audio_seconds <= 0:
            return 0.0
        return round(self.latency_ms / 1000.0 / self.audio_seconds, 3)


class DiffOp(BaseModel):
    op: Literal["equal", "replace", "delete", "insert"]
    ref: str = ""
    hyp: str = ""


class PairComparison(BaseModel):
    """某个引擎的识别结果与录音源文本的对比计分。"""

    provider: str
    cer: float | None = None
    wer: float | None = None
    hits: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    ref_len: int = 0
    diff: list[DiffOp] = Field(default_factory=list)


class AlignmentRow(BaseModel):
    start: float = 0.0
    end: float = 0.0
    anchor_text: str = ""
    others: dict[str, str] = Field(default_factory=dict)


class AudioInfo(BaseModel):
    filename: str
    source: SourceKind
    duration_seconds: float
    sample_rate: int = 16000
    channels: int = 1
    format: str = "wav"
    sha256: str = ""


class ComparisonReport(BaseModel):
    job_id: str
    audio: AudioInfo
    reference_text: str = ""
    language: str | None = None
    results: list[ProviderResult] = Field(default_factory=list)
    comparisons: list[PairComparison] = Field(default_factory=list)
    alignment_anchor: str = ""
    alignment: list[AlignmentRow] = Field(default_factory=list)
