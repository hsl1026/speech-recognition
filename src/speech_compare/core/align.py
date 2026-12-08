"""分段对齐：把基准的分段作为行，按时间重叠取其它提供方对应的文本。"""

from __future__ import annotations

from .models import AlignmentRow, Segment, Transcript

MIN_OVERLAP_SECONDS = 0.3


def _overlap(a: Segment, b: Segment) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def _slice_by_ratio(text: str, start: float, end: float, total: float) -> str:
    """对比方没有时间戳时，按基准段的相对位置切它的全文。"""
    if not text or total <= 0:
        return text
    length = len(text)
    lo = max(0, min(length, int(round(length * start / total))))
    hi = max(lo, min(length, int(round(length * end / total))))
    return text[lo:hi]


def _text_for_window(
    transcript: Transcript, start: float, end: float, total: float
) -> str:
    if not transcript.segments:
        return _slice_by_ratio(transcript.text, start, end, total)

    window = Segment(start=start, end=end, text="")
    picked = [s for s in transcript.segments if _overlap(window, s) > MIN_OVERLAP_SECONDS]
    if not picked:
        # 重叠不足时取重叠最大的那一段，避免整行空白
        scored = sorted(transcript.segments, key=lambda s: _overlap(window, s), reverse=True)
        if scored and _overlap(window, scored[0]) > 0:
            picked = [scored[0]]
    if not picked:
        return _slice_by_ratio(transcript.text, start, end, total)
    picked.sort(key=lambda s: s.start)
    return "".join(s.text for s in picked)


def align(baseline: Transcript, others: dict[str, Transcript]) -> list[AlignmentRow]:
    """生成对齐表。基准没有分段时退化为单行全文对比。"""
    if not baseline.segments:
        return [
            AlignmentRow(
                start=0.0,
                end=0.0,
                baseline_text=baseline.text,
                others={name: tr.text for name, tr in others.items()},
            )
        ]

    total = max((s.end for s in baseline.segments), default=0.0) or float(
        len(baseline.segments)
    )
    rows: list[AlignmentRow] = []
    for segment in baseline.segments:
        rows.append(
            AlignmentRow(
                start=round(segment.start, 3),
                end=round(segment.end, 3),
                baseline_text=segment.text,
                others={
                    name: _text_for_window(tr, segment.start, segment.end, total)
                    for name, tr in others.items()
                },
            )
        )
    return rows
