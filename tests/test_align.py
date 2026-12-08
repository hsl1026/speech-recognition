import pytest

from speech_compare.core.align import align
from speech_compare.core.models import Segment, Transcript


def _tr(text: str, *segs: tuple[float, float, str]) -> Transcript:
    return Transcript(
        text=text,
        segments=[Segment(start=s, end=e, text=t) for s, e, t in segs],
    )


def test_align_by_time_overlap():
    base = _tr("你好", (0.0, 5.0, "你好"))
    other = _tr("你好呀", (0.2, 4.8, "你好呀"))
    rows = align(base, {"x": other})
    assert len(rows) == 1
    assert rows[0].baseline_text == "你好"
    assert rows[0].others["x"] == "你好呀"


def test_align_multiple_segments_picks_overlapping():
    base = _tr("一二", (0.0, 2.0, "一"), (2.0, 4.0, "二"))
    other = _tr("一X二Y", (0.1, 1.9, "一X"), (2.1, 3.9, "二Y"))
    rows = align(base, {"x": other})
    assert [r.others["x"] for r in rows] == ["一X", "二Y"]


def test_align_fallback_single_row():
    base = Transcript(text="你好世界")
    rows = align(base, {"x": Transcript(text="你好")})
    assert len(rows) == 1
    assert rows[0].baseline_text == "你好世界"
    assert rows[0].others["x"] == "你好"


def test_align_other_without_segments_slices_by_ratio():
    base = _tr("前半后半", (0.0, 5.0, "前半"), (5.0, 10.0, "后半"))
    other = Transcript(text="ABCD")
    rows = align(base, {"x": other})
    assert rows[0].others["x"] == "AB"
    assert rows[1].others["x"] == "CD"


def test_align_partial_overlap_falls_back_to_best():
    base = _tr("甲", (0.0, 2.0, "甲"), (8.0, 10.0, "乙"))
    other = _tr("X", (0.1, 2.1, "X"))
    rows = align(base, {"x": other})
    assert rows[0].others["x"] == "X"
    # 第二个基准段没有任何重叠，退化为按比例切全文
    assert rows[1].others["x"] == ""
