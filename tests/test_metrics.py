import pytest

from speech_compare.core.metrics import (
    cer,
    diff_ops,
    is_cjk,
    normalize,
    primary_error_rate,
    weighted_error_rate,
    wer,
)


def test_normalize_fullwidth_and_punct():
    assert normalize("你好，世界！", lang="zh") == "你好世界"
    assert normalize("ＡＢＣ １２３", lang="zh") == "abc123"


def test_normalize_keeps_punct_when_disabled():
    assert normalize("你好，世界", strip_punct=False) == "你好,世界"


def test_normalize_chinese_numbers():
    assert normalize("二零二四年") == "2024年"
    assert normalize("十五个") == "15个"
    assert normalize("一百零八") == "108"
    assert normalize("十") == "10"


def test_normalize_leaves_unknown_numerals():
    # 「千」前面没有数字时按 1 处理，但不会报错
    assert normalize("千万") == "1000万"


def test_is_cjk():
    assert is_cjk("你好")
    assert not is_cjk("hello")


def test_cer_perfect():
    r = cer("今天天气很好", "今天天气很好")
    assert (r.substitutions, r.deletions, r.insertions) == (0, 0, 0)
    assert r.value == 0.0
    assert r.hits == 6


def test_cer_deletion():
    r = cer("今天天气很好", "今天天气好")
    assert r.deletions == 1 and r.substitutions == 0 and r.insertions == 0
    assert r.value == pytest.approx(1 / 6)


def test_cer_insertion():
    r = cer("你好世界", "你好呀世界啊")
    assert r.insertions == 2 and r.substitutions == 0 and r.deletions == 0
    assert r.value == pytest.approx(2 / 4)


def test_cer_substitution():
    r = cer("你好世界", "你们世界")
    assert r.substitutions == 1 and r.deletions == 0 and r.insertions == 0
    assert r.value == pytest.approx(1 / 4)


def test_cer_ignores_punctuation_by_default():
    assert cer("你好，世界！", "你好世界").value == 0.0


def test_cer_empty_ref():
    assert cer("", "abc").value is None
    assert cer("", "").value == 0.0


def test_wer_english():
    r = wer("hello world", "hello word")
    assert r.substitutions == 1
    assert r.value == pytest.approx(0.5)


def test_wer_empty():
    assert wer("", "").value == 0.0
    assert wer("", "hello").value is None


def test_diff_ops_order():
    ops = diff_ops("abcd", "abd")
    assert ops[0].op == "equal"
    assert any(o.op == "delete" and o.ref == "c" for o in ops)


def test_diff_ops_classification():
    ops = diff_ops("你好世界", "你好呀世界啊")
    kinds = [o.op for o in ops]
    assert "insert" in kinds
    joined_ref = "".join(o.ref for o in ops)
    joined_hyp = "".join(o.hyp for o in ops)
    assert joined_ref == "你好世界"
    assert joined_hyp == "你好呀世界啊"


def test_weighted_error_rate():
    r = weighted_error_rate([("你好世界", "你好世界"), ("一二三四", "一二")])
    # 第一段 0/4，第二段 2/4 → 总 2/8
    assert r.value == pytest.approx(0.25)
    assert r.ref_len == 8


def test_primary_error_rate_picks_by_language():
    assert primary_error_rate("你好世界", "你好世界").value == 0.0
    assert primary_error_rate("hello world", "hello world").value == 0.0
    # 英文按词：多一个词 → 1/2
    assert primary_error_rate("hello world", "hello world again").value == pytest.approx(0.5)
