"""对比指标：归一化、字/词错误率、字符级 diff。

全部是纯函数，不做 I/O，便于单测与复用。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from .models import DiffOp

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_NON_WORD_RE = re.compile(r"[^\w\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CN_NUM_RE = re.compile(r"[零〇一二两三四五六七八九十百千]+")

_CN_DIGIT = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}


@dataclass(frozen=True)
class ErrorRate:
    """一次编辑距离比对的完整结果。value 为 None 表示参考文本为空、无法计分。"""

    value: float | None
    hits: int
    substitutions: int
    deletions: int
    insertions: int
    ref_len: int


def is_cjk(text: str) -> bool:
    """文本里是否含有需要按字计分的中日韩字符。"""
    return bool(_CJK_RE.search(text or ""))


def _cn2num(token: str) -> str | None:
    """中文数字转阿拉伯数字；无法解析时返回 None（保持原样）。"""
    if all(ch in _CN_DIGIT for ch in token):
        return "".join(str(_CN_DIGIT[ch]) for ch in token)
    total = 0
    current = 0
    for ch in token:
        if ch in _CN_DIGIT:
            current = _CN_DIGIT[ch]
        elif ch in _CN_UNIT:
            total += (current or 1) * _CN_UNIT[ch]
            current = 0
        else:
            return None
    return str(total + current)


def normalize(
    text: str,
    *,
    lang: str = "zh",
    strip_punct: bool = True,
    unify_digits: bool = True,
) -> str:
    """面向比对的归一化：全半角统一、去空白、转小写、（可选）去标点与数字统一。"""
    result = unicodedata.normalize("NFKC", text or "").lower()
    result = re.sub(r"\s+", "", result)
    if strip_punct:
        result = _NON_WORD_RE.sub("", result)
    if unify_digits:
        result = _CN_NUM_RE.sub(lambda m: _cn2num(m.group(0)) or m.group(0), result)
    return result


def _words(text: str, *, strip_punct: bool = True) -> list[str]:
    """英文词切分：标点转空格后按空白切。"""
    value = unicodedata.normalize("NFKC", text or "").lower()
    if strip_punct:
        value = _NON_WORD_RE.sub(" ", value)
    return [w for w in value.split() if w]


def _counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """返回 (hits, subs, dels, ins)：一维滚动 DP，回溯隐式记录在元组里。"""
    n, m = len(ref), len(hyp)
    # 单元格 = (代价, 替换数, 删除数, 插入数)；ref 为空时全是插入
    prev: list[tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur: list[tuple[int, int, int, int] | None] = [(i, 0, i, 0)] + [None] * m
        ref_item = ref[i - 1]
        for j in range(1, m + 1):
            if ref_item == hyp[j - 1]:
                cur[j] = prev[j - 1]
                continue
            sub, dele, ins = prev[j - 1], prev[j], cur[j - 1]
            assert sub is not None and dele is not None and ins is not None
            cur[j] = min(
                (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
            )
        prev = cur  # type: ignore[assignment]
    cost, subs, dels, ins = prev[m]  # type: ignore[misc]
    hits = max(0, n - subs - dels)
    return hits, subs, dels, ins


def _rate(
    ref_items: list[str], hyp_items: list[str], ref_text: str, hyp_text: str
) -> ErrorRate:
    if not ref_text and not hyp_text:
        return ErrorRate(0.0, 0, 0, 0, 0, 0)
    if not ref_text:
        # 参考为空、识别有内容：不把它算成 100% 错误，而是不给分
        return ErrorRate(None, 0, 0, 0, len(hyp_items), 0)
    hits, subs, dels, ins = _counts(ref_items, hyp_items)
    value = (subs + dels + ins) / len(ref_items)
    return ErrorRate(value, hits, subs, dels, ins, len(ref_items))


def cer(ref: str, hyp: str, **kwargs) -> ErrorRate:
    """字错误率：中文按字符，英文也可用于字母级比较。"""
    strip_punct = kwargs.pop("strip_punct", True)
    unify_digits = kwargs.pop("unify_digits", True)
    lang = kwargs.pop("lang", "zh")
    r = normalize(ref, lang=lang, strip_punct=strip_punct, unify_digits=unify_digits)
    h = normalize(hyp, lang=lang, strip_punct=strip_punct, unify_digits=unify_digits)
    return _rate(list(r), list(h), r, h)


def wer(ref: str, hyp: str, *, strip_punct: bool = True) -> ErrorRate:
    """词错误率：按空白分词后比较，适合英文；中文没有空格时退化为按字。"""
    r_words = _words(ref, strip_punct=strip_punct)
    h_words = _words(hyp, strip_punct=strip_punct)
    r_text = "".join(r_words)
    h_text = "".join(h_words)
    return _rate(r_words, h_words, r_text, h_text)


def weighted_error_rate(pairs: list[tuple[str, str]]) -> ErrorRate:
    """长文本按段计分后按参考长度加权平均，避免超长文本的 O(n·m) 卡顿。"""
    total_ref = 0
    hits = subs = dels = ins = 0
    for ref, hyp in pairs:
        r = cer(ref, hyp)
        total_ref += r.ref_len
        hits += r.hits
        subs += r.substitutions
        dels += r.deletions
        ins += r.insertions
    if total_ref == 0:
        return ErrorRate(0.0, 0, 0, 0, 0, 0)
    return ErrorRate((subs + dels + ins) / total_ref, hits, subs, dels, ins, total_ref)


def diff_ops(ref: str, hyp: str, *, normalize_text: bool = True, **kwargs) -> list[DiffOp]:
    """字符级 diff。normalize_text=True 时先做归一化，保证高亮位置与计分口径一致。"""
    if normalize_text:
        strip_punct = kwargs.pop("strip_punct", True)
        unify_digits = kwargs.pop("unify_digits", True)
        lang = kwargs.pop("lang", "zh")
        a = normalize(ref, lang=lang, strip_punct=strip_punct, unify_digits=unify_digits)
        b = normalize(hyp, lang=lang, strip_punct=strip_punct, unify_digits=unify_digits)
    else:
        a, b = ref, hyp
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    ops: list[DiffOp] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        ops.append(DiffOp(op=tag, ref=a[i1:i2], hyp=b[j1:j2]))  # type: ignore[arg-type]
    return ops


def primary_error_rate(ref: str, hyp: str, *, lang: str | None = None) -> ErrorRate:
    """按文本语言选主指标：中文用 CER，英文用 WER。"""
    use_cjk = is_cjk(ref) if lang is None else lang.startswith("zh")
    return cer(ref, hyp) if use_cjk else wer(ref, hyp)
