"""Tests for card formatting fixes: block splitting and MEDIA directive stripping."""

from __future__ import annotations

from hermes_lark_streaming.cardkit.builder import build_complete_card
from hermes_lark_streaming.controller import _strip_media_for_card
from hermes_lark_streaming.streaming.segments import Segment, SegmentType


def _answer_seg(text: str) -> Segment:
    seg = Segment(SegmentType.ANSWER, "answer_0")
    seg.text = text
    return seg


def test_answer_blocks_split_lists_from_paragraphs() -> None:
    text = "段落一\n\n- 项一\n- 项二\n\n**粗体** 段落\n\n结尾"
    card = build_complete_card(
        segments=[_answer_seg(text)],
        all_tool_steps=[],
        footer_enabled=False,
    )
    contents = [el["content"] for el in card["body"]["elements"] if el.get("tag") == "markdown"]

    list_elements = [c for c in contents if "- 项二" in c]
    assert len(list_elements) == 1
    assert "**粗体**" not in list_elements[0]

    bold_elements = [c for c in contents if "**粗体**" in c]
    assert len(bold_elements) == 1
    assert "- 项二" not in bold_elements[0]

    concatenated = "".join(contents)
    for piece in ("段落一", "- 项一", "- 项二", "**粗体** 段落", "结尾"):
        assert piece in concatenated


def test_fenced_code_block_kept_whole() -> None:
    answer = "前言\n\n```python\na = 1\n\nb = 2\n```\n\n后记"
    card = build_complete_card(
        segments=[_answer_seg(answer)],
        all_tool_steps=[],
        footer_enabled=False,
    )
    contents = [el["content"] for el in card["body"]["elements"] if el.get("tag") == "markdown"]

    fence_elements = [c for c in contents if "```python" in c]
    assert len(fence_elements) == 1
    fence_el = fence_elements[0]
    assert "a = 1" in fence_el
    assert "b = 2" in fence_el
    assert fence_el.endswith("\n```")


def test_strip_media_for_card() -> None:
    raw = "文字\n\nMEDIA:/tmp/a.zip\nMEDIA:/tmp/b.md\n"
    cleaned = _strip_media_for_card(raw)
    assert "MEDIA:" not in cleaned
    assert "/tmp/a.zip" not in cleaned
    assert "/tmp/b.md" not in cleaned
    assert "文字" in cleaned

    plain = "普通文本\n没有媒体指令"
    assert _strip_media_for_card(plain) == plain
