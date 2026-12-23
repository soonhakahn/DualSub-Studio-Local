"""화면 표시용 텍스트/HTML 포맷 (Qt 의존 없음 → 단위 테스트 가능)."""
from __future__ import annotations

import html
from typing import Any, Dict, List

from . import analyzer_rules

BACKEND_LABELS = {
    "free_local": "무료 기본 분석기(오프라인)",
    "ollama": "Ollama 로컬",
}

ENGINE_LABELS = {
    "ollama": "Ollama 로컬",
}

_LINK_STYLE = "color:#7CC4FF; text-decoration:underline;"


def _esc(value: Any) -> str:
    return html.escape(str(value or ""))


def dictionary_links_html(term: str) -> str:
    """단어 옆에 붙는 무료 사전·발음 링크 3종."""
    term = (term or "").strip()
    if not term:
        return ""
    links = analyzer_rules.dictionary_links(term)
    return (
        f'<a style="{_LINK_STYLE}" href="{_esc(links["naver"])}">Naver 사전</a>'
        ' · '
        f'<a style="{_LINK_STYLE}" href="{_esc(links["cambridge"])}">Cambridge</a>'
        ' · '
        f'<a style="{_LINK_STYLE}" href="{_esc(links["youglish"])}">YouGlish 발음</a>'
    )


def analysis_to_html(analysis: Dict[str, Any]) -> str:
    """분석 결과 dict → 오버레이/상세 패널용 HTML."""
    a = analysis or {}
    parts: List[str] = [
        '<div style="color:#E8ECF4; font-size:13px; line-height:150%;">'
    ]

    backend = str(a.get("backend") or "")
    head_bits = []
    if backend:
        head_bits.append(f"[{_esc(BACKEND_LABELS.get(backend, backend))}]")
    if a.get("difficulty"):
        head_bits.append(f"난이도 추정: <b>{_esc(a['difficulty'])}</b>")
    if a.get("fallback"):
        head_bits.append("무료 기본 분석기로 대체됨")
    if head_bits:
        parts.append(
            '<div style="color:#9AA4B2; font-size:11px;">' + " · ".join(head_bits) + "</div>"
        )

    if a.get("note"):
        parts.append(
            f'<div style="color:#FFB4A2; font-size:12px; margin-top:4px;">ℹ️ {_esc(a["note"])}</div>'
        )

    if a.get("summary_ko"):
        parts.append(
            f'<div style="margin-top:6px;"><span style="color:#9AA4B2;">해석</span> '
            f'{_esc(a["summary_ko"])}</div>'
        )

    vocab = a.get("vocab") or []
    if vocab:
        parts.append('<div style="margin-top:8px; color:#FFD166;"><b>핵심 단어·표현</b></div>')
        for item in vocab:
            term = str(item.get("term") or "")
            pos = str(item.get("part_of_speech") or "")
            meaning = str(item.get("meaning_ko") or "")
            nuance = str(item.get("nuance_ko") or "")
            ex_en = str(item.get("example_en") or "")
            ex_ko = str(item.get("example_ko") or "")
            block = ['<div style="margin-top:7px; padding:6px 8px; background-color:rgba(255,255,255,14); border-radius:6px;">']
            block.append(f'<span style="color:#FFD166; font-size:14px;"><b>{_esc(term)}</b></span>')
            if pos:
                block.append(f' <span style="color:#9AA4B2; font-size:11px;">[{_esc(pos)}]</span>')
            if meaning:
                block.append(f' — {_esc(meaning)}')
            if nuance:
                block.append(f'<div style="color:#C7D0DC; font-size:12px;">💡 {_esc(nuance)}</div>')
            if ex_en:
                block.append(f'<div style="font-size:12px;">예문: <i>{_esc(ex_en)}</i></div>')
            if ex_ko:
                block.append(f'<div style="color:#C7D0DC; font-size:12px;">{_esc(ex_ko)}</div>')
            block.append(f'<div style="font-size:11px; margin-top:2px;">{dictionary_links_html(term)}</div>')
            block.append("</div>")
            parts.append("".join(block))
    else:
        parts.append(
            '<div style="margin-top:8px; color:#9AA4B2;">추출된 핵심 단어·표현이 없습니다.</div>'
        )

    if a.get("grammar_note_ko"):
        parts.append(
            f'<div style="margin-top:8px;"><span style="color:#9AA4B2;">문법 힌트</span> '
            f'{_esc(a["grammar_note_ko"])}</div>'
        )

    parts.append("</div>")
    return "".join(parts)


def analysis_to_plain_text(analysis: Dict[str, Any]) -> str:
    """클립보드 복사·로그용 평문."""
    a = analysis or {}
    lines: List[str] = []
    if a.get("summary_ko"):
        lines.append(f"해석: {a['summary_ko']}")
    for item in a.get("vocab") or []:
        line = f"- {item.get('term', '')}"
        if item.get("part_of_speech"):
            line += f" [{item['part_of_speech']}]"
        if item.get("meaning_ko"):
            line += f": {item['meaning_ko']}"
        lines.append(line)
        if item.get("nuance_ko"):
            lines.append(f"    💡 {item['nuance_ko']}")
        if item.get("example_en"):
            lines.append(f"    예문: {item['example_en']}")
        if item.get("example_ko"):
            lines.append(f"    {item['example_ko']}")
    if a.get("grammar_note_ko"):
        lines.append(f"문법: {a['grammar_note_ko']}")
    if a.get("note"):
        lines.append(f"안내: {a['note']}")
    return "\n".join(lines)


def quiz_back_html(card: Dict[str, Any]) -> str:
    """복습 카드 뒷면 HTML."""
    parts = ['<div style="color:#E8ECF4; font-size:15px; line-height:160%;">']
    parts.append(f'<div style="color:#FFD166; font-size:18px;"><b>{_esc(card.get("back", ""))}</b></div>')
    if card.get("nuance"):
        parts.append(f'<div style="margin-top:8px; color:#C7D0DC;">💡 {_esc(card["nuance"])}</div>')
    example = card.get("example") or ()
    if example:
        parts.append(f'<div style="margin-top:8px;">예문: <i>{_esc(example)}</i></div>')
    if card.get("example_ko"):
        parts.append(f'<div style="color:#C7D0DC;">{_esc(card["example_ko"])}</div>')
    if card.get("kind") == "sentence" and card.get("front"):
        parts.append(
            f'<div style="margin-top:8px; font-size:12px; color:#9AA4B2;">'
            f"영어 문장: {_esc(card['front'])}</div>"
        )
    parts.append("</div>")
    return "".join(parts)
