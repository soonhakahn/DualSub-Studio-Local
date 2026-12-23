"""자막 텍스트 정리와 중복 제거 유틸리티 (Qt 의존 없음 → 단위 테스트 가능)."""
from __future__ import annotations

import difflib
import re
from collections import deque
from typing import Deque

_WS_RE = re.compile(r"\s+")
_BRACKET_RE = re.compile(r"\[[^\]]{1,40}\]|\([^)]{1,40}\)|\*[^*]{1,40}\*")
_SPEAKER_RE = re.compile(r"^\s*(?:>>|>>>|-)\s*")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]")

# Whisper가 무음/짧은 소리에서 자주 지어내는 환각 문장들
_HALLUCINATIONS = {
    "thank you", "thanks", "thank you very much", "thanks for watching",
    "thanks for watching!", "thank you for watching", "please subscribe",
    "subscribe", "bye", "bye bye", "you", "yeah", "um", "uh",
    "music", "applause", "laughter", "silence", "blank audio",
    "subtitles by the amara.org community", "transcribed by",
}


def speech_language(text: str, mode: str, detected: str = "") -> str:
    """Manual selection wins. Use script for clear mismatches, Whisper for mixed speech."""
    if mode in ("ko", "en"):
        return mode
    hangul = len(re.findall(r"[가-힣ㄱ-ㅎㅏ-ㅣ]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if hangul and not latin:
        return "ko"
    if detected in ("ko", "en") and (hangul or not latin):
        return detected
    if hangul:
        return "ko" if hangul * 2 >= latin else "en"
    if latin and detected in ("", "ko", "en"):
        return "en"
    return ""


def normalize_text(text: str) -> str:
    """대소문자·문장부호·여백을 제거해 비교하기 쉬운 형태로 만든다."""
    s = (text or "").lower()
    s = re.sub(r"[^0-9a-z가-힣\s]", " ", s)
    return _WS_RE.sub(" ", s).strip()


def clean_subtitle(text: str) -> str:
    """Whisper 출력에서 군더더기(무대 지시, 화자 표시, 줄바꿈)를 정리한다."""
    s = (text or "").strip()
    if not s:
        return ""
    s = _BRACKET_RE.sub(" ", s)
    lines = []
    for line in s.splitlines():
        line = _SPEAKER_RE.sub("", line).strip()
        if line:
            lines.append(line)
    s = " ".join(lines)
    s = _WS_RE.sub(" ", s).strip()
    # "I I" 같은 즉시 반복 제거
    s = re.sub(r"\b(\w{1,12})\s+\1\b", r"\1", s, flags=re.IGNORECASE)
    return s.strip(" \"'")


def is_hallucination(text: str) -> bool:
    """짧은 무음 구간에서 Whisper가 지어내는 상투 문구인지 판별한다."""
    n = normalize_text(text)
    if not n:
        return True
    if n in _HALLUCINATIONS:
        return True
    if len(n) <= 12 and any(n.startswith(h) for h in ("thank you", "thanks for watching", "subscribe")):
        return True
    return False


def is_near_duplicate(a: str, b: str, threshold: float = 0.88) -> bool:
    """두 문장이 사실상 같은 말인지(겹침·환각 반복) 판별한다."""
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    shorter, longer = sorted((na, nb), key=len)
    if len(shorter) >= 6 and shorter in longer:
        return True
    return difflib.SequenceMatcher(None, na, nb).ratio() >= threshold


class DedupeFilter:
    """최근 N개 전사 결과와 겹치는 자막을 걸러낸다 (연속 중복 업로드 방지)."""

    def __init__(self, window: int = 3, threshold: float = 0.88):
        self.window = max(1, int(window))
        self.threshold = threshold
        self._recent: Deque[str] = deque(maxlen=self.window)

    def is_duplicate(self, text: str) -> bool:
        if not normalize_text(text):
            return True
        return any(is_near_duplicate(text, prev, self.threshold) for prev in self._recent)

    def accept(self, text: str) -> bool:
        """새 문장이면 기록하고 True, 중복이면 False."""
        if self.is_duplicate(text):
            return False
        self._recent.append(text)
        return True

    def reset(self) -> None:
        self._recent.clear()


def looks_like_wrong_language(text: str, expect_english: bool = True) -> bool:
    """영어 자막 자리에 한자·가나·한글이 과하게 섞였는지(오인식) 확인한다."""
    if not expect_english:
        return False
    letters = re.findall(r"[A-Za-z]", text)
    cjk = _CJK_RE.findall(text)
    if not letters and cjk:
        return True
    if cjk and len(cjk) > len(letters):
        return True
    return False


def truncate(text: str, limit: int = 80) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
