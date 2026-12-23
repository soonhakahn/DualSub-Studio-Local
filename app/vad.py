"""에너지 기반 VAD(Voice Activity Detection) 청킹.

시스템 소리(WASAPI 루프백)를 짧은 프레임(30ms)으로 나누어 RMS 에너지로 말소리 구간을 찾고,
1.5~4초 길이의 자막 단위 오디오 조각(numpy float32 모노)으로 잘라 낸다.

원칙
- 적응형 잡음 바닥(noise floor): 조용한 구간의 RMS 를 추적해 배경음(음악·팬 소리)과 말소리를 구분.
- 조각 간 겹침(overlap) 없음: 방출한 지점 이후의 샘플만 다음 조각에 들어간다.
- 말이 끊기지 않고 계속되면 max_chunk_sec 에서 강제로 자른다.
- silence_end_sec 이상 조용하면 조각을 마무리한다.
- 아주 짧은 감탄사("Yes." 등)는 min_emit_sec 이상이면 버리지 않는다.

Qt·오디오 라이브러리 의존이 없어 리눅스 단위 테스트에서 그대로 검증할 수 있다.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

import numpy as np


@dataclass
class VADConfig:
    sample_rate: int = 48000
    frame_ms: int = 30
    min_chunk_sec: float = 1.5       # 목표 최소 길이(짧으면 패딩 없이 그대로 방출)
    max_chunk_sec: float = 4.0       # 최대 길이 — 넘으면 강제 분할
    min_emit_sec: float = 0.5        # 이보다 짧은 소리는 버림(기침·클릭 등)
    silence_end_sec: float = 0.45    # 이만큼 조용하면 문장 끝으로 판단
    pre_roll_sec: float = 0.20       # 말 시작 직전 소리까지 살짝 포함
    speech_ratio: float = 3.2        # threshold = noise_floor * speech_ratio
    min_rms: float = 0.0045          # 절대 최소 임계값 (float32 -1..1 기준)
    max_noise_floor: float = 0.02    # 배경음이 매우 클 때 잡음 바닥 상한
    sensitivity: float = 1.0         # 1.0 기본, >1 더 민감(작은 소리도 잡음), <1 둔감
    adaptive: bool = True

    def __post_init__(self) -> None:
        self.frame_ms = max(10, min(100, int(self.frame_ms)))
        self.min_chunk_sec = float(self.min_chunk_sec)
        self.max_chunk_sec = max(self.min_chunk_sec + 0.25, float(self.max_chunk_sec))
        self.min_emit_sec = max(0.1, min(self.min_chunk_sec, float(self.min_emit_sec)))
        self.silence_end_sec = max(0.1, float(self.silence_end_sec))
        self.pre_roll_sec = max(0.0, float(self.pre_roll_sec))
        self.sensitivity = max(0.2, float(self.sensitivity))


def frame_rms(frame: np.ndarray) -> float:
    """프레임의 RMS 에너지."""
    if frame.size == 0:
        return 0.0
    f = frame.astype(np.float64, copy=False)
    mean_sq = float(np.mean(f * f))
    if mean_sq <= 0.0:
        return 0.0
    return float(math.sqrt(mean_sq))


class VADChunker:
    """오디오 블록을 feed() 하고, 말이 끝난 자막 단위 조각을 돌려받는다."""

    def __init__(self, config: Optional[VADConfig] = None):
        self.cfg = config or VADConfig()
        sr = self.cfg.sample_rate
        self.frame_len = max(1, int(round(sr * self.cfg.frame_ms / 1000.0)))
        self.frame_sec = self.frame_len / float(sr)
        self.pre_roll_frames = int(round(self.cfg.pre_roll_sec / self.frame_sec))
        self.silence_end_frames = max(1, int(round(self.cfg.silence_end_sec / self.frame_sec)))
        self.min_emit_frames = max(1, int(round(self.cfg.min_emit_sec / self.frame_sec)))
        self.max_frames = max(1, int(round(self.cfg.max_chunk_sec / self.frame_sec)))
        self.min_frames = max(1, int(round(self.cfg.min_chunk_sec / self.frame_sec)))

        self._pending = np.zeros(0, dtype=np.float32)
        self._preroll: Deque[np.ndarray] = deque(maxlen=max(1, self.pre_roll_frames))
        self._frames: List[np.ndarray] = []
        self._voice_flags: List[bool] = []
        self._silence_run = 0
        self._in_speech = False
        self._noise_floor: Optional[float] = None
        self._frame_count = 0
        self._chunks_emitted = 0

    # ------------------------------------------------------------------ 상태
    @property
    def noise_floor(self) -> float:
        return self._noise_floor if self._noise_floor is not None else 0.0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def chunks_emitted(self) -> int:
        return self._chunks_emitted

    def threshold(self) -> float:
        nf = self._noise_floor or 0.0
        base = max(self.cfg.min_rms, nf * self.cfg.speech_ratio)
        thr = base / max(0.2, self.cfg.sensitivity)
        # 아무리 둔감해도 절대 하한은 지킨다.
        return max(self.cfg.min_rms * 0.4, thr)

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._preroll.clear()
        self._frames.clear()
        self._voice_flags.clear()
        self._silence_run = 0
        self._in_speech = False

    # ------------------------------------------------------------------ 공개 API
    def feed(self, samples: np.ndarray) -> List[np.ndarray]:
        """float32 모노 샘플 블록을 넣고, 이번에 완성된 조각들을 돌려받는다."""
        if samples is None or len(samples) == 0:
            return []
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if self._pending.size:
            x = np.concatenate([self._pending, x])
        out: List[np.ndarray] = []
        n = len(x) // self.frame_len
        for i in range(n):
            frame = x[i * self.frame_len:(i + 1) * self.frame_len]
            chunk = self._process_frame(frame)
            if chunk is not None:
                out.append(chunk)
        self._pending = x[n * self.frame_len:].copy()
        return out

    def flush(self) -> List[np.ndarray]:
        """녹음을 멈출 때 남아 있는 소리를 한 조각으로 마무리한다."""
        out: List[np.ndarray] = []
        if self._pending.size >= self.frame_len // 2:
            pad = np.zeros(self.frame_len - self._pending.size, dtype=np.float32)
            frame = np.concatenate([self._pending, pad[: max(0, self.frame_len - self._pending.size)]])
            chunk = self._process_frame(frame)
            if chunk is not None:
                out.append(chunk)
        self._pending = np.zeros(0, dtype=np.float32)
        if self._in_speech and self._frames:
            chunk = self._finalize()
            if chunk is not None:
                out.append(chunk)
        self.reset()
        return out

    # ------------------------------------------------------------------ 내부
    def _update_noise_floor(self, rms: float) -> None:
        if not self.cfg.adaptive:
            return
        rms_clamped = min(rms, self.cfg.max_noise_floor)
        if self._noise_floor is None:
            self._noise_floor = rms_clamped
            return
        # 조용한 구간이 이어질 때만 천천히 따라간다(말소리가 잡음을 끌어올리지 않게).
        if rms < self.threshold():
            self._noise_floor = 0.95 * self._noise_floor + 0.05 * rms_clamped
            # 너무 낮아지면 절반의 min_rms 아래로는 내려가지 않게.
            floor_min = self.cfg.min_rms * 0.15
            if self._noise_floor < floor_min:
                self._noise_floor = floor_min
        self._noise_floor = min(self._noise_floor, self.cfg.max_noise_floor)

    def _process_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        self._frame_count += 1
        rms = frame_rms(frame)
        thr = self.threshold()
        is_voice = rms >= thr
        if not is_voice:
            self._update_noise_floor(rms)

        if not self._in_speech:
            self._preroll.append(frame.copy())
            if not is_voice:
                return None
            # 말 시작 — 프리롤을 포함해 버퍼 시작
            self._in_speech = True
            self._frames = [f.copy() for f in self._preroll]
            self._voice_flags = [frame_rms(f) >= thr for f in self._frames]
            self._voice_flags[-1] = True
            self._silence_run = 0
            self._preroll.clear()
            return self._maybe_force_split()

        # 말 진행 중
        self._frames.append(frame.copy())
        self._voice_flags.append(is_voice)
        if is_voice:
            self._silence_run = 0
        else:
            self._silence_run += 1

        if self._silence_run >= self.silence_end_frames:
            return self._finalize()
        return self._maybe_force_split()

    def _maybe_force_split(self) -> Optional[np.ndarray]:
        if len(self._frames) >= self.max_frames:
            return self._finalize(force=True)
        return None

    def _trim_trailing_silence(self) -> List[np.ndarray]:
        """말소리 뒤의 긴 꼬리 무음은 잘라낸다. (약 0.09초의 여운은 남김)"""
        frames = self._frames
        flags = self._voice_flags
        keep_tail = 3
        total = len(frames)
        trailing = 0
        i = total - 1
        while i >= 0 and not flags[i]:
            trailing += 1
            i -= 1
        trim = max(0, trailing - keep_tail)
        end = total - trim
        if end <= 0:
            end = min(total, keep_tail)
        return frames[:end]

    def _finalize(self, force: bool = False) -> Optional[np.ndarray]:
        frames = self._trim_trailing_silence()
        self._in_speech = False
        self._silence_run = 0
        self._frames = []
        self._voice_flags = []
        if not frames:
            return None
        chunk = np.concatenate(frames).astype(np.float32, copy=False)
        # 너무 짧은 소리(효과음·클릭 등)는 버린다.
        if len(chunk) < self.min_emit_frames * self.frame_len * 0.9:
            return None
        self._chunks_emitted += 1
        return chunk


def chunk_duration_sec(chunk: np.ndarray, sample_rate: int) -> float:
    return len(chunk) / float(sample_rate)
