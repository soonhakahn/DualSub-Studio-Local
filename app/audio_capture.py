"""Windows WASAPI/마이크 및 macOS 네이티브 오디오 입력. 장치별 구현은 지연 로드한다."""
from __future__ import annotations

import select
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from .vad import VADChunker, VADConfig


class AudioCaptureError(RuntimeError):
    pass


def _import_pyaudio():
    try:
        import pyaudiowpatch as pyaudio  # type: ignore
        return pyaudio
    except Exception as exc:  # pragma: no cover - Windows 전용
        raise AudioCaptureError(
            "pyaudiowpatch 를 불러올 수 없습니다. setup.bat 으로 설치했는지 확인하세요. "
            f"({exc})"
        ) from exc


def list_loopback_devices() -> List[Dict]:
    """사용 가능한 WASAPI 루프백(출력 장치 미러) 목록을 돌려준다."""
    pyaudio = _import_pyaudio()
    p = pyaudio.PyAudio()
    try:
        default_name = ""
        try:
            wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            out_idx = wasapi.get("defaultOutputDevice", -1)
            if out_idx is not None and int(out_idx) >= 0:
                default_name = str(p.get_device_info_by_index(int(out_idx)).get("name", ""))
        except Exception:
            default_name = ""
        devices: List[Dict] = []
        for d in p.get_loopback_device_info_generator():
            name = str(d.get("name", ""))
            is_default = bool(default_name) and default_name in name
            devices.append(
                {
                    "index": int(d["index"]),
                    "name": name,
                    "default": is_default,
                    "sample_rate": int(round(float(d.get("defaultSampleRate", 48000)))),
                    "channels": int(d.get("maxInputChannels", 2)) or 2,
                }
            )
        # 기본 장치를 맨 위로
        devices.sort(key=lambda x: (not x["default"], x["index"]))
        return devices
    finally:
        p.terminate()


def resolve_capture_device(p, preferred_name: str = "") -> Dict:
    """pyAudio 인스턴스 p 안에서 캡처할 루프백 장치를 결정한다.

    1) preferred_name 이 주어지면 이름에 포함된 루프백 장치
    2) Windows 기본 출력 장치의 루프백
    3) 첫 번째 루프백 장치
    """
    pyaudio = _import_pyaudio()
    loopbacks = list(p.get_loopback_device_info_generator())
    if not loopbacks:
        raise AudioCaptureError(
            "WASAPI 루프백 장치를 찾지 못했습니다. 스피커나 헤드폰이 연결되어 있는지, "
            "Windows 소리 출력 장치가 활성화되어 있는지 확인하세요."
        )
    pref = (preferred_name or "").strip().lower()
    if pref:
        for d in loopbacks:
            if pref in str(d.get("name", "")).lower():
                return d

    try:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = p.get_device_info_by_index(int(wasapi_info["defaultOutputDevice"]))
        if not default_speakers.get("isLoopbackDevice", False):
            default_name = str(default_speakers.get("name", ""))
            for d in loopbacks:
                if default_name and default_name in str(d.get("name", "")):
                    return d
        elif default_speakers.get("isLoopbackDevice", False):
            return default_speakers
    except Exception:
        pass
    return loopbacks[0]


def _microphones(p) -> List[Dict]:
    host = p.get_host_api_info_by_type(_import_pyaudio().paWASAPI)
    devices = []
    for i in range(p.get_device_count()):
        d = p.get_device_info_by_index(i)
        if (d["hostApi"] == host["index"] and d["maxInputChannels"] > 0
                and not d.get("isLoopbackDevice")):
            devices.append(d)
    return devices


def resolve_microphone(p, name: str = "") -> Dict:
    default = p.get_host_api_info_by_type(_import_pyaudio().paWASAPI)["defaultInputDevice"]
    for d in _microphones(p):
        if (d["name"] == name if name else d["index"] == default):
            return d
    raise AudioCaptureError("선택한 마이크를 찾지 못했습니다. 기본 입력과 마이크 권한을 확인하세요.")


MAC_HELPER = Path(__file__).resolve().parent.parent / "macos" / "DualSubAudio"


def audio_devices(source: str, platform: str) -> List[Dict]:
    if platform == "darwin":
        name = "기본 마이크" if source == "mic" else "시스템 오디오 (ScreenCaptureKit)"
        return [dict(name=name, index=0, default=True, sample_rate=None)]
    if source == "system":
        return list_loopback_devices()
    p = _import_pyaudio().PyAudio()
    try:
        default = p.get_host_api_info_by_type(_import_pyaudio().paWASAPI)["defaultInputDevice"]
        return [dict(name=d["name"], index=d["index"], default=d["index"] == default,
                     sample_rate=int(d["defaultSampleRate"])) for d in _microphones(p)]
    finally:
        p.terminate()


class LoopbackRecorder:
    """백그라운드 스레드에서 시스템 소리를 읽어 VAD 조각을 on_chunk 로 전달한다."""

    resolve_device = staticmethod(resolve_capture_device)

    def __init__(
        self,
        device_name: str = "",
        vad_config: Optional[VADConfig] = None,
        on_chunk: Optional[Callable[[np.ndarray, int], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_started: Optional[Callable[[Dict], None]] = None,
        on_level: Optional[Callable[[float], None]] = None,
    ):
        self.device_name = device_name or ""
        self.vad_config = vad_config or VADConfig()
        self.on_chunk = on_chunk
        self.on_error = on_error
        self.on_started = on_started
        self.on_level = on_level
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.device_info: Dict = {}

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="DualSub-AudioCapture", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    # ------------------------------------------------------------------
    def _run(self) -> None:  # pragma: no cover - Windows 실기기 전용
        pyaudio = None
        p = None
        stream = None
        try:
            pyaudio = _import_pyaudio()
            p = pyaudio.PyAudio()
            dev = self.resolve_device(p, self.device_name)
            self.device_info = {
                "index": int(dev["index"]),
                "name": str(dev.get("name", "")),
                "sample_rate": int(round(float(dev.get("defaultSampleRate", 48000)))),
                "channels": int(dev.get("maxInputChannels", 2)) or 2,
            }
            sr = self.device_info["sample_rate"]
            ch = min(2, self.device_info["channels"])
            cfg = VADConfig(**{**self.vad_config.__dict__, "sample_rate": sr})
            chunker = VADChunker(cfg)
            frames_per_buffer = max(1, int(round(sr * cfg.frame_ms / 1000.0)))

            stream = p.open(
                format=pyaudio.paInt16,
                channels=ch,
                rate=sr,
                frames_per_buffer=frames_per_buffer,
                input=True,
                input_device_index=self.device_info["index"],
            )
            if self.on_started:
                self.on_started(dict(self.device_info))

            level_tick = 0
            while not self._stop.is_set():
                try:
                    data = stream.read(frames_per_buffer, exception_on_overflow=False)
                except TypeError:
                    data = stream.read(frames_per_buffer)
                arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1 and arr.size % ch == 0:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                level_tick += 1
                if self.on_level and level_tick % 5 == 0:
                    try:
                        self.on_level(float(np.sqrt(np.mean(arr * arr) + 1e-12)))
                    except Exception:
                        pass
                for chunk in chunker.feed(arr):
                    if self.on_chunk:
                        self.on_chunk(chunk, sr)
                if stream.is_stopped():
                    time.sleep(0.01)
            # 정지 시 남은 버퍼 마무리
            for chunk in chunker.flush():
                if self.on_chunk:
                    self.on_chunk(chunk, sr)
        except AudioCaptureError as exc:
            if self.on_error:
                self.on_error(str(exc))
        except Exception as exc:  # pragma: no cover - Windows 실기기 전용
            if self.on_error:
                self.on_error(
                    "오디오 캡처 실패. 장치 연결과 마이크 사용 시 권한을 확인하세요. "
                    f"({type(exc).__name__}: {exc})"
                )
        finally:
            try:
                if stream is not None:
                    try:
                        stream.stop_stream()
                    except Exception:
                        pass
                    stream.close()
            except Exception:
                pass
            try:
                if p is not None:
                    p.terminate()
            except Exception:
                pass


class MicrophoneRecorder(LoopbackRecorder):
    resolve_device = staticmethod(resolve_microphone)


def mac_capture_error(source: str, code: Optional[int]) -> str:
    name = "기본 마이크" if source == "mic" else "시스템 오디오"
    return {
        2: "오디오 연결이 중단되었습니다. 잠자기·디스플레이 변경 후 다시 시작하세요.",
        3: "오디오 형식을 읽지 못했습니다. 입력 장치와 도우미 버전을 확인하세요.",
        10: "마이크 권한이 없습니다. 개인정보 보호 및 보안 → 마이크를 확인하세요.",
        11: "시스템 오디오 접근이 거절되었습니다. 개인정보 보호 및 보안 → 화면 및 시스템 오디오 기록을 확인하세요.",
        12: "캡처할 디스플레이가 없습니다. 디스플레이 연결을 확인하세요.",
    }.get(code, f"{name} 연결이 종료되었습니다. Mac 입력 안내에서 장치와 권한을 확인하세요.")


def _pipe_error(proc: subprocess.Popen, source: str) -> AudioCaptureError:
    try:
        code = proc.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        code = None
    return AudioCaptureError(mac_capture_error(source, code))


class MacRecorder(LoopbackRecorder):
    """자체 빌드한 도우미가 보낸 샘플레이트 한 줄과 mono float32 PCM만 읽는다."""
    source = "system"
    _process = None

    def stop(self, timeout: float = 1.0) -> None:
        self._stop.set()
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
        super().stop(timeout)

    def _run(self) -> None:
        try:
            if not MAC_HELPER.is_file():
                raise AudioCaptureError("macos/DualSubAudio가 없습니다. README의 Mac 빌드 절차를 확인하세요.")
            with subprocess.Popen([str(MAC_HELPER), self.source], stdout=subprocess.PIPE,
                                  stdin=subprocess.PIPE) as proc:
                self._process = proc
                try:
                    if self._stop.is_set():
                        return
                    # Wait for the helper's initial header, not for the user to speak.
                    if not select.select([proc.stdout], [], [], 30.0)[0]:
                        raise AudioCaptureError("Mac 입력 시작이 30초를 넘겼습니다. 재생 상태와 권한을 확인한 뒤 다시 시작하세요.")
                    rate = proc.stdout.readline(16).strip()
                    if not rate:
                        raise _pipe_error(proc, self.source)
                    if not rate.isdigit() or not 8000 <= int(rate) <= 384000:
                        raise AudioCaptureError(mac_capture_error(self.source, 3))
                    sr = int(rate)
                    chunker = VADChunker(VADConfig(**{**vars(self.vad_config), "sample_rate": sr}))
                    name = "기본 마이크" if self.source == "mic" else "ScreenCaptureKit"
                    self.device_info = dict(name=name, sample_rate=sr, channels=1)
                    if self.on_started:
                        self.on_started(self.device_info)
                    while not self._stop.is_set():
                        data = proc.stdout.read(4 * chunker.frame_len)
                        if not data:
                            raise _pipe_error(proc, self.source)
                        if len(data) % 4:
                            raise AudioCaptureError(mac_capture_error(self.source, 3))
                        for chunk in chunker.feed(np.frombuffer(data, dtype="<f4")):
                            if self.on_chunk:
                                self.on_chunk(chunk, sr)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    self._process = None
        except Exception as exc:
            if not self._stop.is_set() and self.on_error:
                self.on_error(f"Mac 캡처 오류 · {exc}")


class MacMicrophoneRecorder(MacRecorder):
    source = "mic"


def recorder_for(source: str):
    if sys.platform == "darwin":
        return MacMicrophoneRecorder if source == "mic" else MacRecorder
    return MicrophoneRecorder if source == "mic" else LoopbackRecorder


def probe_audio_environment(source: str = "system", platform: str = "win32") -> Dict:
    """진단용: 선택한 입력의 장치 목록과 오류를 돌려준다."""
    try:
        if platform == "darwin" and not MAC_HELPER.is_file():
            raise AudioCaptureError("macos/DualSubAudio 빌드 필요")
        devices = audio_devices(source, platform)
        if not devices:
            return {
                "ok": False,
                "devices": [],
                "error": "마이크가 없습니다." if source == "mic" else "WASAPI 루프백 장치를 찾지 못했습니다. 스피커·헤드폰 연결과 Windows 출력 장치를 확인하세요.",
            }
        return {"ok": True, "devices": devices, "error": ""}
    except Exception as exc:
        return {"ok": False, "devices": [], "error": str(exc)}
