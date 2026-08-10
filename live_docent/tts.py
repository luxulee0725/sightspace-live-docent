"""TTS — macOS `say` 기반 한국어 음성 안내.

블루투스로 연결된 AI 안경(Meta Oakley HSTN 등)을 시스템 출력으로 지정하면
음성이 안경 오픈이어 스피커로 나간다.
"""
import shutil
import subprocess
from typing import Optional


class KoreanTTS:
    def __init__(self, voice: str = "Yuna", enabled: bool = True):
        self.voice = voice
        self.enabled = enabled and shutil.which("say") is not None
        self._proc: Optional[subprocess.Popen] = None
        if self.enabled and voice not in self._available_voices():
            self.voice = next(iter(self._available_voices()), None) or "Yuna"

    @staticmethod
    def _available_voices() -> list:
        try:
            out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
            return [line.split()[0] for line in out.splitlines() if "ko_KR" in line]
        except OSError:
            return []

    def speak(self, text: str) -> None:
        """이전 발화를 끊고 새 안내를 시작한다 (논블로킹)."""
        if not self.enabled:
            return
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self._proc = subprocess.Popen(
            ["say", "-v", self.voice, text],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
