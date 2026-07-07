"""Stream — 처리된 프레임을 치지직(RTMP)·mp4 파일로 내보내는 ffmpeg 파이프."""
import subprocess
from typing import List

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe


class FrameSink:
    """BGR 프레임을 stdin으로 받아 RTMP 또는 mp4로 인코딩한다."""

    def __init__(self, width: int, height: int, fps: float, target: str):
        self.width = width
        self.height = height
        is_rtmp = target.startswith("rtmp://") or target.startswith("rtmps://")
        cmd: List[str] = [
            get_ffmpeg_exe(),
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            # 치지직 등 RTMP 서버는 오디오 트랙을 요구하므로 무음 트랙을 넣는다.
            # (도슨트 음성은 로컬 TTS → 안경 스피커로 나가고, 송출 오디오 믹싱은 로드맵)
            "-f", "lavfi",
            "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
            "-g", str(int(fps * 2)),
            "-c:a", "aac",
            "-shortest",
        ]
        if is_rtmp:
            cmd += ["-f", "flv", target]
        else:
            cmd += ["-movflags", "+faststart", "-y", target]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame_bgr: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(frame_bgr.astype(np.uint8).tobytes())

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait()
