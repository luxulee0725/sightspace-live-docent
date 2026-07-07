"""Context Tracker — 프레임 단위 매칭 결과를 '지금 보고 있는 작품'으로 확정.

한 프레임의 매칭은 흔들림·가림·이동 중 스침 때문에 불안정하다.
같은 후보가 stable_seconds 동안 유지될 때만 작품을 확정한다.
"""
import time
from typing import Optional


class ContextTracker:
    def __init__(self, stable_seconds: float = 3.0, min_score: float = 0.55):
        self.stable_seconds = stable_seconds
        self.min_score = min_score
        self.current: Optional[str] = None
        self._candidate: Optional[str] = None
        self._candidate_since: float = 0.0

    def update(self, artwork_id: str, score: float, now: Optional[float] = None) -> Optional[str]:
        """매 매칭 결과를 반영하고, 새로 확정된 작품 id를 반환(없으면 None)."""
        now = time.monotonic() if now is None else now

        if score < self.min_score:
            self._candidate = None
            return None

        if artwork_id == self.current:
            self._candidate = None
            return None

        if artwork_id != self._candidate:
            self._candidate = artwork_id
            self._candidate_since = now
            return None

        if now - self._candidate_since >= self.stable_seconds:
            self.current = artwork_id
            self._candidate = None
            return artwork_id
        return None
