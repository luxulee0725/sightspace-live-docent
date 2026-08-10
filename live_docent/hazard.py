"""Hazard — R0 통합 클래스(C01~C45) 관측을 안내 발화로 바꾼다.

route.py 가 '내가 어디 있나'를 다루고, 이 모듈이 '지금 앞에 뭐가 있나'를 다룬다.

발화 자격은 모델 점수가 아니라 **두 검출기(OWLv2·Grounding DINO) 합의**로 정한다.
전수 스캔(teacher_agreement.csv, 2,037프레임)에서 합의 사례가 한 건도 없는 클래스는
안내에서 통째로 침묵시킨다. 한 검출기만 본 클래스는 단정하지 않고 추정으로 낮춘다.

  확정(confirmed)  : 이번 프레임에서 두 검출기가 합의 → 단정해서 말한다
  추정(estimated)  : 한 검출기만 봄 + 전수 스캔에 합의 이력 있음 → 헤지해서 말한다
  침묵(muted)      : 전수 스캔 합의 0건 → 말하지 않는다 (기록만 남긴다)
"""
from __future__ import annotations

import csv
import pathlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set


# 안내에서 실제로 발화하는 클래스와 한국어 화법.
# 통합 택소노미 45개 전부를 말하지 않는다 — 이동 판단에 쓰이는 것만 말한다.
SPOKEN: Dict[str, Dict[str, str]] = {
    "C03": {"ko": "단차", "phrase": "바닥에 단차가 있습니다", "tier": "hazard"},
    "C04": {"ko": "계단", "phrase": "계단이 있습니다", "tier": "hazard"},
    "C19": {"ko": "경사로", "phrase": "경사로가 있습니다", "tier": "hazard"},
    "C20": {"ko": "에스컬레이터", "phrase": "에스컬레이터가 있습니다", "tier": "hazard"},
    "C21": {"ko": "에스컬레이터 발판", "phrase": "에스컬레이터 발판입니다", "tier": "hazard"},
    "C25": {"ko": "머리 위 장애물", "phrase": "머리 위에 걸리는 것이 있습니다", "tier": "hazard"},
    "C26": {"ko": "계단 아래 공간", "phrase": "계단 아래 낮은 공간이 있습니다", "tier": "hazard"},
    "C27": {"ko": "전선", "phrase": "바닥에 전선이 있습니다", "tier": "hazard"},
    "C28": {"ko": "매트 가장자리", "phrase": "바닥 매트 가장자리가 있습니다", "tier": "hazard"},
    "C29": {"ko": "바닥 오염", "phrase": "바닥이 젖어 있거나 미끄러울 수 있습니다", "tier": "hazard"},
    "C30": {"ko": "미분류 장애물", "phrase": "앞에 장애물이 있습니다", "tier": "hazard"},
    "C02": {"ko": "바닥 재질 변화", "phrase": "바닥 재질이 바뀝니다", "tier": "notice"},
    "C05": {"ko": "출입구", "phrase": "출입구가 있습니다", "tier": "notice"},
    "C06": {"ko": "문", "phrase": "문이 있습니다", "tier": "notice"},
    "C07": {"ko": "유리면", "phrase": "유리면이 있습니다", "tier": "notice"},
    "C08": {"ko": "기둥", "phrase": "기둥이 있습니다", "tier": "notice"},
    "C13": {"ko": "차단봉", "phrase": "차단봉이 있습니다", "tier": "notice"},
    "C14": {"ko": "차단선", "phrase": "차단선이 이어져 있습니다", "tier": "notice"},
    "C16": {"ko": "카트", "phrase": "카트가 있습니다", "tier": "notice"},
    "C22": {"ko": "엘리베이터 문", "phrase": "엘리베이터 문이 있습니다", "tier": "notice"},
    "C15": {"ko": "사람", "phrase": "앞에 사람이 있습니다", "tier": "notice"},
    # 지원 정보 — 위험이 아니라 도움이 되는 것
    "C17": {"ko": "점자블록 경고점", "phrase": "점자블록 경고 구간입니다", "tier": "support"},
    "C18": {"ko": "점자블록 유도선", "phrase": "점자블록 유도선이 있습니다", "tier": "support"},
    "C23": {"ko": "난간", "phrase": "난간이 있습니다", "tier": "support"},
}

# 화면 아래쪽·중앙에 있을수록 '지금 발밑'에 가깝다. 이 밖은 아직 말하지 않는다.
NEAR_BOTTOM_RATIO = 0.55     # 박스 하단이 화면 높이의 이 지점보다 아래
CENTER_BAND = (0.15, 0.85)   # 박스 중심 x가 이 밴드 안


@dataclass(frozen=True)
class Observation:
    """통합 택소노미 스키마(Unified AI Glasses Observation Event V0.1)의 발화용 축약."""
    object_class_id: str
    class_name: str
    evidence_level: str          # confirmed | estimated | muted
    side: str                    # 왼쪽 | 앞 | 오른쪽
    score: float
    text: str


class AgreementPolicy:
    """전수 스캔의 두 검출기 합의 이력에서 클래스별 발화 자격을 정한다."""

    def __init__(self, both: Dict[str, int], singles: Dict[str, int]):
        self.both = both
        self.singles = singles
        # 합의 0건 → 침묵. 안전 관련 클래스일수록 이 규칙이 중요하다.
        self.muted: Set[str] = {
            c for c in set(both) | set(singles) if both.get(c, 0) == 0
        }

    @classmethod
    def from_scan(cls, agreement_csv: str) -> "AgreementPolicy":
        both: Dict[str, int] = defaultdict(int)
        singles: Dict[str, int] = defaultdict(int)
        with open(agreement_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                cid = row["class_id"]
                if row["agreement"] == "both":
                    both[cid] += 1
                else:
                    singles[cid] += 1
        return cls(dict(both), dict(singles))

    def evidence_for(self, class_id: str, frame_agreement: str) -> str:
        if class_id in self.muted:
            return "muted"
        if frame_agreement == "both":
            return "confirmed"
        return "estimated"

    def report(self) -> str:
        lines = ["[hazard] 전수 스캔 합의 이력 기준 발화 정책"]
        speak = [c for c in SPOKEN if c not in self.muted]
        mute = [c for c in SPOKEN if c in self.muted]
        lines.append(f"  발화 허용 {len(speak)}개: " + ", ".join(
            f"{c}({SPOKEN[c]['ko']})" for c in sorted(speak)))
        lines.append(f"  침묵 {len(mute)}개 (합의 0건): " + ", ".join(
            f"{c}({SPOKEN[c]['ko']})" for c in sorted(mute)))
        return "\n".join(lines)


def _euro(word: str) -> str:
    """한국어 조사 '로/으로' 선택 — 받침이 없거나 ㄹ 받침이면 '로'."""
    if not word:
        return "로"
    code = ord(word[-1])
    if not (0xAC00 <= code <= 0xD7A3):
        return "로"
    jong = (code - 0xAC00) % 28
    return "로" if jong in (0, 8) else "으로"


def _side(cx_ratio: float) -> str:
    if cx_ratio < 0.38:
        return "왼쪽"
    if cx_ratio > 0.62:
        return "오른쪽"
    return "앞"


class HazardReporter:
    """프레임 검출 결과를 안내 발화로 바꾸고, 같은 말의 반복을 막는다."""

    def __init__(
        self,
        policy: AgreementPolicy,
        frame_w: int,
        frame_h: int,
        repeat_seconds: float = 12.0,
        min_score: float = 0.30,
    ):
        self.policy = policy
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.repeat_seconds = repeat_seconds
        self.min_score = min_score
        self._last_spoken: Dict[str, float] = {}
        self.suppressed: Dict[str, int] = defaultdict(int)   # 침묵된 관측도 센다

    def observe(self, detections: Iterable[dict], now: float) -> List[Observation]:
        """detections: [{class_id, class_name, score, xyxy, agreement}] 형태.

        반환은 '지금 말해야 하는' 관측만. 위험(hazard)이 앞에 온다.
        """
        out: List[Observation] = []
        for det in detections:
            cid = det["class_id"]
            spec = SPOKEN.get(cid)
            if spec is None:
                continue
            score = float(det.get("score", 0.0))
            if score < self.min_score:
                continue

            evidence = self.policy.evidence_for(cid, det.get("agreement", "single"))
            if evidence == "muted":
                # 말하지 않지만 기록은 남긴다 (사람 검수 대상).
                self.suppressed[cid] += 1
                continue

            x1, y1, x2, y2 = det["xyxy"]
            if y2 < self.frame_h * NEAR_BOTTOM_RATIO:
                continue                                   # 아직 멀다
            cx = ((x1 + x2) / 2) / max(1, self.frame_w)
            if not (CENTER_BAND[0] <= cx <= CENTER_BAND[1]):
                continue                                   # 진행 방향 밖

            last = self._last_spoken.get(cid)
            if last is not None and now - last < self.repeat_seconds:
                continue
            self._last_spoken[cid] = now

            side = _side(cx)
            phrase = spec["phrase"]
            if evidence == "confirmed":
                text = f"{side}에 {phrase}." if side != "앞" else f"{phrase}."
            else:
                # 한 검출기만 본 것은 단정하지 않는다.
                ko = spec["ko"]
                text = (f"{side}에 {ko}{_euro(ko)} 보이는 것이 있습니다. "
                        "확인되지 않았으니 조심해서 확인해 주세요.")
            out.append(Observation(cid, spec["ko"], evidence, side, score, text))

        tier_rank = {"hazard": 0, "support": 1, "notice": 2}
        out.sort(key=lambda o: (tier_rank[SPOKEN[o.object_class_id]["tier"]], -o.score))
        return out
