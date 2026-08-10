"""Route — 케언 팩의 도면 그래프 위에서 경로와 안내 발화를 만든다.

설계 원칙 (cairn.json policy 그대로):
  - 좌우·회전은 도면 좌표에서 계산한다. 모델이 만들지 않는다.
  - 거리는 보폭으로 나눈 걸음 어림으로 말한다. 미터로 말하지 않는다.
  - 보폭을 재지 못했으면 '미측정'으로 남기고 걸음 수를 단정하지 않는다.

이 모듈에는 생성 모델이 들어가지 않는다. 지점 묘사는 팩이 미리 담고 있는
waypoints[*].desc 를 그대로 읽는다.
"""
from __future__ import annotations

import heapq
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


# ---------------------------------------------------------------- 팩 로딩

@dataclass(frozen=True)
class Waypoint:
    node: str
    x: float
    y: float
    desc: str = ""
    confidence: str = "unknown"   # confirmed | estimated | unknown | unverified


class Pack:
    """도면 그래프(nodes/edges) + 지점 묘사(waypoints)를 합친 케언 팩."""

    def __init__(
        self,
        nodes: Dict[str, Dict[str, float]],
        edges: Iterable[Iterable[str]],
        meters_per_unit: float,
        waypoints: Optional[Dict[str, dict]] = None,
        booths: Optional[List[dict]] = None,
    ):
        self.meters_per_unit = float(meters_per_unit)
        waypoints = waypoints or {}
        self.waypoints: Dict[str, Waypoint] = {}
        for node, pos in nodes.items():
            wp = waypoints.get(node, {})
            self.waypoints[node] = Waypoint(
                node=node,
                x=float(pos["x"]),
                y=float(pos["y"]),
                desc=wp.get("desc", ""),
                confidence=wp.get("confidence", "unknown"),
            )
        self.adj: Dict[str, List[str]] = {n: [] for n in self.waypoints}
        for a, b in edges:
            if a in self.adj and b in self.adj:
                self.adj[a].append(b)
                self.adj[b].append(a)
        # 부스 id/이름 → 노드. "몽글 부스로 가줘" 같은 목적지 지정에 쓴다.
        self.destinations: Dict[str, str] = {}
        for booth in booths or []:
            node = booth.get("node")
            if not node or node not in self.waypoints:
                continue
            for key in (booth.get("id"), booth.get("name")):
                if key:
                    self.destinations[str(key)] = node
            for kw in booth.get("keywords", []):
                self.destinations.setdefault(str(kw), node)

    # -- 로딩 -----------------------------------------------------------

    @classmethod
    def load(cls, map_path: str, cairn_path: Optional[str] = None) -> "Pack":
        """fair-guide 의 pack.json(도면) + cairn.json(지점 묘사)을 읽는다."""
        raw = json.loads(pathlib.Path(map_path).read_text(encoding="utf-8"))
        gmap = raw["map"] if "map" in raw else raw
        waypoints = None
        if cairn_path:
            cairn = json.loads(pathlib.Path(cairn_path).read_text(encoding="utf-8"))
            waypoints = cairn.get("waypoints")
        return cls(
            nodes=gmap["nodes"],
            edges=gmap["edges"],
            meters_per_unit=gmap.get("metersPerUnit", 1.0),
            waypoints=waypoints,
            booths=raw.get("booths"),
        )

    # -- 그래프 ---------------------------------------------------------

    def distance_units(self, a: str, b: str) -> float:
        pa, pb = self.waypoints[a], self.waypoints[b]
        return math.hypot(pb.x - pa.x, pb.y - pa.y)

    def route(self, start: str, goal: str) -> List[str]:
        """다익스트라. 도달 불가면 빈 리스트를 돌려준다(경로를 지어내지 않는다)."""
        if start not in self.waypoints or goal not in self.waypoints:
            return []
        if start == goal:
            return [start]
        dist = {start: 0.0}
        prev: Dict[str, str] = {}
        heap: List[Tuple[float, str]] = [(0.0, start)]
        seen = set()
        while heap:
            d, node = heapq.heappop(heap)
            if node in seen:
                continue
            seen.add(node)
            if node == goal:
                break
            for nxt in self.adj[node]:
                nd = d + self.distance_units(node, nxt)
                if nd < dist.get(nxt, math.inf):
                    dist[nxt] = nd
                    prev[nxt] = node
                    heapq.heappush(heap, (nd, nxt))
        if goal not in dist:
            return []
        path = [goal]
        while path[-1] != start:
            path.append(prev[path[-1]])
        return path[::-1]

    def resolve_destination(self, text: str) -> Optional[str]:
        """'몽글', 'A-01', 'A01' 같은 표현을 노드 id로 바꾼다. 없으면 None."""
        text = text.strip()
        if text in self.waypoints:
            return text
        if text in self.destinations:
            return self.destinations[text]
        for key, node in self.destinations.items():
            if key and key in text:
                return node
        return None


# ------------------------------------------------------- 방향·거리 (기하)

# 도면 좌표는 화면 좌표계(y가 아래로 증가)라 각도 계산 전에 y를 뒤집는다.
def _vec(pack: Pack, a: str, b: str) -> Tuple[float, float]:
    pa, pb = pack.waypoints[a], pack.waypoints[b]
    return (pb.x - pa.x, -(pb.y - pa.y))


def turn_text(heading: Optional[Tuple[float, float]], outgoing: Tuple[float, float]) -> Optional[str]:
    """진행 방향 대비 다음 구간의 회전을 한국어로. heading 이 없으면 None(=단정 금지)."""
    if heading is None:
        return None
    hx, hy = heading
    ox, oy = outgoing
    if math.hypot(hx, hy) == 0 or math.hypot(ox, oy) == 0:
        return None
    cross = hx * oy - hy * ox
    dot = hx * ox + hy * oy
    deg = math.degrees(math.atan2(cross, dot))
    if abs(deg) < 25:
        return "앞으로"
    if abs(deg) > 155:
        return "뒤로 돌아"
    side = "왼쪽" if deg > 0 else "오른쪽"
    if abs(deg) < 65:
        return f"{side} 비스듬히"
    return f"{side}으로"


@dataclass(frozen=True)
class Steps:
    count: Optional[int]
    source: str          # measured | default | unmeasured

    def text(self) -> str:
        if self.count is None:
            return "걸음 수는 아직 재지 못했습니다"
        return f"{self.count}걸음"


def steps_between(pack: Pack, a: str, b: str, stride_m: Optional[float], source: str) -> Steps:
    if not stride_m or stride_m <= 0:
        return Steps(None, "unmeasured")
    meters = pack.distance_units(a, b) * pack.meters_per_unit
    return Steps(max(1, round(meters / stride_m)), source)


# ------------------------------------------------------------ 안내 상태기계

@dataclass(frozen=True)
class Guidance:
    kind: str            # start | advance | arrive | offroute | stalled | abstain | reacquired
    text: str
    confidence: str      # confirmed | estimated | unverified
    node: Optional[str] = None


class RouteState:
    """영상에서 확정된 현재 노드를 받아 다음 스텝을 스스로 진행하는 상태기계.

    사용자가 '도착했어'라고 말할 필요가 없다. 다음 노드가 영상에서 확정되면
    도착으로 판정하고 바로 다음 스텝을 발화한다.
    """

    def __init__(
        self,
        pack: Pack,
        route: List[str],
        stride_m: Optional[float] = None,
        stride_source: str = "unmeasured",
        stalled_seconds: float = 25.0,
        abstain_seconds: float = 8.0,
    ):
        if len(route) < 1:
            raise ValueError("경로가 비어 있습니다. 목적지까지 길을 찾지 못했습니다.")
        self.pack = pack
        self.route = route
        self.stride_m = stride_m
        self.stride_source = stride_source
        self.stalled_seconds = stalled_seconds
        self.abstain_seconds = abstain_seconds

        self.idx = 0                       # route 상의 현재 위치
        self.heading: Optional[Tuple[float, float]] = None
        self._last_progress_at: Optional[float] = None
        self._last_seen_at: Optional[float] = None
        self._stalled_fired = False
        self._abstaining = False
        self.finished = False

    # -- 조회 -----------------------------------------------------------

    @property
    def current(self) -> str:
        return self.route[self.idx]

    @property
    def next_node(self) -> Optional[str]:
        return self.route[self.idx + 1] if self.idx + 1 < len(self.route) else None

    @property
    def goal(self) -> str:
        return self.route[-1]

    def remaining_steps(self) -> Steps:
        """남은 경로 전체의 걸음 어림."""
        if not self.stride_m or self.stride_m <= 0:
            return Steps(None, "unmeasured")
        units = sum(
            self.pack.distance_units(self.route[i], self.route[i + 1])
            for i in range(self.idx, len(self.route) - 1)
        )
        meters = units * self.pack.meters_per_unit
        return Steps(max(0, round(meters / self.stride_m)), self.stride_source)

    # -- 발화 -----------------------------------------------------------

    def _step_text(self) -> str:
        nxt = self.next_node
        if nxt is None:
            return "목적지에 도착하셨습니다."
        steps = steps_between(self.pack, self.current, nxt, self.stride_m, self.stride_source)
        turn = turn_text(self.heading, _vec(self.pack, self.current, nxt))
        if turn is None:
            # 진행 방향을 아직 모른다 → 좌우를 단정하지 않는다.
            return (f"다음 지점까지 {steps.text()}입니다. "
                    "지금 바라보시는 방향을 아직 확인하지 못했습니다. "
                    "천천히 한두 걸음 걸어 주시면 방향을 잡아 안내하겠습니다.")
        if steps.count is None:
            return f"{turn} 가시면 됩니다. {steps.text()}."
        return f"{turn} {steps.text()} 가시면 됩니다."

    def _arrival_text(self, node: str) -> str:
        wp = self.pack.waypoints[node]
        # 팩이 확정한 묘사만 읽는다. 미확인 지점은 묘사를 읽지 않는다.
        if wp.desc and wp.confidence == "confirmed":
            return wp.desc
        return "지점에 도착했습니다. 이 지점의 주변 설명은 확인되지 않아 읽지 않겠습니다."

    def start(self) -> Guidance:
        if self.next_node is None:
            self.finished = True
            return Guidance("arrive", "이미 목적지에 계십니다.", "confirmed", self.current)
        return Guidance("start", self._step_text(), "confirmed", self.current)

    # -- 영상 입력 ------------------------------------------------------

    def on_localized(self, node: Optional[str], now: float) -> Optional[Guidance]:
        """확정된 현재 노드를 반영한다.

        node=None 은 '어느 지점도 임계값을 넘지 못했다'는 뜻이다.
        일정 시간 이상 이어지면 안내를 멈추고 기권한다.
        """
        if self.finished:
            return None
        if self._last_progress_at is None:
            self._last_progress_at = now

        # --- 측위 실패 → 기권
        if node is None:
            if self._last_seen_at is None:
                self._last_seen_at = now
            if not self._abstaining and now - self._last_seen_at >= self.abstain_seconds:
                self._abstaining = True
                return Guidance(
                    "abstain",
                    "지금 위치를 확인할 수 없습니다. 잠시 멈춰 주세요. "
                    "확인되면 다시 안내하겠습니다.",
                    "unverified",
                )
            return None

        self._last_seen_at = None
        was_abstaining = self._abstaining
        self._abstaining = False

        # --- 다음 노드 확정 → 도착 판정, 자동으로 다음 스텝
        if node == self.next_node:
            prev = self.current
            self.idx += 1
            self.heading = _vec(self.pack, prev, node)
            self._last_progress_at = now
            self._stalled_fired = False
            if self.next_node is None:
                self.finished = True
                return Guidance("arrive", self._arrival_text(node), "confirmed", node)
            return Guidance("advance", f"{self._arrival_text(node)} {self._step_text()}",
                            "confirmed", node)

        # --- 현재 노드 유지
        if node == self.current:
            if was_abstaining:
                return Guidance("reacquired", f"위치를 다시 확인했습니다. {self._step_text()}",
                                "confirmed", node)
            if (not self._stalled_fired
                    and now - self._last_progress_at >= self.stalled_seconds):
                self._stalled_fired = True
                return Guidance("stalled", f"아직 같은 지점에 계십니다. {self._step_text()}",
                                "confirmed", node)
            return None

        # --- 경로 밖 노드 확정 → 이탈, 재계산
        if node in self.pack.waypoints:
            new_route = self.pack.route(node, self.goal)
            if not new_route:
                self.finished = True
                return Guidance(
                    "abstain",
                    "경로에서 벗어나셨고, 여기서 목적지까지 가는 길을 찾지 못했습니다. "
                    "멈추신 뒤 도움을 요청해 주세요.",
                    "unverified", node)
            self.route = new_route
            self.idx = 0
            self.heading = None
            self._last_progress_at = now
            self._stalled_fired = False
            return Guidance("offroute", f"경로에서 벗어나셨습니다. {self._step_text()}",
                            "estimated", node)
        return None

    # -- 대화 (팩 안에서 답하는 질문) --------------------------------------

    def answer(self, question: str) -> str:
        """비전 추론 없이 현재 상태와 팩만으로 답한다. 생성 모델을 쓰지 않는다."""
        q = question.strip()
        if self._abstaining:
            return "지금 위치를 확인하지 못한 상태라 안내를 멈춰 두었습니다. 잠시 멈춰 주세요."
        wp = self.pack.waypoints[self.current]
        if any(k in q for k in ("어디", "여기", "현재 위치", "위치")):
            if wp.desc and wp.confidence == "confirmed":
                return wp.desc
            return "지금 계신 지점의 주변 설명은 확인되지 않았습니다. 확인된 것만 말씀드리겠습니다."
        if any(k in q for k in ("얼마나", "남았", "몇 걸음", "거리")):
            steps = self.remaining_steps()
            if steps.count is None:
                return "걸음 수는 보폭을 재지 못해 말씀드릴 수 없습니다."
            note = "" if steps.source == "measured" else " (보폭은 기본값 기준입니다)"
            return f"목적지까지 약 {steps.text()} 남았습니다.{note}"
        if any(k in q for k in ("다음", "어느 쪽", "어느쪽", "어떻게", "방향")):
            return self._step_text()
        if any(k in q for k in ("목적지", "어디 가", "어디가")):
            return f"목적지는 {self.goal} 지점입니다."
        return ("그 질문은 지금 가지고 있는 공간 기록으로 답할 수 없습니다. "
                "확인되지 않은 내용은 말씀드리지 않겠습니다.")


# ------------------------------------------------------------ 경로 제약 측위

class RouteLocalizer:
    """경로 위상으로 후보를 좁혀 측위한다.

    왜 절대 임계값을 쓰지 않는가:
      8/10 실측에서 외형 임베딩만으로는 전시장 재식별이 갈리지 않았다.
      확정 오매치가 0.804, 성공 사례가 0.909 — 두 분포가 겹쳐서 어떤 절대
      임계값으로도 나눌 수 없다. 그래서 이 클래스는 두 가지를 바꾼다.

      1) 전체 노드와 비교하지 않는다. 지금 경로에서 갈 수 있는 곳
         (현재 노드 · 다음 노드 · 현재 노드의 인접 노드)만 후보로 둔다.
         열린 집합 재식별이 아니라 2~4지선다로 만든다.
      2) 절대 점수가 아니라 1위와 2위의 **격차**로 판정한다.
         격차가 모자라면 아무것도 고르지 않고 None을 돌려준다 → 기권.
    """

    def __init__(self, pack: Pack, min_margin: float = 0.06, min_score: float = 0.20):
        self.pack = pack
        self.min_margin = min_margin
        self.min_score = min_score
        self.last_margin: float = 0.0
        self.last_candidates: List[str] = []

    def candidates(self, state: "RouteState") -> List[str]:
        cand = {state.current}
        if state.next_node:
            cand.add(state.next_node)
        cand.update(self.pack.adj.get(state.current, []))
        return sorted(cand)

    def localize(self, scores: Dict[str, float], state: "RouteState") -> Optional[str]:
        """scores: 노드별 유사도. 후보 안에서 1·2위 격차가 충분할 때만 확정."""
        cand = self.candidates(state)
        self.last_candidates = cand
        ranked = sorted(
            ((n, scores[n]) for n in cand if n in scores),
            key=lambda kv: -kv[1],
        )
        if not ranked:
            self.last_margin = 0.0
            return None
        top_node, top_score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        self.last_margin = top_score - second
        if top_score < self.min_score:
            return None
        if len(ranked) > 1 and self.last_margin < self.min_margin:
            return None          # 갈리지 않는다 → 고르지 않는다
        return top_node
