"""합성 데모 생성 — 가상의 갤러리 벽을 만들고 1인칭 POV 패닝 영상을 렌더링한다.

실제 안경 녹화본이 없어도 파이프라인 E2E를 검증할 수 있다:
  1. 서로 다른 '작품' 3점을 refs/에 생성
  2. 세 작품이 걸린 벽을 왼쪽→오른쪽으로 훑는 POV 영상(demo/pov.mp4) 생성
"""
import json
import pathlib
import sys

import numpy as np
import cv2
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parent.parent
REFS = ROOT / "refs"
DEMO = ROOT / "demo"

W, H = 640, 480          # POV 해상도
ART_W, ART_H = 420, 360  # 작품 크기
GAP = 320                # 작품 간격
FPS = 30
SECONDS_PER_ARTWORK = 5


def make_artwork(seed: int) -> Image.Image:
    """시드별로 뚜렷이 구분되는 추상 '작품' 이미지를 그린다."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (ART_W, ART_H), tuple(rng.integers(15, 60, 3)))
    draw = ImageDraw.Draw(img)
    for _ in range(24):
        x0, y0 = rng.integers(0, ART_W - 40), rng.integers(0, ART_H - 40)
        x1, y1 = x0 + rng.integers(30, 180), y0 + rng.integers(30, 150)
        color = tuple(rng.integers(60, 255, 3))
        if seed % 3 == 0:
            draw.ellipse([x0, y0, x1, y1], fill=color)
        elif seed % 3 == 1:
            draw.rectangle([x0, y0, x1, y1], fill=color)
        else:
            draw.line([x0, y0, x1, y1], fill=color, width=int(rng.integers(4, 14)))
    return img


def main() -> None:
    REFS.mkdir(exist_ok=True)
    DEMO.mkdir(exist_ok=True)

    ids = ["circles", "blocks", "lines"]
    artworks = {
        "circles": {"title": "원의 대화", "desc": "겹쳐진 원들이 만들어내는 리듬을 통해 관계와 공명을 표현한 작품입니다."},
        "blocks": {"title": "도시의 블록", "desc": "직선과 면으로 구성된 화면이 도시의 밀도와 질서를 은유합니다."},
        "lines": {"title": "흐름", "desc": "교차하는 선들이 시선의 이동과 시간의 흐름을 담아냅니다."},
    }
    (REFS / "artworks.json").write_text(
        json.dumps(artworks, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    pieces = []
    for i, artwork_id in enumerate(ids):
        img = make_artwork(seed=i * 7 + 3)
        img.save(REFS / f"{artwork_id}.png")
        pieces.append(np.array(img)[:, :, ::-1])  # BGR

    # 갤러리 벽: 회색 배경에 작품 3점
    wall_w = GAP + len(pieces) * (ART_W + GAP)
    wall_h = H * 2
    wall = np.full((wall_h, wall_w, 3), 190, np.uint8)
    y0 = (wall_h - ART_H) // 2
    for i, piece in enumerate(pieces):
        x0 = GAP + i * (ART_W + GAP)
        wall[y0:y0 + ART_H, x0:x0 + ART_W] = piece
        cv2.rectangle(wall, (x0 - 12, y0 - 12), (x0 + ART_W + 12, y0 + ART_H + 12),
                      (80, 80, 80), 6)

    # POV: 각 작품 앞에 SECONDS_PER_ARTWORK초씩 머물고 이동, 손떨림 노이즈 추가
    writer = cv2.VideoWriter(str(DEMO / "pov.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(0)
    stops = [GAP + i * (ART_W + GAP) + ART_W // 2 for i in range(len(pieces))]
    total_frames = 0
    cx = stops[0]
    for i, stop in enumerate(stops):
        # 이동 구간
        if i > 0:
            for t in np.linspace(0, 1, FPS):  # 1초 이동
                x = int(stops[i - 1] + (stop - stops[i - 1]) * t)
                total_frames += write_view(writer, wall, x, rng)
        # 응시 구간
        for _ in range(FPS * SECONDS_PER_ARTWORK):
            total_frames += write_view(writer, wall, stop, rng)
    writer.release()
    print(f"생성 완료: refs/ 작품 {len(pieces)}점, demo/pov.mp4 "
          f"({total_frames}프레임, {total_frames / FPS:.0f}초)")


def write_view(writer, wall, cx: int, rng) -> int:
    jitter_x = int(rng.normal(0, 3))
    jitter_y = int(rng.normal(0, 3))
    x0 = np.clip(cx - W // 2 + jitter_x, 0, wall.shape[1] - W)
    y0 = np.clip((wall.shape[0] - H) // 2 + jitter_y, 0, wall.shape[0] - H)
    writer.write(wall[y0:y0 + H, x0:x0 + W])
    return 1


if __name__ == "__main__":
    sys.exit(main())
