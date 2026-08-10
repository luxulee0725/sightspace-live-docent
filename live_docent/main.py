"""SightSpace Live Docent — 1인칭 시야 → 작품 인식 → 한국어 도슨트 → 치지직 송출.

사용 예:
  # 안경 녹화본을 mp4로 처리
  python -m live_docent.main --source demo/pov.mp4 --out demo/output.mp4

  # 웹캠을 치지직으로 라이브 송출
  export CHZZK_STREAM_URL="rtmp://.../app/<stream-key>"
  python -m live_docent.main --source 0 --out "$CHZZK_STREAM_URL"
"""
import argparse
import json
import os
import pathlib
import time

import cv2

from .matcher import VisionMatcher
from .overlay import CaptionOverlay
from .stream import FrameSink
from .tracker import ContextTracker
from .tts import KoreanTTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SightSpace Live Docent")
    parser.add_argument("--source", default="0",
                        help="영상 소스: 파일 경로 또는 카메라 인덱스 (기본 0)")
    parser.add_argument("--refs", default="refs",
                        help="기준 작품 이미지 폴더")
    parser.add_argument("--artworks", default="refs/artworks.json",
                        help="작품 설명문 JSON")
    parser.add_argument("--out", default=os.environ.get("CHZZK_STREAM_URL", ""),
                        help="출력: rtmp:// URL 또는 .mp4 경로 (기본: $CHZZK_STREAM_URL)")
    parser.add_argument("--preview", action="store_true", help="로컬 미리보기 창 표시")
    parser.add_argument("--match-every", type=int, default=5,
                        help="N프레임마다 매칭 실행 (기본 5)")
    parser.add_argument("--stable-seconds", type=float, default=3.0,
                        help="작품 확정에 필요한 안정 시간 (기본 3초)")
    parser.add_argument("--min-score", type=float, default=0.55,
                        help="매칭 최소 유사도 (기본 0.55)")
    parser.add_argument("--no-tts", action="store_true", help="음성 안내 끄기")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.out and not args.preview:
        raise SystemExit("--out (rtmp:// 또는 .mp4) 또는 --preview 중 하나는 필요합니다.")

    artworks = json.loads(pathlib.Path(args.artworks).read_text(encoding="utf-8"))

    print("[setup] CLIP 모델 로드 중 (최초 실행 시 가중치 다운로드)...")
    matcher = VisionMatcher(args.refs)
    tracker = ContextTracker(stable_seconds=args.stable_seconds, min_score=args.min_score)
    tts = KoreanTTS(enabled=not args.no_tts)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"영상 소스를 열 수 없습니다: {args.source}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    is_live = isinstance(source, int)

    overlay = CaptionOverlay(width, height)
    sink = FrameSink(width, height, fps, args.out) if args.out else None
    print(f"[setup] {width}x{height}@{fps:.0f}fps → {args.out or 'preview'}")

    frame_idx = 0
    match_ms = []          # Latency Profiler: 매칭 1회 소요
    confirm_ms = None      # 프레임 수신 → 첫 자막 반영까지
    first_seen = {}
    read_fails = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                # 라이브 카메라는 워밍업/일시 지연으로 읽기가 실패할 수 있다.
                read_fails += 1
                if is_live and read_fails <= 90:
                    time.sleep(0.03)
                    continue
                break
            read_fails = 0
            frame_idx += 1

            if frame_idx % args.match_every == 0:
                small = cv2.resize(frame, (width // 2, height // 2))
                t0 = time.monotonic()
                artwork_id, score = matcher.match(small[:, :, ::-1])
                match_ms.append((time.monotonic() - t0) * 1000)
                # 라이브는 벽시계, 파일은 영상 시간 — tracker와 지표가 같은 시계를 쓴다.
                clock = time.monotonic() if is_live else frame_idx / fps
                first_seen.setdefault(artwork_id, clock)
                confirmed = tracker.update(artwork_id, score, now=clock)
                if confirmed:
                    meta = artworks.get(confirmed, {})
                    title = meta.get("title", confirmed)
                    desc = meta.get("desc", "")
                    overlay.set_caption(f"지금 보고 계신 작품 · {title}", desc)
                    tts.speak(f"{title}. {desc}")
                    confirm_ms = (clock - first_seen.pop(confirmed)) * 1000
                    print(f"[docent] 확정: {title} (유사도 {score:.2f}, "
                          f"첫 인식→확정 {confirm_ms:.0f}ms)")

            out_frame = overlay.apply(frame)
            if sink:
                sink.write(out_frame)
            if args.preview:
                cv2.imshow("SightSpace Live Docent", out_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if sink:
            sink.close()
        cv2.destroyAllWindows()

    if match_ms:
        avg = sum(match_ms) / len(match_ms)
        print(f"[latency] Vision Matcher 평균 {avg:.0f}ms/회 "
              f"({len(match_ms)}회, CPU CLIP ViT-B/32)")


if __name__ == "__main__":
    main()
