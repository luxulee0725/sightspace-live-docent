# SightSpace Live Docent

**AI 안경의 1인칭 시야를 실시간으로 읽어, 지금 보고 있는 작품을 알아서 설명하고 치지직(CHZZK)으로 송출하는 Edge AI 파이프라인.**

> "질문을 받은 뒤 보는 게 아니라, 질문 전에 이미 보고 있어야 합니다."

![demo](demo/demo.gif)

## 무엇을 하나

태그·QR·BLE 기반 오디오가이드는 '근처에 무엇이 있는지'만 압니다.
SightSpace는 카메라 시야 기준으로 **'지금 실제로 무엇을 보고 있는지'** 를 판단합니다.

```
1인칭 영상 (AI 안경 녹화본 · 웹캠 · 폰)
      │
      ▼
┌─────────────────┐   CLIP 임베딩으로 기준 작품 이미지와 매칭
│  Vision Matcher │   CPU에서 22ms/회 (ViT-B/32, Apple Silicon)
└────────┬────────┘
         ▼
┌─────────────────┐   흔들림·가림·스침을 걸러내고
│ Context Tracker │   3초 안정성 기준으로 '현재 작품' 확정
└────────┬────────┘
         ▼
┌─────────────────┐   확정 즉시 승인된 설명문 선택
│     Docent      │   한국어 자막 오버레이 + TTS 음성 안내
└────────┬────────┘
         ▼
┌─────────────────┐   ffmpeg RTMP 인코딩
│     Stream      │   치지직 라이브 송출 · mp4 저장 · 로컬 미리보기
└─────────────────┘
```

전 구간이 **로컬(엣지)에서 작동**합니다. 클라우드 API 키도, GPU도 필요 없습니다.

## 측정된 지연시간 (MacBook, Apple Silicon, CPU only)

| 구간 | 측정값 |
|---|---|
| Vision Matcher 1회 (CLIP ViT-B/32) | **~22ms** |
| 첫 인식 → 작품 확정 → 자막/음성 | 안정성 기준 3초 + **~0.5s** |

## 빠른 시작

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1) 합성 갤러리 데모 생성 (기준 작품 3점 + 1인칭 POV 영상)
.venv/bin/python scripts/make_demo.py

# 2) 파이프라인 실행 → mp4 저장
.venv/bin/python -m live_docent.main --source demo/pov.mp4 --out demo/output.mp4
```

### 실제 전시에 적용

1. 작품 사진을 `refs/<작품id>.jpg` 로 저장 (여러 각도는 `<작품id>__2.jpg` …)
2. `refs/artworks.json` 에 제목·설명문 작성:
   ```json
   { "작품id": { "title": "작품명", "desc": "도슨트 설명문" } }
   ```
3. 실행:
   ```bash
   # 안경 녹화본 처리
   python -m live_docent.main --source pov_recording.mp4 --out result.mp4

   # 웹캠/폰 카메라 라이브 미리보기
   python -m live_docent.main --source 0 --preview
   ```

### 치지직(CHZZK) 라이브 송출

치지직 스튜디오 → 설정 → **스트림 URL + 스트림 키**를 확인한 뒤:

```bash
export CHZZK_STREAM_URL="rtmp://<치지직 송출 서버>/<스트림 키>"
python -m live_docent.main --source 0
```

도슨트 음성은 로컬 TTS로 재생됩니다 — 시스템 오디오 출력을 블루투스로 연결된
AI 안경(Meta Oakley HSTN 등)으로 지정하면 **안경 오픈이어 스피커로 안내가 나갑니다.**

## AI 안경 연동 현황

| 방식 | 상태 |
|---|---|
| 안경 녹화본(POV mp4) → 파이프라인 | ✅ 지금 작동 |
| 폰/웹캠 라이브 → 파이프라인 → 치지직 | ✅ 지금 작동 |
| 안경 → 안경 스피커 음성 안내 (BT 오디오) | ✅ 지금 작동 |
| 안경 카메라 실시간 스트림 (Meta Wearables Device Access Toolkit) | 🔜 로드맵 |

## 로드맵

- [ ] Meta Wearables Device Access Toolkit 연동 — 안경 카메라 실시간 수신
- [ ] 라벨 OCR 결합 (시야 + 텍스트 이중 신호)
- [ ] Local RAG — 작품별 다단계 설명문·쉬운 말·접근성 설명 검색
- [ ] TTS 오디오를 송출 스트림에 믹싱
- [ ] Raspberry Pi / NVIDIA Orin 이식 및 벤치마크

## 왜 만들었나

SightSpace는 팝업·전시·페어처럼 짧게 열리는 물리 공간에서 AI 안경과 모바일 카메라가
실시간 안내·접근성 콘텐츠를 제공하도록 만드는 **디바이스 비종속 공간 context 인프라**를 만듭니다.
이 저장소는 그 핵심 루프(Vision → Context → Response)의 최소 작동 증명입니다.

## License

MIT
