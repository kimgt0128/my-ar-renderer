# my-ar-renderer

체스보드를 마커로 활용해 카메라 자세를 실시간 추정하고, 원하는 이미지를 보드 위에 AR 합성하는 렌더러입니다.

## 데모

![AR Renderer Demo](ar_render_result/output.gif)

## 동작 원리

```
Video Frame
    │
    ├─ findChessboardCorners (절반 크기로 속도 향상)
    │
    ├─ cornerSubPix  →  solvePnP  →  rvec / tvec
    │
    └─ projectPoints  →  getPerspectiveTransform
               │
               └─ warpPerspective + alpha blend  →  AR Output
```

1. **체스보드 검출** — (8×4) 캘리브레이션 보드의 내부 코너 검출
2. **카메라 자세 추정** — 사전 캘리브레이션된 내부 파라미터(`K`, `dist`)로 PnP 풀이 → rvec/tvec 획득
3. **AR 합성** — 보드 평면 위 3D 직사각형에 PNG 원근 변환 후 alpha 블렌딩

## 주요 기능

- OpenCV만으로 구현한 실시간 AR 오버레이 (딥러닝 불필요)
- 배경 제거된 PNG(BGRA 4채널)라면 어떤 이미지든 AR 오브젝트로 사용 가능
- 카메라 움직임을 따라가는 원근감 있는 렌더링
- `s` 키: 스크린샷 저장 / `r` 키: 처음으로 / `ESC`: 종료

## 요구사항

```
opencv-python
numpy
```

## 실행 방법

```bash
# 캘리브레이션 결과를 result/ 에 배치
#   result/K.npy
#   result/dist.npy

# 입력 영상을 videos/ 에 배치
#   videos/*.mp4

# AR 오버레이 이미지를 images/ 에 배치
#   images/cat_img.png  (BGRA PNG, 배경 제거됨)

python ar_render.py
```

## 파일 구조

```
.
├── ar_render.py          # 메인 AR 렌더링 스크립트
├── images/
│   └── cat_img.png       # AR 오버레이 이미지 (BGRA, alpha 채널)
├── videos/
│   └── ar_input.mp4      # 입력 영상
├── result/
│   ├── K.npy             # 카메라 내부 파라미터
│   └── dist.npy          # 왜곡 계수
└── ar_render_result/
    └── output.gif        # 데모 결과
```
