# my-ar-renderer

체스보드를 마커로 활용해 카메라 자세를 실시간 추정하고, 원하는 이미지를 보드 위에 AR 합성하는 렌더러입니다.

## 데모

> 체스보드 위에 고양이 이미지가 카메라 움직임을 따라 원근감 있게 합성됩니다.

<table>
  <tr>
    <th align="center">Before</th>
    <th align="center">After</th>
  </tr>
  <tr>
    <td align="center"><img src="ar_render_result/input.gif" width="420"/></td>
    <td align="center"><img src="ar_render_result/output.gif" width="420"/></td>
  </tr>
  <tr>
    <td align="center">원본 입력 영상</td>
    <td align="center">AR 합성 결과</td>
  </tr>
</table>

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

## 트러블슈팅

### 1. 체스보드 검출률 0% 문제

체스보드 패턴을 `(9, 6)`으로 설정했지만 모든 프레임에서 검출 실패.

**원인:** 입력 영상이 PDF 뷰어에서 **112% 확대** 상태로 촬영되어 보드의 위아래 행이 잘려 있었음. 실제 프레임에 온전히 들어온 내부 코너는 `(8, 4)`뿐이었다.

**해결:** 가능한 모든 패턴을 브루트포스로 탐색해 실제 검출 가능한 패턴을 확인.

```python
for cols in range(3, 12):
    for rows in range(3, 10):
        ok, _ = cv.findChessboardCorners(gray, (cols, rows), flags)
        if ok:
            print(f'FOUND: ({cols}, {rows})')  # → (8, 4)
```

`(9, 6)` → `(8, 4)` 수정 후 **검출률 0% → 32.7%** 로 개선.

---

### 2. `CALIB_CB_FAST_CHECK` 로 인한 과도한 false negative

속도 향상을 위해 추가한 플래그가 오히려 검출을 방해.

**원인:** `FAST_CHECK`는 체스보드 후보가 아닌 영역을 조기에 걸러내는데, 모니터에 띄운 보드처럼 배경이 복잡한 환경에서는 유효한 보드까지 거르는 경우가 생긴다.

**해결:** 플래그 제거. 반응 속도의 차이는 절반 크기(half-size) 검출로 충분히 보완.

---

### 3. AR 오브젝트가 보드 밖으로 벗어나는 문제

집 와이어프레임의 꼭짓점 좌표가 `row=4`까지 사용했지만 `(8, 4)` 보드의 유효 범위는 `row 0~3`.

**원인:** 패턴을 `(9, 6)` 기준으로 설계한 좌표를 그대로 사용했기 때문.

**해결:** AR 오브젝트 좌표를 `(8, 4)` 범위 내로 재조정 (`row 1~4` → `row 0.5~2.5`).

---

## 요구사항

```
opencv-python
numpy
```

## 카메라 캘리브레이션

`result/K.npy`, `result/dist.npy` 는 별도의 카메라 캘리브레이션 작업을 통해 사전에 구한 값입니다.
캘리브레이션 과정은 아래 저장소에서 확인할 수 있습니다.

> [kimgt0128's repositories](https://github.com/kimgt0128?tab=repositories)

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
