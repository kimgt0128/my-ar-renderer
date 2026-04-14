import cv2 as cv
import numpy as np
import os
import glob

# ── 설정값 ──────────────────────────────────────────────────────────
_BASE          = os.path.dirname(os.path.abspath(__file__))
K_PATH         = os.path.join(_BASE, 'result', 'K.npy')
DIST_PATH      = os.path.join(_BASE, 'result', 'dist.npy')
SCREENSHOT_DIR = os.path.join(_BASE, 'screenshots')

BOARD_PATTERN  = (8, 4)   # 실제 영상에서 보이는 내부 코너 수 (보드 상단/하단 잘림)
BOARD_CELLSIZE = 0.03    # 3.0 cm (PDF 타이틀 기준)
BOARD_CRITERIA = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
# CALIB_CB_FAST_CHECK 제거 — 검출 민감도 향상 (false negative 방지)
BOARD_FLAGS    = (cv.CALIB_CB_ADAPTIVE_THRESH +
                  cv.CALIB_CB_NORMALIZE_IMAGE)
# ────────────────────────────────────────────────────────────────────

def make_house(cellsize):
    s = cellsize
    # (8,4) 보드 기준: col 0~7, row 0~3 범위 내에 배치 (col 2~6, row 0.5~2.5)
    base = s * np.array([
        [2, 0.5, 0], [6, 0.5, 0], [6, 2.5, 0], [2, 2.5, 0]
    ], dtype=np.float32)
    wall_top = s * np.array([
        [2, 0.5, -2], [6, 0.5, -2], [6, 2.5, -2], [2, 2.5, -2]
    ], dtype=np.float32)
    roof_peak = s * np.array([
        [4, 0.5, -3.5], [4, 2.5, -3.5]
    ], dtype=np.float32)
    return base, wall_top, roof_peak


def draw_house(img, base, wall_top, roof_peak, rvec, tvec, K, dist):
    def proj(pts):
        p, _ = cv.projectPoints(pts, rvec, tvec, K, dist)
        return np.int32(p).reshape(-1, 2)

    b  = proj(base)
    wt = proj(wall_top)
    rp = proj(roof_peak)

    # 바닥 (파란색)
    cv.polylines(img, [b],  True, (255, 100, 0), 2)
    # 벽 기둥 4개 (초록)
    for i in range(4):
        cv.line(img, tuple(b[i]), tuple(wt[i]), (0, 200, 0), 2)
    # 벽 상단 (초록)
    cv.polylines(img, [wt], True, (0, 200, 0), 2)
    # 지붕 앞/뒤 삼각형 (빨강)
    cv.polylines(img, [np.array([wt[0], wt[1], rp[0]])], True, (0, 0, 255), 2)
    cv.polylines(img, [np.array([wt[3], wt[2], rp[1]])], True, (0, 0, 255), 2)
    # 용마루 (노랑)
    cv.line(img, tuple(rp[0]), tuple(rp[1]), (0, 220, 220), 2)
    # 지붕 경사면
    cv.line(img, tuple(wt[0]), tuple(rp[1]), (0, 0, 255), 2)
    cv.line(img, tuple(wt[1]), tuple(rp[1]), (0, 0, 255), 2)
    cv.line(img, tuple(wt[2]), tuple(rp[0]), (0, 0, 255), 2)
    cv.line(img, tuple(wt[3]), tuple(rp[0]), (0, 0, 255), 2)


def main():
    K    = np.load(K_PATH)
    dist = np.load(DIST_PATH)
    print(f'[K 로드] fx={K[0,0]:.1f}, fy={K[1,1]:.1f}')

    obj_points = BOARD_CELLSIZE * np.array(
        [[c, r, 0] for r in range(BOARD_PATTERN[1])
                   for c in range(BOARD_PATTERN[0])],
        dtype=np.float32
    )
    base, wall_top, roof_peak = make_house(BOARD_CELLSIZE)

    # ── 동영상 자동 탐색 ──────────────────────────────────────────
    video_files = glob.glob(os.path.join(_BASE, 'videos', '*.mp4'))
    assert len(video_files) > 0, 'videos/ 폴더에 mp4 파일이 없습니다.'
    VIDEO_FILE = video_files[0]
    print(f'[영상] {os.path.basename(VIDEO_FILE)}')

    cap = cv.VideoCapture(VIDEO_FILE)
    assert cap.isOpened(), f'영상을 열 수 없습니다: {VIDEO_FILE}'
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    total   = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    n_saved = 0
    n_found = 0
    n_frame = 0
    print(f'[시작] 총 {total}프레임  |  s: 저장 / r: 처음으로 / ESC: 종료')

    while True:
        ret, img = cap.read()

        # ── 동영상 끝나면 자동 반복 ──────────────────────────────
        if not ret:
            cap.set(cv.CAP_PROP_POS_FRAMES, 0)
            n_frame = 0
            continue

        n_frame += 1
        h, w = img.shape[:2]

        # ── 절반 크기로 검출 (속도 향상) ─────────────────────────
        small = cv.resize(img, (w//2, h//2))
        gray_small = cv.cvtColor(small, cv.COLOR_BGR2GRAY)

        complete, img_pts = cv.findChessboardCorners(
            gray_small, BOARD_PATTERN, BOARD_FLAGS
        )

        if complete:
            # 좌표 원본 크기로 복원
            img_pts = img_pts * 2.0

            # 서브픽셀 정제 (원본 이미지 기준)
            gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            img_pts = cv.cornerSubPix(
                gray, img_pts, (11, 11), (-1, -1), BOARD_CRITERIA
            )

            ret_pnp, rvec, tvec = cv.solvePnP(obj_points, img_pts, K, dist)

            if ret_pnp:
                n_found += 1
                draw_house(img, base, wall_top, roof_peak, rvec, tvec, K, dist)

                R, _ = cv.Rodrigues(rvec)
                p = (-R.T @ tvec).flatten()
                cv.putText(img, f'XYZ: [{p[0]:.2f} {p[1]:.2f} {p[2]:.2f}]',
                           (10, 25), cv.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0))
                cv.putText(img, f'FOUND ({n_found})',
                           (10, 50), cv.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0))
        else:
            cv.putText(img, f'NOT FOUND  [{n_frame}/{total}]',
                       (10, 50), cv.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 255))

        # ── 프레임 번호 표시 ──────────────────────────────────────
        cv.putText(img, f'frame {n_frame}/{total}',
                   (10, h - 15), cv.FONT_HERSHEY_DUPLEX, 0.5, (180, 180, 180))

        cv.imshow('AR Renderer', img)
        key = cv.waitKey(1) & 0xFF

        if key == ord('s'):
            n_saved += 1
            fname = os.path.join(SCREENSHOT_DIR, f'ar_{n_saved:03d}.jpg')
            cv.imwrite(fname, img)
            print(f'  저장 → {fname}')
        elif key == ord('r'):
            # 처음으로 돌아가기
            cap.set(cv.CAP_PROP_POS_FRAMES, 0)
            n_frame = 0
            print('  처음으로 돌아갑니다.')
        elif key == 27:
            break

    cap.release()
    cv.destroyAllWindows()
    print(f'\n총 {n_frame}프레임 중 {n_found}프레임에서 집 렌더링 성공')


if __name__ == '__main__':
    main()