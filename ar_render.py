import cv2 as cv
import numpy as np
import os
import glob

# ── 설정값 ──────────────────────────────────────────────────────────
_BASE          = os.path.dirname(os.path.abspath(__file__))
K_PATH         = os.path.join(_BASE, 'result', 'K.npy')
DIST_PATH      = os.path.join(_BASE, 'result', 'dist.npy')
CAT_PATH       = os.path.join(_BASE, 'images', 'cat_img.png')
SCREENSHOT_DIR = os.path.join(_BASE, 'screenshots')

BOARD_PATTERN  = (8, 4)   # 실제 영상에서 보이는 내부 코너 수 (보드 상단/하단 잘림)
BOARD_CELLSIZE = 0.03     # 3.0 cm (PDF 타이틀 기준)
BOARD_CRITERIA = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
BOARD_FLAGS    = (cv.CALIB_CB_ADAPTIVE_THRESH +
                  cv.CALIB_CB_NORMALIZE_IMAGE)
# ────────────────────────────────────────────────────────────────────

# 보드 위 고양이가 차지할 직사각형 꼭짓점 (3D, 보드 좌표계)
# col 1~7, row 0~3 — 보드 중앙을 거의 채우는 영역
def make_cat_rect(cellsize):
    s = cellsize
    return np.array([
        [1*s, 0*s, 0],  # top-left
        [7*s, 0*s, 0],  # top-right
        [7*s, 3*s, 0],  # bottom-right
        [1*s, 3*s, 0],  # bottom-left
    ], dtype=np.float32)


def overlay_cat(img, cat_bgra, cat_rect, rvec, tvec, K, dist):
    H_cat, W_cat = cat_bgra.shape[:2]

    # 3D 직사각형 → 화면 2D 좌표로 투영
    img_pts, _ = cv.projectPoints(cat_rect, rvec, tvec, K, dist)
    dst_pts = img_pts.reshape(-1, 2).astype(np.float32)

    # PNG 소스 4 꼭짓점 (TL, TR, BR, BL)
    src_pts = np.array([
        [0,         0        ],
        [W_cat - 1, 0        ],
        [W_cat - 1, H_cat - 1],
        [0,         H_cat - 1],
    ], dtype=np.float32)

    # 원근 변환 → 보드 영역에 맞게 워프
    h, w = img.shape[:2]
    M = cv.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv.warpPerspective(cat_bgra, M, (w, h))

    # alpha 블렌딩
    alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
    cat_bgr = warped[:, :, :3].astype(np.float32)

    img[:] = np.clip(
        img.astype(np.float32) * (1.0 - alpha) + cat_bgr * alpha,
        0, 255
    ).astype(np.uint8)


def main():
    K    = np.load(K_PATH)
    dist = np.load(DIST_PATH)
    print(f'[K 로드] fx={K[0,0]:.1f}, fy={K[1,1]:.1f}')

    cat_bgra = cv.imread(CAT_PATH, cv.IMREAD_UNCHANGED)
    assert cat_bgra is not None, f'고양이 이미지를 열 수 없습니다: {CAT_PATH}'
    assert cat_bgra.shape[2] == 4, 'PNG에 alpha 채널이 없습니다.'
    print(f'[고양이] {cat_bgra.shape[1]}x{cat_bgra.shape[0]} (BGRA)')

    obj_points = BOARD_CELLSIZE * np.array(
        [[c, r, 0] for r in range(BOARD_PATTERN[1])
                   for c in range(BOARD_PATTERN[0])],
        dtype=np.float32
    )
    cat_rect = make_cat_rect(BOARD_CELLSIZE)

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
            img_pts = img_pts * 2.0
            gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            img_pts = cv.cornerSubPix(
                gray, img_pts, (11, 11), (-1, -1), BOARD_CRITERIA
            )

            ret_pnp, rvec, tvec = cv.solvePnP(obj_points, img_pts, K, dist)

            if ret_pnp:
                n_found += 1
                overlay_cat(img, cat_bgra, cat_rect, rvec, tvec, K, dist)

                R, _ = cv.Rodrigues(rvec)
                p = (-R.T @ tvec).flatten()
                cv.putText(img, f'XYZ: [{p[0]:.2f} {p[1]:.2f} {p[2]:.2f}]',
                           (10, 25), cv.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0))
                cv.putText(img, f'FOUND ({n_found})',
                           (10, 50), cv.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0))
        else:
            cv.putText(img, f'NOT FOUND  [{n_frame}/{total}]',
                       (10, 50), cv.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 255))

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
            cap.set(cv.CAP_PROP_POS_FRAMES, 0)
            n_frame = 0
            print('  처음으로 돌아갑니다.')
        elif key == 27:
            break

    cap.release()
    cv.destroyAllWindows()
    print(f'\n총 {n_frame}프레임 중 {n_found}프레임에서 고양이 렌더링 성공')


if __name__ == '__main__':
    main()
