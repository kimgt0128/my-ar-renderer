# my-ar-renderer

**Chessboard-based AR renderer** — detects a chessboard in real-time video, estimates camera pose via PnP, and overlays a custom image onto the board plane using perspective transformation and alpha blending.

## Demo

![AR Renderer Demo](ar_render_result/output.gif)

## How It Works

```
Video Frame
    │
    ├─ findChessboardCorners (half-size for speed)
    │
    ├─ cornerSubPix  →  solvePnP  →  rvec / tvec
    │
    └─ projectPoints  →  getPerspectiveTransform
               │
               └─ warpPerspective + alpha blend  →  AR Output
```

1. **Chessboard detection** — finds inner corners on a (8×4) calibration board
2. **Camera pose estimation** — solves PnP with pre-calibrated intrinsics (`K`, `dist`) to get rotation & translation vectors
3. **AR overlay** — projects a 3D rectangle on the board plane, warps a PNG image (with alpha channel) into it, and alpha-blends onto the frame

## Features

- Real-time AR overlay using only OpenCV (no deep learning)
- Supports any background-removed PNG (BGRA 4-channel) as the AR object
- Perspective-correct rendering that tracks camera motion
- `s` key: save screenshot / `r` key: restart / `ESC`: quit

## Requirements

```
opencv-python
numpy
```

## Usage

```bash
# Place calibration results in result/
#   result/K.npy
#   result/dist.npy

# Place input video in videos/
#   videos/*.mp4

# Place AR image in images/
#   images/cat_img.png  (BGRA PNG, background removed)

python ar_render.py
```

## File Structure

```
.
├── ar_render.py          # Main AR rendering script
├── images/
│   └── cat_img.png       # AR overlay image (BGRA, alpha channel)
├── videos/
│   └── ar_input.mp4      # Input video
├── result/
│   ├── K.npy             # Camera intrinsic matrix
│   └── dist.npy          # Distortion coefficients
└── ar_render_result/
    └── output.gif        # Demo result
```
