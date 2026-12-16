# Symmetric Corner Subpixel Refinement

Utilities for converting calibration images, detecting chessboard corners, and
reproducing/evaluating symmetric subpixel corner refinement from:

- Zezhun Shi, **Accurate Checkerboard Corner Detection under Defoucs**,
  arXiv:2410.13371v1.
  https://arxiv.org/html/2410.13371v1

## Requirements

Install the Python packages used by the scripts:

```powershell
pip install opencv-python numpy scipy pillow matplotlib
```

## Files

- `symmetric_subpixel.py`: Proposed symmetry-based subpixel refinement (Eq. 17)
  using properly scaled discrete gradients, bilinear interpolation, fixed-length
  residuals, and Levenberg-Marquardt (`scipy.optimize.least_squares`).
- `homography_subpixel.py`: Ref. [27] (Schops et al., Eq. 16) homography-based
  symmetry refinement baseline initialized from local chessboard homographies.
- `chessboard_corners.py`: Loads one image, detects chessboard corners, refines
  them with OpenCV, Proposed (Eq. 17), and Ref. [27] (Eq. 16), then saves a
  visual check image and CSV.
- `calibration_compare.py`: Runs camera calibration comparison across multiple
  views for OpenCV, Proposed, and Ref. [27], including a half-window size sweep
  (Paper Fig. 5 / Table 2) and 2D reprojection error vector plots (Paper Fig. 6).
- `test_refinement.py`: Unit tests covering gradient scaling, Jacobian accuracy,
  synthetic defocused corner localization, boundary stability, and Ref. [27].
- `tif_to_jpg.py`: Converts `.tif` / `.tiff` images to `.jpg`.

## Run Unit Tests

```powershell
python -m unittest test_refinement.py -v
```

## Convert TIFF To JPG

Convert a folder recursively:

```powershell
python tif_to_jpg.py calib_example -o jpg_output -r
```

Convert one file:

```powershell
python tif_to_jpg.py calib_example\Image1.tif -o jpg_output
```

Use `--overwrite` to replace existing JPG files.

## Single Image Corner Check

Edit the user settings at the top of `chessboard_corners.py`:

```python
IMAGE_PATH = Path("data") / "imgs" / "leftcamera" / "Im_L_1.png"

BOARD_COLS = 11
BOARD_ROWS = 7
RESIZE_SCALE = 1.0
HALF_WINDOW = 7
```

`BOARD_COLS` and `BOARD_ROWS` are the number of inner chessboard corners, not
the number of squares. `HALF_WINDOW` sets the shared half window width for all
methods (full window width is `2 * HALF_WINDOW + 1`; OpenCV `cornerSubPix`
`winSize` is also a half-window size).

Run:

```powershell
python chessboard_corners.py
```

Outputs:

- `chessboard_corners_compare_result.jpg`
- `chessboard_corners_compare.csv`

Visualization legend:

- Green dot: OpenCV `cornerSubPix`
- Red dot: Proposed symmetric refinement (Eq. 17)
- Yellow line: displacement between the two points

## Calibration Comparison & Paper Experiments

Edit the user settings at the top of `calibration_compare.py`:

```python
IMAGE_DIR = Path("data") / "imgs" / "leftcamera"
IMAGE_GLOB = "*.png"

BOARD_COLS = 11
BOARD_ROWS = 7
SQUARE_SIZE = 1.0

DETECT_SCALE = 1.0
OUTPUT_DIR = Path("calibration_compare_output")
INITIAL_DETECTOR = "classic"

HALF_WINDOW = 7
RUN_WINDOW_SWEEP = True
WINDOW_SWEEP_HALF_SIZES = list(range(3, 11))
RUN_REF27_BASELINE = True
CALIB_FLAGS = 0
```

`CALIB_FLAGS = 0` matches Paper Section 4.1 (OpenCV default: Zhang
initialization, 5-parameter Brown-Conrady distortion `k1, k2, p1, p2, k3`, and
up to 30 LM iterations).

Run:

```powershell
python calibration_compare.py
```

Outputs saved under `calibration_compare_output`:

- `calibration_summary.csv`: Single-window (`HALF_WINDOW`) calibration summary
- `per_view_errors.csv`: Per-view mean reprojection errors
- `corner_displacements.csv`: Per-corner displacements and LM diagnostics
- `visual_check/*_compare.jpg`: Visual corner comparison per image
- `window_sweep_summary.csv`: Metrics for `half_window = 3..10`
- `optimal_window_table2.csv`: Optimal-window summary (Paper Table 2 style)
- `window_sweep_fig5.png`: Reprojection error vs half-window plot (Paper Fig. 5)
- `reprojection_error_vectors_fig6.png`: 2D reprojection error vectors by view (Paper Fig. 6)

## Symmetric Subpixel Module

```python
from symmetric_subpixel import SymmetricRefineConfig, refine_symmetric_subpixel

config = SymmetricRefineConfig(
    half_window=7.0,
    num_samples=256,
    min_radius=0.0,
    rng_seed=0,
    max_nfev=80,
    eps=1e-5,
    max_displacement=1.0,
    gradient_method="central",
    use_smoothed_gradient=False,
)

symmetric_corners, infos = refine_symmetric_subpixel(
    gray=gray,
    initial_corners=opencv_corners,
    config=config,
)
```

Key implementation details aligned with the paper:

- Minimizes `sum_i (I(q + delta_i) - I(q - delta_i))^2` (Eq. 17) via LM.
- Computes properly scaled discrete gradients (`central` = `(I[x+1]-I[x-1])/2`,
  or normalized 3x3 `sobel` with `scale=1/8`) and bilinearly interpolates them
  for the analytical Jacobian.
- Fixes valid sample offsets per corner before LM so the residual vector length
  remains constant even near image boundaries.
- Rejects and keeps the initial corner if refinement moves farther than
  `max_displacement`, recording `reject_reason` in `SymmetricRefineInfo`.
