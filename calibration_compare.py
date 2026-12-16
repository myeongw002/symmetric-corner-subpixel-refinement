from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from homography_subpixel import HomographyRefineConfig, refine_homography_subpixel
from symmetric_subpixel import (
    SymmetricRefineConfig,
    SymmetricRefineInfo,
    refine_symmetric_subpixel,
)


# ============================================================
# User settings
# ============================================================
IMAGE_DIR = Path("data") / "imgs" / "leftcamera"
IMAGE_GLOB = "*.png"

BOARD_COLS = 11  # Number of inner corners along chessboard columns.
BOARD_ROWS = 7  # Number of inner corners along chessboard rows.
SQUARE_SIZE = 1.0  # Real square size. Use mm, cm, m, or 1.0 if scale is not important.

# If the original image fails detection, set DETECT_SCALE to 0.5.
# The detected corners are then scaled back to original resolution and refined there.
DETECT_SCALE = 1.0

OUTPUT_DIR = Path("calibration_compare_output")

# Initial detection method:
#   "classic" : findChessboardCorners + cornerSubPix
#   "sb"      : findChessboardCornersSB for initial detection
INITIAL_DETECTOR = "classic"

# Shared half window width for single-window comparison.
# Full window width = 2 * HALF_WINDOW + 1 (matches OpenCV cornerSubPix winSize).
HALF_WINDOW = 7

# Window size sweep settings (Paper Fig. 5 tests half window widths 3..10).
RUN_WINDOW_SWEEP = True
WINDOW_SWEEP_HALF_SIZES = list(range(3, 11))

# Include Ref. [27] (Schops et al., Eq. 16 homography symmetry) baseline.
RUN_REF27_BASELINE = True

# OpenCV cornerSubPix parameters
OPENCV_WIN_SIZE = (HALF_WINDOW, HALF_WINDOW)
OPENCV_ZERO_ZONE = (-1, -1)
OPENCV_CRITERIA = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    50,
    1e-4,
)

# Symmetric refinement parameters (Proposed Eq. 17)
SYM_HALF_WINDOW = float(HALF_WINDOW)
SYM_NUM_SAMPLES = 256
SYM_MIN_RADIUS = 0.0
SYM_RNG_SEED = 0
SYM_MAX_NFEV = 80
SYM_EPS = 1e-5
SYM_MAX_DISPLACEMENT = 1.0  # reject if refined result moves too far from OpenCV result
SYM_GRADIENT_METHOD: Literal["central", "sobel"] = "central"
SYM_USE_SMOOTHED_GRADIENT = False
SYM_SAMPLING_SHAPE: Literal["disk", "square"] = "disk"

# Ref. [27] homography symmetry parameters (Eq. 16)
REF27_MAX_NFEV = 120

# Calibration flags.
# Start with 0 (Zhang init + k1, k2, p1, p2, k3 + 30 LM iters, matching Paper Sec. 4.1).
CALIB_FLAGS = 0


def make_sym_config(half_window: float) -> SymmetricRefineConfig:
    return SymmetricRefineConfig(
        half_window=float(half_window),
        num_samples=SYM_NUM_SAMPLES,
        min_radius=SYM_MIN_RADIUS,
        rng_seed=SYM_RNG_SEED,
        max_nfev=SYM_MAX_NFEV,
        eps=SYM_EPS,
        max_displacement=SYM_MAX_DISPLACEMENT,
        gradient_method=SYM_GRADIENT_METHOD,
        use_smoothed_gradient=SYM_USE_SMOOTHED_GRADIENT,
        sampling_shape=SYM_SAMPLING_SHAPE,
    )


def make_ref27_config(half_window: float) -> HomographyRefineConfig:
    return HomographyRefineConfig(
        half_window=float(half_window),
        num_samples=SYM_NUM_SAMPLES,
        min_radius=SYM_MIN_RADIUS,
        rng_seed=SYM_RNG_SEED,
        max_nfev=REF27_MAX_NFEV,
        eps=SYM_EPS,
        max_displacement=SYM_MAX_DISPLACEMENT,
        gradient_method=SYM_GRADIENT_METHOD,
        use_smoothed_gradient=SYM_USE_SMOOTHED_GRADIENT,
        sampling_shape=SYM_SAMPLING_SHAPE,
    )


@dataclass
class DetectedView:
    image_path: Path
    image_size: tuple[int, int]
    gray: np.ndarray
    initial_corners: np.ndarray


@dataclass
class ViewCorners:
    image_path: Path
    image_size: tuple[int, int]
    initial_corners: np.ndarray
    opencv_corners: np.ndarray
    symmetric_corners: np.ndarray
    symmetric_infos: list[SymmetricRefineInfo]
    homography_corners: np.ndarray | None = None
    homography_infos: list[SymmetricRefineInfo] | None = None


@dataclass
class CalibrationResult:
    method: str
    half_window: int
    rms: float
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    rvecs: tuple[np.ndarray, ...]
    tvecs: tuple[np.ndarray, ...]
    per_point_errors: np.ndarray
    per_view_mean_errors: np.ndarray
    per_view_error_vectors: list[np.ndarray]
    mean_error: float
    median_error: float
    max_error: float
    std_error: float


# ============================================================
# Basic IO and chessboard detection
# ============================================================
def list_images(image_dir: Path, image_glob: str) -> list[Path]:
    image_paths = sorted(image_dir.glob(image_glob))
    if not image_paths:
        raise FileNotFoundError(f"No images found: {image_dir / image_glob}")
    return image_paths


def load_gray(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    if raw.ndim == 2:
        gray = raw
        image = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR) if raw.dtype == np.uint8 else cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    elif raw.shape[2] == 4:
        image = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        image = raw
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return image, gray


def resize_for_detection(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return gray
    if scale <= 0.0:
        raise ValueError("DETECT_SCALE must be positive.")

    width = int(round(gray.shape[1] * scale))
    height = int(round(gray.shape[0] * scale))
    if width <= 0 or height <= 0:
        raise ValueError("Invalid DETECT_SCALE.")

    return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)


def detect_initial_chessboard_corners(
    gray_original: np.ndarray,
    board_size: tuple[int, int],
    detector: str,
    detect_scale: float,
) -> np.ndarray | None:
    gray_detect = resize_for_detection(gray_original, detect_scale)

    if detector == "classic":
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCorners(gray_detect, board_size, flags)
    elif detector == "sb":
        flags = (
            cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_EXHAUSTIVE
            | cv2.CALIB_CB_ACCURACY
        )
        found, corners = cv2.findChessboardCornersSB(gray_detect, board_size, flags)
    else:
        raise ValueError("INITIAL_DETECTOR must be 'classic' or 'sb'.")

    if not found or corners is None:
        return None

    corners = corners.astype(np.float64).reshape(-1, 2)

    if detect_scale != 1.0:
        scale_x = gray_detect.shape[1] / gray_original.shape[1]
        scale_y = gray_detect.shape[0] / gray_original.shape[0]
        corners[:, 0] /= scale_x
        corners[:, 1] /= scale_y

    return corners


def refine_opencv_subpixel(
    gray: np.ndarray,
    initial_corners: np.ndarray,
    half_window: int,
) -> np.ndarray:
    corners = initial_corners.astype(np.float32).reshape(-1, 1, 2).copy()
    refined = cv2.cornerSubPix(
        gray,
        corners,
        winSize=(half_window, half_window),
        zeroZone=OPENCV_ZERO_ZONE,
        criteria=OPENCV_CRITERIA,
    )
    return refined.reshape(-1, 2).astype(np.float64)


# ============================================================
# Calibration and reprojection evaluation
# ============================================================
def build_object_points(board_size: tuple[int, int], square_size: float) -> np.ndarray:
    cols, rows = board_size
    objp = np.zeros((rows * cols, 3), np.float32)
    grid_x, grid_y = np.meshgrid(np.arange(cols), np.arange(rows))
    objp[:, 0] = grid_x.reshape(-1) * square_size
    objp[:, 1] = grid_y.reshape(-1) * square_size
    return objp


def compute_reprojection_errors(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rvecs: Iterable[np.ndarray],
    tvecs: Iterable[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    all_errors: list[np.ndarray] = []
    per_view_means: list[float] = []
    per_view_vectors: list[np.ndarray] = []

    for objp, imgp, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
        projected = projected.reshape(-1, 2)
        imgp2 = imgp.reshape(-1, 2)
        vecs = projected - imgp2
        errors = np.linalg.norm(vecs, axis=1)
        all_errors.append(errors)
        per_view_means.append(float(np.mean(errors)))
        per_view_vectors.append(vecs.astype(np.float64))

    return (
        np.concatenate(all_errors),
        np.asarray(per_view_means, dtype=np.float64),
        per_view_vectors,
    )


def calibrate_and_evaluate(
    method: str,
    half_window: int,
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    image_size: tuple[int, int],
) -> CalibrationResult:
    image_points_cv = [pts.astype(np.float32).reshape(-1, 1, 2) for pts in image_points]
    object_points_cv = [pts.astype(np.float32).reshape(-1, 1, 3) for pts in object_points]

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points_cv,
        image_points_cv,
        image_size,
        None,
        None,
        flags=CALIB_FLAGS,
    )

    per_point_errors, per_view_mean_errors, per_view_vectors = compute_reprojection_errors(
        object_points=object_points,
        image_points=image_points,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        rvecs=rvecs,
        tvecs=tvecs,
    )

    return CalibrationResult(
        method=method,
        half_window=half_window,
        rms=float(rms),
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        rvecs=tuple(rvecs),
        tvecs=tuple(tvecs),
        per_point_errors=per_point_errors,
        per_view_mean_errors=per_view_mean_errors,
        per_view_error_vectors=per_view_vectors,
        mean_error=float(np.mean(per_point_errors)),
        median_error=float(np.median(per_point_errors)),
        max_error=float(np.max(per_point_errors)),
        std_error=float(np.std(per_point_errors)),
    )


# ============================================================
# Save outputs and plots
# ============================================================
def save_result_summary(results: list[CalibrationResult], output_path: Path) -> None:
    rows = []
    for res in results:
        dist = res.dist_coeffs.reshape(-1)
        padded_dist = np.full(8, np.nan, dtype=np.float64)
        padded_dist[: min(len(dist), len(padded_dist))] = dist[
            : min(len(dist), len(padded_dist))
        ]

        rows.append(
            [
                res.method,
                res.half_window,
                res.rms,
                res.mean_error,
                res.median_error,
                res.max_error,
                res.std_error,
                res.camera_matrix[0, 0],
                res.camera_matrix[1, 1],
                res.camera_matrix[0, 2],
                res.camera_matrix[1, 2],
                *padded_dist.tolist(),
            ]
        )

    header = [
        "method",
        "half_window",
        "rms",
        "mean_error_px",
        "median_error_px",
        "max_error_px",
        "std_error_px",
        "fx",
        "fy",
        "cx",
        "cy",
        "dist_0",
        "dist_1",
        "dist_2",
        "dist_3",
        "dist_4",
        "dist_5",
        "dist_6",
        "dist_7",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(str(v) for v in row) + "\n")


def save_per_view_errors(
    image_paths: list[Path],
    opencv_result: CalibrationResult,
    symmetric_result: CalibrationResult,
    homography_result: CalibrationResult | None,
    output_path: Path,
) -> None:
    rows = []
    for idx, image_path in enumerate(image_paths):
        e_cv = opencv_result.per_view_mean_errors[idx]
        e_sym = symmetric_result.per_view_mean_errors[idx]
        improvement = (e_cv - e_sym) / max(e_cv, 1e-12) * 100.0
        if homography_result is not None:
            e_ref = homography_result.per_view_mean_errors[idx]
            rows.append([idx, image_path.name, e_cv, e_sym, e_ref, improvement])
        else:
            rows.append([idx, image_path.name, e_cv, e_sym, improvement])

    if homography_result is not None:
        header = (
            "view_id,image,opencv_mean_error_px,symmetric_mean_error_px,"
            "ref27_mean_error_px,sym_improvement_over_opencv_percent"
        )
    else:
        header = "view_id,image,opencv_mean_error_px,symmetric_mean_error_px,improvement_percent"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write(header + "\n")
        for row in rows:
            f.write(",".join(str(v) for v in row) + "\n")


def save_corner_displacements(
    views: list[ViewCorners],
    output_path: Path,
) -> None:
    header = (
        "view_id,image,corner_id,"
        "opencv_x,opencv_y,symmetric_x,symmetric_y,"
        "sym_minus_opencv_dx,sym_minus_opencv_dy,sym_minus_opencv_dist_px,"
        "symmetric_cost,symmetric_nfev,symmetric_converged,"
        "symmetric_valid_pairs,symmetric_displacement_from_initial,"
        "symmetric_rejected,symmetric_reject_reason"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write(header + "\n")
        for view_id, view in enumerate(views):
            diff = view.symmetric_corners - view.opencv_corners
            dist = np.linalg.norm(diff, axis=1)
            for corner_id in range(len(view.opencv_corners)):
                info = view.symmetric_infos[corner_id]
                row = [
                    view_id,
                    view.image_path.name,
                    corner_id,
                    view.opencv_corners[corner_id, 0],
                    view.opencv_corners[corner_id, 1],
                    view.symmetric_corners[corner_id, 0],
                    view.symmetric_corners[corner_id, 1],
                    diff[corner_id, 0],
                    diff[corner_id, 1],
                    dist[corner_id],
                    info.cost,
                    info.nfev,
                    int(info.converged),
                    info.valid_pairs,
                    info.displacement_from_initial,
                    int(info.rejected),
                    info.reject_reason,
                ]
                f.write(",".join(str(v) for v in row) + "\n")


def save_visual_check_images(views: list[ViewCorners], output_dir: Path) -> None:
    vis_dir = output_dir / "visual_check"
    vis_dir.mkdir(parents=True, exist_ok=True)

    for view in views:
        image = cv2.imread(str(view.image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue

        for cv_pt, sym_pt in zip(view.opencv_corners, view.symmetric_corners):
            cv_xy = tuple(np.round(cv_pt).astype(int))
            sym_xy = tuple(np.round(sym_pt).astype(int))
            cv2.circle(image, cv_xy, 4, (0, 255, 0), -1)  # OpenCV: green
            cv2.circle(image, sym_xy, 3, (0, 0, 255), -1)  # Proposed: red
            cv2.line(image, cv_xy, sym_xy, (0, 255, 255), 1)  # Difference: yellow

        cv2.imwrite(str(vis_dir / f"{view.image_path.stem}_compare.jpg"), image)


def save_window_sweep_plot(
    sweep_results: dict[str, list[CalibrationResult]],
    output_path: Path,
) -> None:
    """Save Paper Fig. 5 style plot: reprojection errors vs half window width."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    styles = {
        "OpenCV": dict(color="#b22222", linestyle="--", marker="o", linewidth=1.8),
        "Proposed": dict(color="#228b22", linestyle="-", marker="s", linewidth=2.0),
        "Ref.[27]": dict(color="#1e40af", linestyle=":", marker="D", linewidth=1.8),
    }

    for ax, metric, title in [
        (axes[0], "mean_error", "Average Reprojection Error (Paper Fig. 5)"),
        (axes[1], "median_error", "Median Reprojection Error"),
    ]:
        for label, results in sweep_results.items():
            hws = [r.half_window for r in results]
            vals = [getattr(r, metric) for r in results]
            ax.plot(hws, vals, label=label, **styles.get(label, {}))

        ax.set_xlabel("Half Window Width (pixel)")
        ax.set_ylabel("Reprojection Error (pixel)")
        ax.set_title(title)
        ax.set_xticks(WINDOW_SWEEP_HALF_SIZES)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_error_vectors_plot(
    results_by_label: list[tuple[str, CalibrationResult]],
    output_path: Path,
) -> None:
    """Save Paper Fig. 6 style 2D reprojection error vector scatter plots."""
    n_methods = len(results_by_label)
    fig, axes = plt.subplots(1, n_methods, figsize=(4.6 * n_methods, 4.9), sharex=True, sharey=True)
    if n_methods == 1:
        axes = [axes]

    all_abs = []
    for _, res in results_by_label:
        for vecs in res.per_view_error_vectors:
            if len(vecs) > 0:
                all_abs.append(np.max(np.abs(vecs)))
    limit = max(0.25, float(np.ceil(max(all_abs, default=0.4) * 10.0) / 10.0))

    cmap = plt.get_cmap("tab20")

    for ax, (label, res) in zip(axes, results_by_label):
        for view_idx, vecs in enumerate(res.per_view_error_vectors):
            color = cmap(view_idx % 20)
            ax.scatter(
                vecs[:, 0],
                vecs[:, 1],
                s=14,
                marker="x",
                color=[color],
                alpha=0.75,
                linewidths=0.9,
            )

        ax.axhline(0.0, color="gray", linewidth=0.7, linestyle="--")
        ax.axvline(0.0, color="gray", linewidth=0.7, linestyle="--")
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            f"{label} (hw={res.half_window})\nmean={res.mean_error:.4f}, med={res.median_error:.4f}"
        )
        ax.set_xlabel("Reprojection Error X (pixel)")
        ax.grid(True, linestyle=":", alpha=0.35)

    axes[0].set_ylabel("Reprojection Error Y (pixel)")
    fig.tight_layout(pad=1.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ============================================================
# Main pipeline
# ============================================================
def detect_all_views(image_paths: list[Path]) -> tuple[list[DetectedView], tuple[int, int]]:
    board_size = (BOARD_COLS, BOARD_ROWS)
    detected_views: list[DetectedView] = []
    used_image_size: tuple[int, int] | None = None

    for image_path in image_paths:
        _, gray = load_gray(image_path)
        image_size = (gray.shape[1], gray.shape[0])

        if used_image_size is None:
            used_image_size = image_size
        elif image_size != used_image_size:
            print(
                f"[SKIP] {image_path.name}: image size mismatch {image_size} != {used_image_size}"
            )
            continue

        initial = detect_initial_chessboard_corners(
            gray_original=gray,
            board_size=board_size,
            detector=INITIAL_DETECTOR,
            detect_scale=DETECT_SCALE,
        )

        if initial is None:
            print(f"[SKIP] {image_path.name}: chessboard not found")
            continue

        if len(initial) != BOARD_COLS * BOARD_ROWS:
            print(f"[SKIP] {image_path.name}: invalid corner count {len(initial)}")
            continue

        detected_views.append(
            DetectedView(
                image_path=image_path,
                image_size=image_size,
                gray=gray,
                initial_corners=initial,
            )
        )

    if used_image_size is None:
        raise RuntimeError("No valid image was loaded.")
    if len(detected_views) < 3:
        raise RuntimeError(
            f"Only {len(detected_views)} valid views found. Calibration needs multiple views."
        )

    return detected_views, used_image_size


def evaluate_at_half_window(
    detected_views: list[DetectedView],
    image_size: tuple[int, int],
    half_window: int,
    verbose: bool = True,
) -> tuple[
    list[ViewCorners],
    CalibrationResult,
    CalibrationResult,
    CalibrationResult | None,
]:
    board_size = (BOARD_COLS, BOARD_ROWS)
    objp = build_object_points(board_size, SQUARE_SIZE)
    sym_config = make_sym_config(float(half_window))
    ref27_config = make_ref27_config(float(half_window))

    views: list[ViewCorners] = []
    object_points: list[np.ndarray] = []
    opencv_points: list[np.ndarray] = []
    symmetric_points: list[np.ndarray] = []
    homography_points: list[np.ndarray] = []

    for dv in detected_views:
        opencv_corners = refine_opencv_subpixel(dv.gray, dv.initial_corners, half_window)

        # Paper Fig. 5 protocol: refine with OpenCV first, then run each method within the window.
        symmetric_corners, symmetric_infos = refine_symmetric_subpixel(
            dv.gray,
            opencv_corners,
            config=sym_config,
        )

        homo_corners: np.ndarray | None = None
        homo_infos: list[SymmetricRefineInfo] | None = None
        if RUN_REF27_BASELINE:
            homo_corners, homo_infos = refine_homography_subpixel(
                dv.gray,
                opencv_corners,
                board_size=board_size,
                config=ref27_config,
            )
            homography_points.append(homo_corners.copy())

        views.append(
            ViewCorners(
                image_path=dv.image_path,
                image_size=dv.image_size,
                initial_corners=dv.initial_corners,
                opencv_corners=opencv_corners,
                symmetric_corners=symmetric_corners,
                symmetric_infos=symmetric_infos,
                homography_corners=homo_corners,
                homography_infos=homo_infos,
            )
        )
        object_points.append(objp.copy())
        opencv_points.append(opencv_corners.copy())
        symmetric_points.append(symmetric_corners.copy())

        if verbose:
            sym_rej = sum(info.rejected for info in symmetric_infos)
            sym_conv = sum(info.converged for info in symmetric_infos)
            extra = ""
            if homo_infos is not None:
                h_rej = sum(info.rejected for info in homo_infos)
                extra = f", ref27_rejected={h_rej}/{len(homo_infos)}"
            print(
                f"[OK] {dv.image_path.name}: corners={len(dv.initial_corners)}, "
                f"sym_converged={sym_conv}/{len(symmetric_infos)}, "
                f"sym_rejected={sym_rej}/{len(symmetric_infos)}{extra}"
            )

    opencv_result = calibrate_and_evaluate(
        method="opencv_cornerSubPix",
        half_window=half_window,
        object_points=object_points,
        image_points=opencv_points,
        image_size=image_size,
    )
    symmetric_result = calibrate_and_evaluate(
        method="proposed_symmetric",
        half_window=half_window,
        object_points=object_points,
        image_points=symmetric_points,
        image_size=image_size,
    )
    homography_result: CalibrationResult | None = None
    if RUN_REF27_BASELINE:
        homography_result = calibrate_and_evaluate(
            method="ref27_homography",
            half_window=half_window,
            object_points=object_points,
            image_points=homography_points,
            image_size=image_size,
        )

    return views, opencv_result, symmetric_result, homography_result


def print_comparison(
    title: str,
    opencv_result: CalibrationResult,
    symmetric_result: CalibrationResult,
    homography_result: CalibrationResult | None,
) -> None:
    def improvement(base_val: float, new_val: float) -> float:
        return (base_val - new_val) / max(base_val, 1e-12) * 100.0

    print(f"\n================ {title} ================")
    print(f"Used views: {len(opencv_result.per_view_mean_errors)}")

    if homography_result is not None:
        print(
            "\nMetric                       OpenCV     Proposed     Ref.[27]   Prop vs CV   Prop vs Ref27"
        )
        print(
            "-------------------------------------------------------------------------------------------"
        )
        for name, cv_v, prop_v, ref_v in [
            ("RMS reprojection error", opencv_result.rms, symmetric_result.rms, homography_result.rms),
            ("Mean reprojection error", opencv_result.mean_error, symmetric_result.mean_error, homography_result.mean_error),
            ("Median reprojection error", opencv_result.median_error, symmetric_result.median_error, homography_result.median_error),
            ("Max reprojection error", opencv_result.max_error, symmetric_result.max_error, homography_result.max_error),
        ]:
            print(
                f"{name:27s} {cv_v:9.6f}  {prop_v:10.6f}  {ref_v:10.6f}  "
                f"{improvement(cv_v, prop_v):+10.2f}%  {improvement(ref_v, prop_v):+12.2f}%"
            )
    else:
        print("\nMetric                         OpenCV        Proposed      Improvement")
        print("----------------------------------------------------------------------")
        for name, cv_v, prop_v in [
            ("RMS reprojection error", opencv_result.rms, symmetric_result.rms),
            ("Mean reprojection error", opencv_result.mean_error, symmetric_result.mean_error),
            ("Median reprojection error", opencv_result.median_error, symmetric_result.median_error),
            ("Max reprojection error", opencv_result.max_error, symmetric_result.max_error),
        ]:
            print(
                f"{name:27s} {cv_v:10.6f}  {prop_v:10.6f}  {improvement(cv_v, prop_v):+10.2f}%"
            )

    print(f"\nOpenCV (hw={opencv_result.half_window}) K & dist:")
    print(opencv_result.camera_matrix)
    print(opencv_result.dist_coeffs.ravel())

    print(f"\nProposed (hw={symmetric_result.half_window}) K & dist:")
    print(symmetric_result.camera_matrix)
    print(symmetric_result.dist_coeffs.ravel())

    if homography_result is not None:
        print(f"\nRef.[27] (hw={homography_result.half_window}) K & dist:")
        print(homography_result.camera_matrix)
        print(homography_result.dist_coeffs.ravel())


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(IMAGE_DIR, IMAGE_GLOB)
    print(f"Found {len(image_paths)} candidate images.")

    detected_views, image_size = detect_all_views(image_paths)
    print(f"Detected chessboard in {len(detected_views)}/{len(image_paths)} images ({image_size[0]}x{image_size[1]}).")

    # 1. Single-window comparison at HALF_WINDOW
    views, opencv_result, symmetric_result, homography_result = evaluate_at_half_window(
        detected_views=detected_views,
        image_size=image_size,
        half_window=HALF_WINDOW,
        verbose=True,
    )

    print_comparison(
        f"Calibration Comparison (half_window={HALF_WINDOW})",
        opencv_result,
        symmetric_result,
        homography_result,
    )

    single_results = [opencv_result, symmetric_result]
    if homography_result is not None:
        single_results.append(homography_result)

    save_result_summary(single_results, OUTPUT_DIR / "calibration_summary.csv")
    save_per_view_errors(
        [v.image_path for v in views],
        opencv_result,
        symmetric_result,
        homography_result,
        OUTPUT_DIR / "per_view_errors.csv",
    )
    save_corner_displacements(views, OUTPUT_DIR / "corner_displacements.csv")
    save_visual_check_images(views, OUTPUT_DIR)

    # 2. Window size sweep (Paper Fig. 5 & Table 2) and Fig. 6 error vector plot
    if RUN_WINDOW_SWEEP:
        print(f"\nRunning window size sweep over half_window = {WINDOW_SWEEP_HALF_SIZES}...")
        sweep_map: dict[str, list[CalibrationResult]] = {
            "OpenCV": [],
            "Proposed": [],
        }
        if RUN_REF27_BASELINE:
            sweep_map["Ref.[27]"] = []

        all_sweep_rows: list[CalibrationResult] = []
        for hw in WINDOW_SWEEP_HALF_SIZES:
            if hw == HALF_WINDOW:
                cv_res, sym_res, ref_res = opencv_result, symmetric_result, homography_result
            else:
                _, cv_res, sym_res, ref_res = evaluate_at_half_window(
                    detected_views=detected_views,
                    image_size=image_size,
                    half_window=hw,
                    verbose=False,
                )

            sweep_map["OpenCV"].append(cv_res)
            sweep_map["Proposed"].append(sym_res)
            all_sweep_rows.extend([cv_res, sym_res])

            line = (
                f"  hw={hw:2d} | OpenCV mean={cv_res.mean_error:.5f} (med={cv_res.median_error:.5f}) | "
                f"Proposed mean={sym_res.mean_error:.5f} (med={sym_res.median_error:.5f})"
            )
            if ref_res is not None:
                sweep_map["Ref.[27]"].append(ref_res)
                all_sweep_rows.append(ref_res)
                line += f" | Ref.[27] mean={ref_res.mean_error:.5f} (med={ref_res.median_error:.5f})"
            print(line)

        save_result_summary(all_sweep_rows, OUTPUT_DIR / "window_sweep_summary.csv")
        save_window_sweep_plot(sweep_map, OUTPUT_DIR / "window_sweep_fig5.png")

        best_cv = min(sweep_map["OpenCV"], key=lambda r: r.mean_error)
        best_sym = min(sweep_map["Proposed"], key=lambda r: r.mean_error)
        best_ref = (
            min(sweep_map["Ref.[27]"], key=lambda r: r.mean_error)
            if "Ref.[27]" in sweep_map
            else None
        )

        print_comparison(
            "Optimal Window Summary (Paper Table 2 Style)",
            best_cv,
            best_sym,
            best_ref,
        )

        optimal_rows = [best_cv, best_sym] + ([best_ref] if best_ref is not None else [])
        save_result_summary(optimal_rows, OUTPUT_DIR / "optimal_window_table2.csv")

        vector_items: list[tuple[str, CalibrationResult]] = [
            ("OpenCV", best_cv),
            ("Proposed", best_sym),
        ]
        if best_ref is not None:
            vector_items.append(("Ref.[27]", best_ref))
        save_error_vectors_plot(vector_items, OUTPUT_DIR / "reprojection_error_vectors_fig6.png")
    else:
        vector_items = [("OpenCV", opencv_result), ("Proposed", symmetric_result)]
        if homography_result is not None:
            vector_items.append(("Ref.[27]", homography_result))
        save_error_vectors_plot(vector_items, OUTPUT_DIR / "reprojection_error_vectors_fig6.png")

    print("\nSaved outputs:")
    print(f"  {OUTPUT_DIR / 'calibration_summary.csv'}")
    print(f"  {OUTPUT_DIR / 'per_view_errors.csv'}")
    print(f"  {OUTPUT_DIR / 'corner_displacements.csv'}")
    print(f"  {OUTPUT_DIR / 'visual_check'}")
    if RUN_WINDOW_SWEEP:
        print(f"  {OUTPUT_DIR / 'window_sweep_summary.csv'}")
        print(f"  {OUTPUT_DIR / 'optimal_window_table2.csv'}")
        print(f"  {OUTPUT_DIR / 'window_sweep_fig5.png'}")
    print(f"  {OUTPUT_DIR / 'reprojection_error_vectors_fig6.png'}")


if __name__ == "__main__":
    main()
