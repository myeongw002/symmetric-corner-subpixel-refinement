from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from homography_subpixel import HomographyRefineConfig, refine_homography_subpixel
from symmetric_subpixel import (
    SymmetricRefineConfig,
    SymmetricRefineInfo,
    refine_symmetric_subpixel,
)


# =========================
# User settings
# =========================
IMAGE_PATH = Path("data") / "imgs" / "leftcamera" / "Im_L_1.png"

BOARD_COLS = 11  # Number of inner corners along the chessboard columns.
BOARD_ROWS = 7  # Number of inner corners along the chessboard rows.

RESIZE_SCALE = 1.0  # Set to 1.0 if you do not want resizing.

OUTPUT_IMAGE_PATH = Path("chessboard_corners_compare_result.jpg")
OUTPUT_CSV_PATH = Path("chessboard_corners_compare.csv")

# Shared half window width (full window width = 2 * HALF_WINDOW + 1).
# Note: OpenCV cornerSubPix winSize is also a HALF window size.
HALF_WINDOW = 7

# OpenCV cornerSubPix parameters (unified with calibration_compare.py)
OPENCV_WIN_SIZE = (HALF_WINDOW, HALF_WINDOW)
OPENCV_ZERO_ZONE = (-1, -1)
OPENCV_CRITERIA = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    50,
    1e-4,
)

# Proposed symmetric refinement parameters (Eq. 17)
SYM_CONFIG = SymmetricRefineConfig(
    half_window=float(HALF_WINDOW),
    num_samples=256,
    min_radius=0.0,
    rng_seed=0,
    max_nfev=80,
    eps=1e-5,
    max_displacement=1.0,
    gradient_method="central",
    use_smoothed_gradient=False,
)

# Ref. [27] homography symmetry baseline parameters (Eq. 16)
HOMO_CONFIG = HomographyRefineConfig(
    half_window=float(HALF_WINDOW),
    num_samples=256,
    min_radius=0.0,
    rng_seed=0,
    max_nfev=120,
    eps=1e-5,
    max_displacement=1.0,
    gradient_method="central",
    use_smoothed_gradient=False,
)


def load_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return image


def resize_image(image: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return image

    if scale <= 0.0:
        raise ValueError("RESIZE_SCALE must be positive.")

    width = int(round(image.shape[1] * scale))
    height = int(round(image.shape[0] * scale))

    if width <= 0 or height <= 0:
        raise ValueError("Invalid resize scale.")

    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def detect_initial_chessboard_corners(
    gray: np.ndarray,
    board_size: tuple[int, int],
) -> np.ndarray:
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    found, corners = cv2.findChessboardCorners(gray, board_size, flags)
    if not found or corners is None:
        raise RuntimeError(
            f"Chessboard corners not found. Check board size: {board_size}"
        )

    return corners.astype(np.float64).reshape(-1, 2)


def refine_opencv_subpixel(
    gray: np.ndarray,
    initial_corners: np.ndarray,
) -> np.ndarray:
    corners = initial_corners.astype(np.float32).reshape(-1, 1, 2).copy()

    refined = cv2.cornerSubPix(
        gray,
        corners,
        winSize=OPENCV_WIN_SIZE,
        zeroZone=OPENCV_ZERO_ZONE,
        criteria=OPENCV_CRITERIA,
    )

    return refined.reshape(-1, 2).astype(np.float64)


def save_comparison_image(
    image: np.ndarray,
    opencv_corners: np.ndarray,
    symmetric_corners: np.ndarray,
    output_path: Path,
) -> None:
    result = image.copy()

    for idx, (cv_pt, sym_pt) in enumerate(zip(opencv_corners, symmetric_corners)):
        cv_xy = tuple(np.round(cv_pt).astype(int))
        sym_xy = tuple(np.round(sym_pt).astype(int))

        cv2.circle(result, cv_xy, 4, (0, 255, 0), -1)
        cv2.circle(result, sym_xy, 3, (0, 0, 255), -1)
        cv2.line(result, cv_xy, sym_xy, (0, 255, 255), 1)
        cv2.putText(
            result,
            str(idx),
            (cv_xy[0] + 4, cv_xy[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), result)


def save_comparison_csv(
    output_path: Path,
    initial_corners: np.ndarray,
    opencv_corners: np.ndarray,
    symmetric_corners: np.ndarray,
    symmetric_infos: list[SymmetricRefineInfo],
    homography_corners: np.ndarray,
    homography_infos: list[SymmetricRefineInfo],
    scale_x: float,
    scale_y: float,
) -> None:
    diff = symmetric_corners - opencv_corners
    dist = np.linalg.norm(diff, axis=1)
    homo_diff = homography_corners - opencv_corners
    homo_dist = np.linalg.norm(homo_diff, axis=1)
    inv_scale_x = 1.0 / scale_x
    inv_scale_y = 1.0 / scale_y

    header = (
        "corner_id,"
        "initial_x,initial_y,"
        "opencv_x,opencv_y,"
        "symmetric_x,symmetric_y,"
        "sym_minus_opencv_dx,sym_minus_opencv_dy,sym_minus_opencv_dist_px,"
        "homography_x,homography_y,"
        "homo_minus_opencv_dx,homo_minus_opencv_dy,homo_minus_opencv_dist_px,"
        "initial_x_original,initial_y_original,"
        "opencv_x_original,opencv_y_original,"
        "symmetric_x_original,symmetric_y_original,"
        "symmetric_cost,symmetric_nfev,symmetric_converged,"
        "symmetric_valid_pairs,symmetric_displacement_from_initial,symmetric_rejected,"
        "homography_cost,homography_nfev,homography_converged,homography_rejected"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write(header + "\n")
        for idx, (s_info, h_info) in enumerate(zip(symmetric_infos, homography_infos)):
            init_x, init_y = initial_corners[idx]
            cv_x, cv_y = opencv_corners[idx]
            sym_x, sym_y = symmetric_corners[idx]
            homo_x, homo_y = homography_corners[idx]
            dx, dy = diff[idx]
            hdx, hdy = homo_diff[idx]

            values = [
                f"{idx}",
                f"{init_x:.10f}",
                f"{init_y:.10f}",
                f"{cv_x:.10f}",
                f"{cv_y:.10f}",
                f"{sym_x:.10f}",
                f"{sym_y:.10f}",
                f"{dx:.10f}",
                f"{dy:.10f}",
                f"{dist[idx]:.10f}",
                f"{homo_x:.10f}",
                f"{homo_y:.10f}",
                f"{hdx:.10f}",
                f"{hdy:.10f}",
                f"{homo_dist[idx]:.10f}",
                f"{init_x * inv_scale_x:.10f}",
                f"{init_y * inv_scale_y:.10f}",
                f"{cv_x * inv_scale_x:.10f}",
                f"{cv_y * inv_scale_y:.10f}",
                f"{sym_x * inv_scale_x:.10f}",
                f"{sym_y * inv_scale_y:.10f}",
                f"{s_info.cost:.10f}",
                f"{s_info.nfev}",
                f"{int(s_info.converged)}",
                f"{s_info.valid_pairs}",
                f"{s_info.displacement_from_initial:.10f}",
                f"{int(s_info.rejected)}",
                f"{h_info.cost:.10f}",
                f"{h_info.nfev}",
                f"{int(h_info.converged)}",
                f"{int(h_info.rejected)}",
            ]
            f.write(",".join(values) + "\n")


def print_summary(
    label: str,
    opencv_corners: np.ndarray,
    refined_corners: np.ndarray,
    infos: list[SymmetricRefineInfo],
) -> None:
    diff = refined_corners - opencv_corners
    dist = np.linalg.norm(diff, axis=1)

    converged_count = sum(info.converged for info in infos)
    rejected_count = sum(info.rejected for info in infos)
    mean_nfev = float(np.mean([info.nfev for info in infos]))

    print(f"[{label}]")
    print(f"  Converged     : {converged_count}/{len(infos)}")
    print(f"  Rejected      : {rejected_count}/{len(infos)}")
    print(f"  Mean nfev     : {mean_nfev:.2f}")
    print(f"  mean dx       : {np.mean(diff[:, 0]):.6f} px")
    print(f"  mean dy       : {np.mean(diff[:, 1]):.6f} px")
    print(f"  mean distance : {np.mean(dist):.6f} px")
    print(f"  median dist   : {np.median(dist):.6f} px")
    print(f"  max distance  : {np.max(dist):.6f} px")


def main() -> None:
    board_size = (BOARD_COLS, BOARD_ROWS)

    image = load_image(IMAGE_PATH)
    image_proc = resize_image(image, RESIZE_SCALE)
    scale_x = image_proc.shape[1] / image.shape[1]
    scale_y = image_proc.shape[0] / image.shape[0]
    gray = cv2.cvtColor(image_proc, cv2.COLOR_BGR2GRAY)

    initial_corners = detect_initial_chessboard_corners(gray, board_size)
    opencv_corners = refine_opencv_subpixel(
        gray=gray,
        initial_corners=initial_corners,
    )
    symmetric_corners, symmetric_infos = refine_symmetric_subpixel(
        gray=gray,
        initial_corners=opencv_corners,
        config=SYM_CONFIG,
    )
    homography_corners, homography_infos = refine_homography_subpixel(
        gray=gray,
        initial_corners=opencv_corners,
        board_size=board_size,
        config=HOMO_CONFIG,
    )

    save_comparison_image(
        image=image_proc,
        opencv_corners=opencv_corners,
        symmetric_corners=symmetric_corners,
        output_path=OUTPUT_IMAGE_PATH,
    )
    save_comparison_csv(
        output_path=OUTPUT_CSV_PATH,
        initial_corners=initial_corners,
        opencv_corners=opencv_corners,
        symmetric_corners=symmetric_corners,
        symmetric_infos=symmetric_infos,
        homography_corners=homography_corners,
        homography_infos=homography_infos,
        scale_x=scale_x,
        scale_y=scale_y,
    )

    print(f"Found {len(opencv_corners)} corners (half_window={HALF_WINDOW}).")
    print("")
    print_summary("Proposed (Eq. 17) - OpenCV", opencv_corners, symmetric_corners, symmetric_infos)
    print("")
    print_summary("Ref. [27] (Eq. 16) - OpenCV", opencv_corners, homography_corners, homography_infos)
    print("")
    print(f"Saved result image: {OUTPUT_IMAGE_PATH}")
    print(f"Saved comparison CSV: {OUTPUT_CSV_PATH}")
    print("")
    print("Legend:")
    print("  Green dot  : OpenCV cornerSubPix")
    print("  Red dot    : Symmetric refinement (Proposed)")
    print("  Yellow line: Difference vector")


if __name__ == "__main__":
    main()
