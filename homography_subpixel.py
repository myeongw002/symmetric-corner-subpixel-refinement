from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

try:
    from scipy.optimize import least_squares
except ImportError as exc:
    raise ImportError("This module requires scipy. Install with: pip install scipy") from exc

import cv2

from symmetric_subpixel import (
    BASE_BORDER_MARGIN,
    SymmetricRefineInfo,
    bilinear_sample,
    compute_discrete_gradients,
    make_symmetric_offsets,
    valid_points_mask,
)


MIN_PROJECTIVE_DENOM = 0.25


@dataclass(frozen=True)
class HomographyRefineConfig:
    half_window: float = 7.0
    num_samples: int = 256
    min_radius: float = 0.0
    rng_seed: int = 0
    max_nfev: int = 120
    eps: float = 1e-5
    max_displacement: float = 1.0
    gradient_method: Literal["central", "sobel"] = "central"
    use_smoothed_gradient: bool = False
    min_valid_pairs: int = 16
    sampling_shape: Literal["disk", "square"] = "disk"
    max_projective_norm: float = 0.05


def estimate_initial_projective_vectors(
    corners: np.ndarray,
    board_size: tuple[int, int] | None,
    max_projective_norm: float = 0.05,
) -> np.ndarray:
    """Estimate initial projective foreshortening vector w0 per corner from local grid homography.

    For a local homography H(s) = (A s + q) / (1 + v^T s) around s = 0, setting
    M = A - q v^T and pixel-scaled offset d = M s yields:
        H(s) = q + d / (1 + w^T d),   where w = M^{-T} v.
    """
    num_corners = len(corners)
    w0_all = np.zeros((num_corners, 2), dtype=np.float64)

    if board_size is None:
        return w0_all

    cols, rows = board_size
    if cols * rows != num_corners or cols < 2 or rows < 2:
        return w0_all

    grid = corners.reshape(rows, cols, 2)

    for r in range(rows):
        r0 = max(0, min(r - 1, rows - 3)) if rows >= 3 else 0
        r1 = min(rows, r0 + 3)
        for c in range(cols):
            c0 = max(0, min(c - 1, cols - 3)) if cols >= 3 else 0
            c1 = min(cols, c0 + 3)

            src_pts = []
            dst_pts = []
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    src_pts.append([float(cc - c), float(rr - r)])
                    dst_pts.append(grid[rr, cc])

            if len(src_pts) < 4:
                continue

            src_arr = np.asarray(src_pts, dtype=np.float64)
            dst_arr = np.asarray(dst_pts, dtype=np.float64)
            H, _ = cv2.findHomography(src_arr, dst_arr, method=0)
            if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
                continue

            H = H / H[2, 2]
            A = H[:2, :2]
            q_h = H[:2, 2]
            v = H[2, :2]
            M = A - np.outer(q_h, v)

            if abs(np.linalg.det(M)) < 1e-8:
                continue

            try:
                w0 = np.linalg.solve(M.T, v)
            except np.linalg.LinAlgError:
                continue

            if np.all(np.isfinite(w0)) and np.linalg.norm(w0) <= max_projective_norm:
                w0_all[r * cols + c] = w0

    return w0_all


def _project_symmetric_pairs(
    params: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = params[:2]
    w = params[2:4]

    wd = offsets @ w
    u_plus = 1.0 + wd
    u_minus = 1.0 - wd

    denom_ok = (u_plus > MIN_PROJECTIVE_DENOM) & (u_minus > MIN_PROJECTIVE_DENOM)
    safe_u_plus = np.where(denom_ok, u_plus, 1.0)
    safe_u_minus = np.where(denom_ok, u_minus, 1.0)

    p_plus = q[None, :] + offsets / safe_u_plus[:, None]
    p_minus = q[None, :] - offsets / safe_u_minus[:, None]
    return p_plus, p_minus, safe_u_plus, safe_u_minus, denom_ok


def homography_symmetry_residual(
    gray_float: np.ndarray,
    params: np.ndarray,
    fixed_offsets: np.ndarray,
    margin: float = BASE_BORDER_MARGIN,
) -> np.ndarray:
    """Evaluate r_i(q, w) = I(H(s_i)) - I(H(-s_i)) with fixed output length."""
    p_plus, p_minus, _, _, denom_ok = _project_symmetric_pairs(params, fixed_offsets)

    i_plus = bilinear_sample(gray_float, p_plus)
    i_minus = bilinear_sample(gray_float, p_minus)
    residual = i_plus - i_minus

    in_bounds = (
        denom_ok
        & valid_points_mask(p_plus, gray_float.shape, margin)
        & valid_points_mask(p_minus, gray_float.shape, margin)
    )
    if not np.all(in_bounds):
        residual = np.where(in_bounds, residual, 0.0)
    return residual


def homography_symmetry_jacobian(
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    params: np.ndarray,
    fixed_offsets: np.ndarray,
    margin: float = BASE_BORDER_MARGIN,
) -> np.ndarray:
    """Evaluate analytical Jacobian dr_i / d[qx, qy, wx, wy] with fixed shape (m, 4)."""
    p_plus, p_minus, u_plus, u_minus, denom_ok = _project_symmetric_pairs(
        params, fixed_offsets
    )

    gx_plus = bilinear_sample(grad_x, p_plus)
    gy_plus = bilinear_sample(grad_y, p_plus)
    gx_minus = bilinear_sample(grad_x, p_minus)
    gy_minus = bilinear_sample(grad_y, p_minus)

    dx = fixed_offsets[:, 0]
    dy = fixed_offsets[:, 1]

    # dp_plus/dw = -d d^T / u_plus^2, dp_minus/dw = -d d^T / u_minus^2
    # dr/dw = grad_plus^T dp_plus/dw - grad_minus^T dp_minus/dw
    dot_plus = (gx_plus * dx + gy_plus * dy) / (u_plus * u_plus)
    dot_minus = (gx_minus * dx + gy_minus * dy) / (u_minus * u_minus)
    w_coeff = -dot_plus + dot_minus

    jacobian = np.column_stack(
        [
            gx_plus - gx_minus,
            gy_plus - gy_minus,
            w_coeff * dx,
            w_coeff * dy,
        ]
    )

    in_bounds = (
        denom_ok
        & valid_points_mask(p_plus, grad_x.shape, margin)
        & valid_points_mask(p_minus, grad_x.shape, margin)
    )
    if not np.all(in_bounds):
        jacobian[~in_bounds] = 0.0
    return jacobian


def refine_one_corner_homography(
    gray_float: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    initial_q: np.ndarray,
    initial_w: np.ndarray,
    offsets: np.ndarray,
    config: HomographyRefineConfig,
) -> tuple[np.ndarray, SymmetricRefineInfo]:
    q0 = initial_q.astype(np.float64).copy()
    w0 = initial_w.astype(np.float64).copy()

    # Clamp initial w0 so all offsets remain safely away from the vanishing line.
    max_wd = float(np.max(np.abs(offsets @ w0))) if len(offsets) > 0 else 0.0
    if max_wd >= 0.5:
        w0 = np.zeros(2, dtype=np.float64)

    params0 = np.concatenate([q0, w0])
    p_plus0, p_minus0, _, _, denom_ok0 = _project_symmetric_pairs(params0, offsets)
    safe_margin = BASE_BORDER_MARGIN + max(config.max_displacement, 0.0)
    init_mask = (
        denom_ok0
        & valid_points_mask(p_plus0, gray_float.shape, safe_margin)
        & valid_points_mask(p_minus0, gray_float.shape, safe_margin)
    )
    if int(np.sum(init_mask)) < config.min_valid_pairs:
        init_mask = (
            denom_ok0
            & valid_points_mask(p_plus0, gray_float.shape, BASE_BORDER_MARGIN)
            & valid_points_mask(p_minus0, gray_float.shape, BASE_BORDER_MARGIN)
        )

    fixed_offsets = offsets[init_mask]
    valid_pairs0 = len(fixed_offsets)
    if valid_pairs0 < config.min_valid_pairs:
        return q0, SymmetricRefineInfo(
            cost=float("inf"),
            nfev=0,
            njev=0,
            converged=False,
            valid_pairs=valid_pairs0,
            displacement_from_initial=0.0,
            rejected=True,
            reject_reason="too_few_valid_pairs",
        )

    residual0 = homography_symmetry_residual(gray_float, params0, fixed_offsets)
    cost0 = 0.5 * float(np.dot(residual0, residual0))

    def fun(params: np.ndarray) -> np.ndarray:
        return homography_symmetry_residual(gray_float, params, fixed_offsets)

    def jac(params: np.ndarray) -> np.ndarray:
        return homography_symmetry_jacobian(grad_x, grad_y, params, fixed_offsets)

    try:
        result = least_squares(
            fun=fun,
            x0=params0,
            jac=jac,
            method="lm",
            x_scale="jac",
            max_nfev=config.max_nfev,
            xtol=config.eps,
            ftol=1e-10,
            gtol=1e-10,
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return q0, SymmetricRefineInfo(
            cost=cost0,
            nfev=0,
            njev=0,
            converged=False,
            valid_pairs=valid_pairs0,
            displacement_from_initial=0.0,
            rejected=True,
            reject_reason=f"optimizer_error: {type(exc).__name__}: {exc}",
        )

    params_refined = result.x.astype(np.float64)
    nfev = int(result.nfev)
    njev = int(result.njev) if result.njev is not None else 0

    if not np.all(np.isfinite(params_refined)):
        return q0, SymmetricRefineInfo(
            cost=cost0,
            nfev=nfev,
            njev=njev,
            converged=False,
            valid_pairs=valid_pairs0,
            displacement_from_initial=float("inf"),
            rejected=True,
            reject_reason="non_finite_result",
        )

    q_refined = params_refined[:2]
    w_refined = params_refined[2:4]
    displacement = float(np.linalg.norm(q_refined - q0))

    if displacement > config.max_displacement:
        return q0, SymmetricRefineInfo(
            cost=cost0,
            nfev=nfev,
            njev=njev,
            converged=False,
            valid_pairs=valid_pairs0,
            displacement_from_initial=displacement,
            rejected=True,
            reject_reason="max_displacement_exceeded",
        )

    if float(np.linalg.norm(w_refined)) > config.max_projective_norm:
        return q0, SymmetricRefineInfo(
            cost=cost0,
            nfev=nfev,
            njev=njev,
            converged=False,
            valid_pairs=valid_pairs0,
            displacement_from_initial=displacement,
            rejected=True,
            reject_reason="projective_norm_exceeded",
        )

    p_plus_f, p_minus_f, _, _, denom_ok_f = _project_symmetric_pairs(
        params_refined, fixed_offsets
    )
    final_mask = (
        denom_ok_f
        & valid_points_mask(p_plus_f, gray_float.shape, BASE_BORDER_MARGIN)
        & valid_points_mask(p_minus_f, gray_float.shape, BASE_BORDER_MARGIN)
    )
    valid_pairs_final = int(np.sum(final_mask))
    if valid_pairs_final < config.min_valid_pairs:
        return q0, SymmetricRefineInfo(
            cost=cost0,
            nfev=nfev,
            njev=njev,
            converged=False,
            valid_pairs=valid_pairs_final,
            displacement_from_initial=displacement,
            rejected=True,
            reject_reason="too_few_final_valid_pairs",
        )

    residual_final = homography_symmetry_residual(gray_float, params_refined, fixed_offsets)
    final_cost = 0.5 * float(np.dot(residual_final, residual_final))

    return q_refined, SymmetricRefineInfo(
        cost=final_cost,
        nfev=nfev,
        njev=njev,
        converged=bool(result.success),
        valid_pairs=valid_pairs_final,
        displacement_from_initial=displacement,
        rejected=False,
        reject_reason="",
    )


def refine_homography_subpixel(
    gray: np.ndarray,
    initial_corners: np.ndarray,
    board_size: tuple[int, int] | None = None,
    config: HomographyRefineConfig | None = None,
) -> tuple[np.ndarray, list[SymmetricRefineInfo]]:
    """Ref. [27] (Schops et al., Eq. 16) homography-based symmetry corner refinement."""
    if config is None:
        config = HomographyRefineConfig()

    gray_float = gray.astype(np.float64)
    grad_x, grad_y = compute_discrete_gradients(
        gray_float=gray_float,
        gradient_method=config.gradient_method,
        use_smoothed_gradient=config.use_smoothed_gradient,
    )

    offsets = make_symmetric_offsets(
        half_window=config.half_window,
        num_samples=config.num_samples,
        min_radius=config.min_radius,
        seed=config.rng_seed,
        sampling_shape=config.sampling_shape,
    )

    initial_w = estimate_initial_projective_vectors(
        corners=initial_corners,
        board_size=board_size,
        max_projective_norm=config.max_projective_norm,
    )

    refined = np.zeros_like(initial_corners, dtype=np.float64)
    infos: list[SymmetricRefineInfo] = []

    for idx, q0 in enumerate(initial_corners):
        q_refined, info = refine_one_corner_homography(
            gray_float=gray_float,
            grad_x=grad_x,
            grad_y=grad_y,
            initial_q=q0,
            initial_w=initial_w[idx],
            offsets=offsets,
            config=config,
        )
        refined[idx] = q_refined
        infos.append(info)

    return refined, infos
