from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

try:
    from scipy.optimize import least_squares
except ImportError as exc:
    raise ImportError("This module requires scipy. Install with: pip install scipy") from exc


BASE_BORDER_MARGIN = 2.0


@dataclass(frozen=True)
class SymmetricRefineConfig:
    half_window: float = 7.0
    num_samples: int = 256
    min_radius: float = 0.0
    rng_seed: int = 0
    max_nfev: int = 80
    eps: float = 1e-5
    max_displacement: float = 1.0
    gradient_method: Literal["central", "sobel"] = "central"
    use_smoothed_gradient: bool = False
    min_valid_pairs: int = 8
    sampling_shape: Literal["disk", "square"] = "disk"


@dataclass
class SymmetricRefineInfo:
    cost: float
    nfev: int
    njev: int
    converged: bool
    valid_pairs: int
    displacement_from_initial: float
    rejected: bool
    reject_reason: str = ""

    @property
    def iterations(self) -> int:
        return self.nfev


def compute_discrete_gradients(
    gray_float: np.ndarray,
    gradient_method: Literal["central", "sobel"] = "central",
    use_smoothed_gradient: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute properly scaled discrete image gradients (intensity per pixel)."""
    if use_smoothed_gradient:
        grad_source = cv2.GaussianBlur(gray_float, (3, 3), 0)
    else:
        grad_source = gray_float

    if gradient_method == "central":
        # Exact central difference: (I[x+1] - I[x-1]) / 2
        grad_x = cv2.Sobel(grad_source, cv2.CV_64F, 1, 0, ksize=1, scale=0.5)
        grad_y = cv2.Sobel(grad_source, cv2.CV_64F, 0, 1, ksize=1, scale=0.5)
    elif gradient_method == "sobel":
        # Normalized 3x3 Sobel derivative (unscaled kernel sums to 8 on a unit ramp)
        grad_x = cv2.Sobel(grad_source, cv2.CV_64F, 1, 0, ksize=3, scale=1.0 / 8.0)
        grad_y = cv2.Sobel(grad_source, cv2.CV_64F, 0, 1, ksize=3, scale=1.0 / 8.0)
    else:
        raise ValueError(f"Unsupported gradient_method: {gradient_method!r}")

    return grad_x, grad_y


def make_symmetric_offsets(
    half_window: float,
    num_samples: int,
    min_radius: float = 0.0,
    seed: int = 0,
    sampling_shape: Literal["disk", "square"] = "disk",
) -> np.ndarray:
    """Randomly sample sub-pixel offsets delta_i within the refinement window."""
    if half_window <= 0.0:
        raise ValueError("half_window must be positive.")
    if min_radius < 0.0 or min_radius >= half_window:
        raise ValueError("min_radius must satisfy 0 <= min_radius < half_window.")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    rng = np.random.default_rng(seed)

    if sampling_shape == "disk":
        angles = rng.uniform(0.0, 2.0 * np.pi, size=num_samples)
        r2_min = min_radius * min_radius
        r2_max = half_window * half_window
        radii = np.sqrt(rng.uniform(r2_min, r2_max, size=num_samples))
        dx = radii * np.cos(angles)
        dy = radii * np.sin(angles)
        return np.column_stack([dx, dy]).astype(np.float64)

    if sampling_shape == "square":
        if min_radius == 0.0:
            return rng.uniform(-half_window, half_window, size=(num_samples, 2)).astype(np.float64)
        collected: list[np.ndarray] = []
        total = 0
        r2_min = min_radius * min_radius
        while total < num_samples:
            batch = rng.uniform(-half_window, half_window, size=(max(num_samples * 2, 64), 2))
            keep = (batch[:, 0] ** 2 + batch[:, 1] ** 2) >= r2_min
            valid = batch[keep]
            collected.append(valid)
            total += len(valid)
        return np.vstack(collected)[:num_samples].astype(np.float64)

    raise ValueError(f"Unsupported sampling_shape: {sampling_shape!r}")


def bilinear_sample(image: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]

    x = points_xy[:, 0]
    y = points_xy[:, 1]

    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)

    ia = image[y0c, x0c].astype(np.float64)
    ib = image[y0c, x1c].astype(np.float64)
    ic = image[y1c, x0c].astype(np.float64)
    id_ = image[y1c, x1c].astype(np.float64)

    # Use unclipped x0/y0 for exact fractional weights inside valid region.
    wa = (x1 - x) * (y1 - y)
    wb = (x - x0) * (y1 - y)
    wc = (x1 - x) * (y - y0)
    wd = (x - x0) * (y - y0)

    return wa * ia + wb * ib + wc * ic + wd * id_


def valid_points_mask(
    points_xy: np.ndarray,
    image_shape: tuple[int, int],
    margin: float = BASE_BORDER_MARGIN,
) -> np.ndarray:
    h, w = image_shape[:2]
    return (
        (points_xy[:, 0] >= margin)
        & (points_xy[:, 0] < w - 1 - margin)
        & (points_xy[:, 1] >= margin)
        & (points_xy[:, 1] < h - 1 - margin)
    )


def valid_symmetric_pairs_mask(
    q: np.ndarray,
    offsets: np.ndarray,
    image_shape: tuple[int, int],
    margin: float = BASE_BORDER_MARGIN,
) -> np.ndarray:
    p_plus = q[None, :] + offsets
    p_minus = q[None, :] - offsets
    return valid_points_mask(p_plus, image_shape, margin) & valid_points_mask(
        p_minus, image_shape, margin
    )


def symmetric_residual(
    gray_float: np.ndarray,
    q: np.ndarray,
    fixed_offsets: np.ndarray,
    margin: float = BASE_BORDER_MARGIN,
) -> np.ndarray:
    """Evaluate r_i(q) = I(q + delta_i) - I(q - delta_i) with fixed output length."""
    p_plus = q[None, :] + fixed_offsets
    p_minus = q[None, :] - fixed_offsets

    i_plus = bilinear_sample(gray_float, p_plus)
    i_minus = bilinear_sample(gray_float, p_minus)
    residual = i_plus - i_minus

    in_bounds = valid_points_mask(p_plus, gray_float.shape, margin) & valid_points_mask(
        p_minus, gray_float.shape, margin
    )
    if not np.all(in_bounds):
        residual = np.where(in_bounds, residual, 0.0)
    return residual


def symmetric_jacobian(
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    q: np.ndarray,
    fixed_offsets: np.ndarray,
    margin: float = BASE_BORDER_MARGIN,
) -> np.ndarray:
    """Evaluate dr_i/dq = grad I(q + delta_i) - grad I(q - delta_i) with fixed shape."""
    p_plus = q[None, :] + fixed_offsets
    p_minus = q[None, :] - fixed_offsets

    gx_plus = bilinear_sample(grad_x, p_plus)
    gy_plus = bilinear_sample(grad_y, p_plus)
    gx_minus = bilinear_sample(grad_x, p_minus)
    gy_minus = bilinear_sample(grad_y, p_minus)

    jacobian = np.column_stack([gx_plus - gx_minus, gy_plus - gy_minus])

    in_bounds = valid_points_mask(p_plus, grad_x.shape, margin) & valid_points_mask(
        p_minus, grad_x.shape, margin
    )
    if not np.all(in_bounds):
        jacobian[~in_bounds] = 0.0
    return jacobian


def symmetric_residual_and_jacobian(
    gray_float: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    q: np.ndarray,
    offsets: np.ndarray,
    min_valid_pairs: int,
    margin: float = BASE_BORDER_MARGIN,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Convenience helper returning (residual, jacobian, valid_pairs)."""
    mask = valid_symmetric_pairs_mask(q, offsets, gray_float.shape, margin=margin)
    valid_offsets = offsets[mask]
    valid_pairs = len(valid_offsets)

    if valid_pairs < min_valid_pairs:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            valid_pairs,
        )

    residual = symmetric_residual(gray_float, q, valid_offsets, margin=margin)
    jacobian = symmetric_jacobian(grad_x, grad_y, q, valid_offsets, margin=margin)
    return residual, jacobian, valid_pairs


def refine_one_corner_symmetric(
    gray_float: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    initial_q: np.ndarray,
    offsets: np.ndarray,
    config: SymmetricRefineConfig,
) -> tuple[np.ndarray, SymmetricRefineInfo]:
    q0 = initial_q.astype(np.float64).copy()

    # Select fixed valid offsets once before LM so residual length never changes.
    # Prefer a conservative safety margin that keeps all pairs in-bounds within max_displacement.
    safe_margin = BASE_BORDER_MARGIN + max(config.max_displacement, 0.0)
    init_mask = valid_symmetric_pairs_mask(q0, offsets, gray_float.shape, margin=safe_margin)
    if int(np.sum(init_mask)) < config.min_valid_pairs:
        init_mask = valid_symmetric_pairs_mask(
            q0, offsets, gray_float.shape, margin=BASE_BORDER_MARGIN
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

    residual0 = symmetric_residual(gray_float, q0, fixed_offsets)
    cost0 = 0.5 * float(np.dot(residual0, residual0))

    def fun(q: np.ndarray) -> np.ndarray:
        return symmetric_residual(gray_float, q, fixed_offsets)

    def jac(q: np.ndarray) -> np.ndarray:
        return symmetric_jacobian(grad_x, grad_y, q, fixed_offsets)

    try:
        result = least_squares(
            fun=fun,
            x0=q0,
            jac=jac,
            method="lm",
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

    q_refined = result.x.astype(np.float64)
    nfev = int(result.nfev)
    njev = int(result.njev) if result.njev is not None else 0

    if not np.all(np.isfinite(q_refined)):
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

    final_mask = valid_symmetric_pairs_mask(
        q_refined, fixed_offsets, gray_float.shape, margin=BASE_BORDER_MARGIN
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

    residual_final = symmetric_residual(gray_float, q_refined, fixed_offsets)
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


def refine_symmetric_subpixel(
    gray: np.ndarray,
    initial_corners: np.ndarray,
    config: SymmetricRefineConfig | None = None,
) -> tuple[np.ndarray, list[SymmetricRefineInfo]]:
    if config is None:
        config = SymmetricRefineConfig()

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

    refined = np.zeros_like(initial_corners, dtype=np.float64)
    infos: list[SymmetricRefineInfo] = []

    for idx, q0 in enumerate(initial_corners):
        q_refined, info = refine_one_corner_symmetric(
            gray_float=gray_float,
            grad_x=grad_x,
            grad_y=grad_y,
            initial_q=q0,
            offsets=offsets,
            config=config,
        )
        refined[idx] = q_refined
        infos.append(info)

    return refined, infos
