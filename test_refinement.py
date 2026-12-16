from __future__ import annotations

import unittest

import cv2
import numpy as np

from homography_subpixel import (
    HomographyRefineConfig,
    homography_symmetry_jacobian,
    homography_symmetry_residual,
    refine_homography_subpixel,
)
from symmetric_subpixel import (
    SymmetricRefineConfig,
    compute_discrete_gradients,
    make_symmetric_offsets,
    refine_symmetric_subpixel,
    symmetric_jacobian,
    symmetric_residual,
)


def make_synthetic_defocused_corner(
    size: int = 81,
    center: tuple[float, float] = (40.37, 39.64),
    angle_rad: float = np.pi / 7.0,
    sigma: float = 1.5,
    white: float = 220.0,
    black: float = 40.0,
    oversample: int = 9,
) -> np.ndarray:
    """Render a defocused checkerboard corner via high-res oversampling + Gaussian PSF."""
    cx, cy = center
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)

    sub_offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)

    acc = np.zeros((size, size), dtype=np.float64)
    for oy in sub_offsets:
        for ox in sub_offsets:
            dx = (xs + ox) - cx
            dy = (ys + oy) - cy
            u = c * dx + s * dy
            v = -s * dx + c * dy
            pattern = np.where((u * v) >= 0.0, white, black)
            acc += pattern

    ideal = acc / (oversample * oversample)
    ksize = int(2 * np.ceil(4.0 * sigma) + 1)
    blurred = cv2.GaussianBlur(ideal, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return blurred


class TestSymmetricSubpixelRefinement(unittest.TestCase):
    def test_gradient_scale_on_linear_ramp(self) -> None:
        ys, xs = np.mgrid[0:32, 0:32].astype(np.float64)
        ramp = 3.5 * xs - 2.25 * ys + 10.0

        for method in ("central", "sobel"):
            gx, gy = compute_discrete_gradients(
                ramp, gradient_method=method, use_smoothed_gradient=False
            )
            np.testing.assert_allclose(gx[2:-2, 2:-2], 3.5, atol=1e-10)
            np.testing.assert_allclose(gy[2:-2, 2:-2], -2.25, atol=1e-10)

    def test_proposed_jacobian_matches_finite_difference(self) -> None:
        # On a bilinear saddle I(x, y) = c*(x-x0)*(y-y0), bilinear interpolation of
        # central differences equals the exact derivative of bilinear_sample.
        ys, xs = np.mgrid[0:64, 0:64].astype(np.float64)
        img = 1.5 * (xs - 30.0) * (ys - 31.0) + 0.7 * xs - 0.4 * ys + 10.0
        gx, gy = compute_discrete_gradients(img, gradient_method="central")
        offsets = make_symmetric_offsets(half_window=6.0, num_samples=128, seed=42)
        q = np.array([32.35, 30.62], dtype=np.float64)

        jac_analytic = symmetric_jacobian(gx, gy, q, offsets)

        eps = 1e-6
        jac_fd = np.zeros_like(jac_analytic)
        for dim in range(2):
            dq = np.zeros(2, dtype=np.float64)
            dq[dim] = eps
            r_plus = symmetric_residual(img, q + dq, offsets)
            r_minus = symmetric_residual(img, q - dq, offsets)
            jac_fd[:, dim] = (r_plus - r_minus) / (2.0 * eps)

        rel_err = np.linalg.norm(jac_analytic - jac_fd) / np.linalg.norm(jac_fd)
        self.assertLess(rel_err, 1e-7)

    def test_homography_jacobian_matches_finite_difference(self) -> None:
        ys, xs = np.mgrid[0:64, 0:64].astype(np.float64)
        img = 1.5 * (xs - 30.0) * (ys - 31.0) + 0.7 * xs - 0.4 * ys + 10.0
        gx, gy = compute_discrete_gradients(img, gradient_method="central")
        offsets = make_symmetric_offsets(half_window=6.0, num_samples=128, seed=42)
        params = np.array([32.35, 30.62, 0.004, -0.003], dtype=np.float64)

        jac_analytic = homography_symmetry_jacobian(gx, gy, params, offsets)

        eps = 1e-7
        jac_fd = np.zeros_like(jac_analytic)
        for dim in range(4):
            dp = np.zeros(4, dtype=np.float64)
            dp[dim] = eps
            r_plus = homography_symmetry_residual(img, params + dp, offsets)
            r_minus = homography_symmetry_residual(img, params - dp, offsets)
            jac_fd[:, dim] = (r_plus - r_minus) / (2.0 * eps)

        rel_err = np.linalg.norm(jac_analytic - jac_fd) / np.linalg.norm(jac_fd)
        self.assertLess(rel_err, 1e-6)

    def test_synthetic_defocused_corner_accuracy_across_sigma(self) -> None:
        true_center = np.array([40.37, 39.64], dtype=np.float64)
        init_corner = np.array([[40.82, 39.21]], dtype=np.float64)

        for sigma in (0.7, 1.0, 1.5, 2.0):
            img = make_synthetic_defocused_corner(
                center=(float(true_center[0]), float(true_center[1])),
                sigma=sigma,
            )
            cfg = SymmetricRefineConfig(
                half_window=6.0,
                num_samples=256,
                min_radius=0.0,
                rng_seed=0,
                max_nfev=80,
                eps=1e-6,
                max_displacement=1.5,
                gradient_method="central",
                use_smoothed_gradient=False,
            )
            refined, infos = refine_symmetric_subpixel(img, init_corner, config=cfg)
            err = float(np.linalg.norm(refined[0] - true_center))
            self.assertFalse(infos[0].rejected, f"Rejected at sigma={sigma}: {infos[0]}")
            self.assertTrue(infos[0].converged, f"Not converged at sigma={sigma}")
            self.assertLess(err, 0.02, f"Error too large at sigma={sigma}: {err}")
            self.assertLess(infos[0].nfev, 25, f"Slow convergence at sigma={sigma}: nfev={infos[0].nfev}")

    def test_boundary_corner_does_not_crash_on_mask_change(self) -> None:
        # Place corner close to the left/top border where half_window + margin crosses the edge.
        true_center = np.array([7.35, 7.65], dtype=np.float64)
        img = make_synthetic_defocused_corner(
            size=64,
            center=(float(true_center[0]), float(true_center[1])),
            sigma=1.2,
        )
        init_corner = np.array([[7.70, 7.30]], dtype=np.float64)
        cfg = SymmetricRefineConfig(
            half_window=7.0,
            num_samples=256,
            min_radius=0.0,
            rng_seed=0,
            max_nfev=80,
            max_displacement=1.5,
        )
        refined, infos = refine_symmetric_subpixel(img, init_corner, config=cfg)
        self.assertFalse(infos[0].rejected, f"Boundary corner rejected: {infos[0]}")
        self.assertLess(float(np.linalg.norm(refined[0] - true_center)), 0.05)

    def test_ref27_homography_refinement_converges(self) -> None:
        true_center = np.array([40.37, 39.64], dtype=np.float64)
        img = make_synthetic_defocused_corner(
            center=(float(true_center[0]), float(true_center[1])),
            sigma=1.5,
        )
        init_corner = np.array([[40.72, 39.31]], dtype=np.float64)
        cfg = HomographyRefineConfig(
            half_window=6.0,
            num_samples=256,
            min_radius=0.0,
            rng_seed=0,
            max_nfev=120,
            max_displacement=1.5,
        )
        refined, infos = refine_homography_subpixel(img, init_corner, board_size=None, config=cfg)
        self.assertFalse(infos[0].rejected, f"Ref27 rejected: {infos[0]}")
        self.assertLess(float(np.linalg.norm(refined[0] - true_center)), 0.03)


if __name__ == "__main__":
    unittest.main(verbosity=2)
