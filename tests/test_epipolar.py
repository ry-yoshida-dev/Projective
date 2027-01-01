"""Tests for EssentialMatrix and FundamentalMatrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from array_type import FloatArray

from projective import (
    EssentialMatrix,
    EstimationError,
    FundamentalMatrix,
    OpenCVOutlierFilteringFlag,
)

_EPIPOLAR_TOLERANCE: float = 1e-3


@dataclass(frozen=True)
class StereoScene:
    intrinsic_matrix: FloatArray
    points1: FloatArray
    points2: FloatArray


def _project(intrinsic_matrix: FloatArray, points_3d: FloatArray) -> FloatArray:
    projected = points_3d @ intrinsic_matrix.T
    return projected[:, :2] / projected[:, 2:3]


@pytest.fixture
def stereo_scene() -> StereoScene:
    rng = np.random.default_rng(0)
    intrinsic_matrix = np.array(
        [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]
    )
    points_3d = rng.uniform([-2.0, -2.0, 4.0], [2.0, 2.0, 8.0], size=(50, 3))
    angle = 0.1
    rotation = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )
    translation = np.array([0.5, 0.0, 0.1])
    points_3d_second = points_3d @ rotation.T + translation
    return StereoScene(
        intrinsic_matrix=intrinsic_matrix,
        points1=_project(intrinsic_matrix, points_3d),
        points2=_project(intrinsic_matrix, points_3d_second),
    )


def _homogeneous(points: FloatArray) -> FloatArray:
    return np.hstack([points, np.ones((points.shape[0], 1))])


def test_essential_matrix_satisfies_epipolar_constraint(
    stereo_scene: StereoScene,
) -> None:
    essential, mask = EssentialMatrix.from_points(
        stereo_scene.points1, stereo_scene.points2, stereo_scene.intrinsic_matrix
    )
    intrinsic_inverse = np.linalg.inv(stereo_scene.intrinsic_matrix)
    normalized1 = _homogeneous(stereo_scene.points1) @ intrinsic_inverse.T
    normalized2 = _homogeneous(stereo_scene.points2) @ intrinsic_inverse.T
    residuals = np.diagonal(normalized2 @ essential.value @ normalized1.T)
    assert mask.shape == (stereo_scene.points1.shape[0], 1)
    assert np.max(np.abs(residuals)) < _EPIPOLAR_TOLERANCE


def test_essential_matrix_rejects_rho(stereo_scene: StereoScene) -> None:
    with pytest.raises(ValueError, match="RHO"):
        _ = EssentialMatrix.from_points(
            stereo_scene.points1,
            stereo_scene.points2,
            stereo_scene.intrinsic_matrix,
            outlier_filtering_flag=OpenCVOutlierFilteringFlag.RHO,
        )


def test_fundamental_matrix_satisfies_epipolar_constraint(
    stereo_scene: StereoScene,
) -> None:
    fundamental, mask = FundamentalMatrix.from_points(
        stereo_scene.points1, stereo_scene.points2
    )
    homogeneous1 = _homogeneous(stereo_scene.points1)
    homogeneous2 = _homogeneous(stereo_scene.points2)
    residuals = np.diagonal(homogeneous2 @ fundamental.value @ homogeneous1.T)
    assert mask.shape == (stereo_scene.points1.shape[0], 1)
    assert np.max(np.abs(residuals)) < _EPIPOLAR_TOLERANCE


def test_essential_matrix_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="3x3"):
        _ = EssentialMatrix(value=np.eye(2))


def test_fundamental_matrix_rejects_too_few_points(stereo_scene: StereoScene) -> None:
    with pytest.raises(ValueError, match="At least 8"):
        _ = FundamentalMatrix.from_points(
            stereo_scene.points1[:7], stereo_scene.points2[:7]
        )


def test_ambiguous_five_point_solutions_raise_estimation_error(
    stereo_scene: StereoScene,
) -> None:
    with pytest.raises(EstimationError, match="essential matrices fit the 5 points"):
        _ = EssentialMatrix.from_points(
            stereo_scene.points1[:5],
            stereo_scene.points2[:5],
            stereo_scene.intrinsic_matrix,
        )


def test_essential_matrix_accepts_opencv_point_layout(
    stereo_scene: StereoScene,
) -> None:
    expected, _ = EssentialMatrix.from_points(
        stereo_scene.points1, stereo_scene.points2, stereo_scene.intrinsic_matrix
    )
    actual, _ = EssentialMatrix.from_points(
        stereo_scene.points1[:, np.newaxis, :],
        stereo_scene.points2[:, np.newaxis, :],
        stereo_scene.intrinsic_matrix,
    )
    np.testing.assert_allclose(actual.value, expected.value)


def test_essential_matrix_rejects_homogeneous_points(
    stereo_scene: StereoScene,
) -> None:
    with pytest.raises(ValueError, match=r"shape \(N, 2\)"):
        _ = EssentialMatrix.from_points(
            _homogeneous(stereo_scene.points1),
            _homogeneous(stereo_scene.points2),
            stereo_scene.intrinsic_matrix,
        )


def test_outliers_are_masked(stereo_scene: StereoScene) -> None:
    points2 = stereo_scene.points2.copy()
    points2[:5, 1] += 40.0
    expected_mask = [0] * 5 + [1] * 45
    _, essential_mask = EssentialMatrix.from_points(
        stereo_scene.points1, points2, stereo_scene.intrinsic_matrix
    )
    np.testing.assert_array_equal(essential_mask.ravel(), expected_mask)
    _, fundamental_mask = FundamentalMatrix.from_points(stereo_scene.points1, points2)
    np.testing.assert_array_equal(fundamental_mask.ravel(), expected_mask)


def test_essential_matrix_rejects_invalid_inputs(stereo_scene: StereoScene) -> None:
    points1, points2 = stereo_scene.points1, stereo_scene.points2
    intrinsic_matrix = stereo_scene.intrinsic_matrix
    with pytest.raises(ValueError, match="same shape"):
        _ = EssentialMatrix.from_points(points1, points2[:-1], intrinsic_matrix)
    with pytest.raises(ValueError, match="At least 5"):
        _ = EssentialMatrix.from_points(points1[:4], points2[:4], intrinsic_matrix)
    with pytest.raises(ValueError, match="3x3"):
        _ = EssentialMatrix.from_points(points1, points2, intrinsic_matrix[:2])


def test_fundamental_matrix_rejects_invalid_inputs(stereo_scene: StereoScene) -> None:
    points1, points2 = stereo_scene.points1, stereo_scene.points2
    with pytest.raises(ValueError, match="3x3"):
        _ = FundamentalMatrix(value=np.eye(2))
    with pytest.raises(ValueError, match="same shape"):
        _ = FundamentalMatrix.from_points(points1, points2[:-1])
    with pytest.raises(ValueError, match="2D"):
        _ = FundamentalMatrix.from_points(points1[:, None], points2[:, None])
    with pytest.raises(ValueError, match="2 columns"):
        _ = FundamentalMatrix.from_points(_homogeneous(points1), _homogeneous(points2))
    with pytest.raises(ValueError, match="RHO"):
        _ = FundamentalMatrix.from_points(
            points1, points2, OpenCVOutlierFilteringFlag.RHO
        )


def test_fundamental_matrix_accepts_eight_points(stereo_scene: StereoScene) -> None:
    fundamental, _ = FundamentalMatrix.from_points(
        stereo_scene.points1[:8],
        stereo_scene.points2[:8],
        OpenCVOutlierFilteringFlag.EIGHT_POINT,
    )
    residuals = np.diagonal(
        _homogeneous(stereo_scene.points2)
        @ fundamental.value
        @ _homogeneous(stereo_scene.points1).T
    )
    assert np.max(np.abs(residuals)) < _EPIPOLAR_TOLERANCE


def test_identical_points_raise_estimation_error() -> None:
    points = np.ones((20, 2))
    with pytest.raises(EstimationError):
        _ = FundamentalMatrix.from_points(points, points)
