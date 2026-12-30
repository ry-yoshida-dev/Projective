"""Tests for estimating perspective matrices from point correspondences."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray

from projective import (
    AffineMatrix,
    EstimationError,
    HomographyMatrix,
    OpenCVOutlierFilteringFlag,
    PerspectiveMatrix,
    PerspectiveTransformationMethod,
)

_MATRIX_TOLERANCE: float = 1e-4
_AFFINE_FLAGS: list[OpenCVOutlierFilteringFlag] = [
    OpenCVOutlierFilteringFlag.RANSAC,
    OpenCVOutlierFilteringFlag.LMEDS,
]
_FUNDAMENTAL_MATRIX_ONLY_FLAGS: list[OpenCVOutlierFilteringFlag] = [
    OpenCVOutlierFilteringFlag.SEVEN_POINT,
    OpenCVOutlierFilteringFlag.EIGHT_POINT,
]


@pytest.fixture
def grid_points() -> FloatArray:
    xs, ys = np.meshgrid(np.linspace(0.0, 100.0, 5), np.linspace(0.0, 80.0, 4))
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)


def test_homography_recovers_known_matrix(grid_points: FloatArray) -> None:
    expected = HomographyMatrix(
        value=np.array(
            [[1.1, 0.05, 5.0], [-0.03, 0.95, -3.0], [1e-4, 2e-4, 1.0]],
            dtype=np.float64,
        )
    )
    destination = expected.projective_transformation(grid_points)
    matrix, mask = HomographyMatrix.create_from_points(grid_points, destination)
    assert isinstance(matrix, HomographyMatrix)
    assert mask.shape == (grid_points.shape[0], 1)
    np.testing.assert_allclose(
        HomographyMatrix.from_unnormalized_value(matrix.value).value,
        expected.value,
        atol=_MATRIX_TOLERANCE,
    )


def test_affine_recovers_similarity(grid_points: FloatArray) -> None:
    angle = 0.2
    scale = 1.5
    expected = np.array(
        [
            [scale * np.cos(angle), -scale * np.sin(angle), 4.0],
            [scale * np.sin(angle), scale * np.cos(angle), -2.0],
        ]
    )
    destination = AffineMatrix(value=expected).projective_transformation(grid_points)
    matrix, mask = (
        PerspectiveTransformationMethod.AFFINE.perspective_class.create_from_points(
            grid_points, destination
        )
    )
    assert isinstance(matrix, AffineMatrix)
    assert mask.shape == (grid_points.shape[0], 1)
    np.testing.assert_allclose(matrix.value, expected, atol=_MATRIX_TOLERANCE)


def test_affine_accepts_two_points() -> None:
    origin = np.array([[0.0, 0.0], [1.0, 0.0]])
    destination = np.array([[1.0, 1.0], [3.0, 1.0]])
    matrix, _ = AffineMatrix.create_from_points(origin, destination)
    np.testing.assert_allclose(
        matrix.value, [[2.0, 0.0, 1.0], [0.0, 2.0, 1.0]], atol=_MATRIX_TOLERANCE
    )


@pytest.mark.parametrize("flag", _AFFINE_FLAGS)
def test_affine_estimates_with_supported_methods(
    grid_points: FloatArray, flag: OpenCVOutlierFilteringFlag
) -> None:
    matrix, _ = AffineMatrix.create_from_points(grid_points, grid_points * 2, flag)
    np.testing.assert_allclose(
        matrix.value, [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], atol=_MATRIX_TOLERANCE
    )


@pytest.mark.parametrize(
    "flag", [flag for flag in OpenCVOutlierFilteringFlag if flag not in _AFFINE_FLAGS]
)
def test_affine_rejects_unsupported_methods(
    grid_points: FloatArray, flag: OpenCVOutlierFilteringFlag
) -> None:
    with pytest.raises(ValueError, match=f"RANSAC, LMEDS, got {flag.name}"):
        _ = PerspectiveMatrix.from_points(
            grid_points,
            grid_points * 2,
            transform_type=PerspectiveTransformationMethod.AFFINE,
            outlier_filtering_flag=flag,
        )


@pytest.mark.parametrize(
    "flag",
    [
        flag
        for flag in OpenCVOutlierFilteringFlag
        if flag not in _FUNDAMENTAL_MATRIX_ONLY_FLAGS
    ],
)
def test_homography_estimates_with_supported_methods(
    grid_points: FloatArray, flag: OpenCVOutlierFilteringFlag
) -> None:
    matrix, _ = HomographyMatrix.create_from_points(grid_points, grid_points * 2, flag)
    np.testing.assert_allclose(
        matrix.value, np.diag([2.0, 2.0, 1.0]), atol=_MATRIX_TOLERANCE
    )


@pytest.mark.parametrize("flag", _FUNDAMENTAL_MATRIX_ONLY_FLAGS)
def test_homography_rejects_fundamental_matrix_methods(
    grid_points: FloatArray, flag: OpenCVOutlierFilteringFlag
) -> None:
    with pytest.raises(ValueError, match=f"supports only RANSAC.*got {flag.name}"):
        _ = HomographyMatrix.create_from_points(grid_points, grid_points * 2, flag)


def test_homography_rejects_three_points() -> None:
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="At least 4"):
        _ = HomographyMatrix.create_from_points(points, points)


def test_collinear_points_raise_estimation_error() -> None:
    points = np.column_stack([np.arange(6.0), np.arange(6.0)])
    with pytest.raises(EstimationError):
        _ = HomographyMatrix.create_from_points(points, points * 2)


def test_one_dimensional_points_raise_value_error() -> None:
    with pytest.raises(ValueError, match=r"shape \(N, 2\)"):
        _ = HomographyMatrix.create_from_points(np.zeros(8), np.zeros(8))


def test_mismatched_shapes_raise_value_error(grid_points: FloatArray) -> None:
    with pytest.raises(ValueError, match="same shape"):
        _ = HomographyMatrix.create_from_points(grid_points, grid_points[:-1])


@pytest.mark.parametrize(
    ("transform_type", "expected_class"),
    [
        (PerspectiveTransformationMethod.AFFINE, AffineMatrix),
        (PerspectiveTransformationMethod.HOMOGRAPHY, HomographyMatrix),
    ],
)
def test_from_points_dispatches_on_transform_type(
    grid_points: FloatArray,
    transform_type: PerspectiveTransformationMethod,
    expected_class: type[PerspectiveMatrix],
) -> None:
    matrix, _ = PerspectiveMatrix.from_points(
        grid_points, grid_points * 2, transform_type=transform_type
    )
    assert type(matrix) is expected_class


@pytest.mark.parametrize("matrix_class", [AffineMatrix, HomographyMatrix])
def test_estimation_keeps_precision_at_map_coordinates(
    grid_points: FloatArray, matrix_class: type[AffineMatrix] | type[HomographyMatrix]
) -> None:
    offset = np.array([500_000.0, 4_000_000.0])
    linear = np.array([[1.2, -0.3], [0.3, 1.2]])
    origin = grid_points + offset
    destination = grid_points @ linear.T + offset
    destination[0] += 30.0
    matrix, mask = matrix_class.create_from_points(origin, destination)
    np.testing.assert_array_equal(mask.ravel(), [0] + [1] * (len(origin) - 1))
    np.testing.assert_allclose(
        matrix.projective_transformation(origin[1:]), destination[1:], atol=1e-4
    )


def test_non_finite_pair_is_an_outlier(grid_points: FloatArray) -> None:
    origin = grid_points.copy()
    origin[3] = np.nan
    matrix, mask = HomographyMatrix.create_from_points(origin, grid_points * 2)
    assert mask.item(3) == 0
    assert np.count_nonzero(mask) == len(origin) - 1
    np.testing.assert_allclose(
        matrix.value, np.diag([2.0, 2.0, 1.0]), atol=_MATRIX_TOLERANCE
    )
