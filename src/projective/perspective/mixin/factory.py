from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np
from array_type import FloatArray
from opencv_utility import OpenCVOutlierFilteringFlag

from ...estimation_error import EstimationError
from ...types import MaskArray
from ..method import PerspectiveTransformationMethod
from .transform import PerspectiveTransformMixin

if TYPE_CHECKING:
    from ..matrix import PerspectiveMatrix


class PerspectiveFactoryMixin(PerspectiveTransformMixin, ABC):
    """Create matrices as the identity or by estimating them from point pairs."""

    minimum_point_count: ClassVar[int]
    supported_outlier_filtering_flags: ClassVar[tuple[OpenCVOutlierFilteringFlag, ...]]

    @classmethod
    @abstractmethod
    def _from_value(cls, value: FloatArray) -> Self:
        """Create the matrix from its stored value."""

    @classmethod
    @abstractmethod
    def _estimate(
        cls,
        origin_points: FloatArray,
        destination_points: FloatArray,
        outlier_filtering_flag: OpenCVOutlierFilteringFlag,
        ransac_th: float,
    ) -> tuple[FloatArray | None, MaskArray | None]:
        """Run the OpenCV estimator on validated float32 points relative to their middle."""

    @classmethod
    def from_points(
        cls,
        origin_points: FloatArray,
        destination_points: FloatArray,
        transform_type: PerspectiveTransformationMethod = PerspectiveTransformationMethod.HOMOGRAPHY,
        outlier_filtering_flag: OpenCVOutlierFilteringFlag = OpenCVOutlierFilteringFlag.RANSAC,
        ransac_th: float = 3.0,
    ) -> tuple[PerspectiveMatrix, MaskArray]:
        """
        Estimate a perspective matrix of ``transform_type`` from origin and destination point pairs.

        Parameters
        ----------
        origin_points : FloatArray
            Origin points (n, 2).
        destination_points : FloatArray
            Destination points (n, 2).
        transform_type : PerspectiveTransformationMethod
            Affine or homography estimation.
        outlier_filtering_flag : OpenCVOutlierFilteringFlag
            Outlier filtering method passed to OpenCV, one of the matrix class's
            ``supported_outlier_filtering_flags``. ``RHO`` and ``USAC_PROSAC`` sample
            the first pairs first, so they need the pairs sorted from the best match
            to the worst.
        ransac_th : float
            RANSAC reprojection threshold.

        Returns
        -------
        tuple[PerspectiveMatrix, MaskArray]
            The estimated perspective matrix and inlier mask of shape (N, 1).

        Raises
        ------
        ValueError
            If the points are invalid for the requested estimator, or it does not
            support ``outlier_filtering_flag``.
        EstimationError
            If OpenCV cannot estimate a matrix from the points.
        """
        return transform_type.perspective_class.create_from_points(
            origin_points,
            destination_points,
            outlier_filtering_flag,
            ransac_th,
        )

    @classmethod
    def create_identity_matrix(cls) -> Self:
        """
        Create the identity matrix.

        Returns
        -------
        Self
            The identity matrix of this type.
        """
        return cls.from_homogeneous(np.eye(3))

    @classmethod
    def create_from_points(
        cls,
        origin_points: FloatArray,
        destination_points: FloatArray,
        outlier_filtering_flag: OpenCVOutlierFilteringFlag = OpenCVOutlierFilteringFlag.RANSAC,
        ransac_th: float = 3.0,
    ) -> tuple[Self, MaskArray]:
        """
        Estimate the matrix from origin and destination point pairs.

        Parameters
        ----------
        origin_points : FloatArray
            Origin points (n, 2), n >= ``minimum_point_count``.
        destination_points : FloatArray
            Destination points (n, 2).
        outlier_filtering_flag : OpenCVOutlierFilteringFlag
            Outlier filtering method passed to OpenCV, one of the matrix class's
            ``supported_outlier_filtering_flags``. ``RHO`` and ``USAC_PROSAC`` sample
            the first pairs first, so they need the pairs sorted from the best match
            to the worst.
        ransac_th : float
            RANSAC reprojection threshold.

        Returns
        -------
        tuple[Self, MaskArray]
            The estimated matrix and inlier mask of shape (N, 1).

        Raises
        ------
        ValueError
            If the points are not (n, 2), differ in shape, or are too few, or the
            estimator does not support ``outlier_filtering_flag``.
        EstimationError
            If OpenCV cannot estimate a matrix from the points, e.g. collinear points.
        """
        if origin_points.ndim != 2 or origin_points.shape[1] != 2:
            raise ValueError(
                f"Origin points must have shape (N, 2), got {origin_points.shape}"
            )
        if destination_points.shape != origin_points.shape:
            raise ValueError(
                f"Destination points must have the same shape as origin points, got {destination_points.shape} and {origin_points.shape}"
            )
        if origin_points.shape[0] < cls.minimum_point_count:
            raise ValueError(
                f"At least {cls.minimum_point_count} point pairs are required, got {origin_points.shape[0]}"
            )
        if outlier_filtering_flag not in cls.supported_outlier_filtering_flags:
            supported_names = ", ".join(
                flag.name for flag in cls.supported_outlier_filtering_flags
            )
            raise ValueError(
                f"{cls.__name__} estimation supports only {supported_names}, got {outlier_filtering_flag.name}"
            )

        # OpenCV estimates in float32, which cannot resolve pixels or meters at map
        # coordinates, so it gets coordinates relative to the middle of the points.
        origin_center = cls._center(origin_points)
        destination_center = cls._center(destination_points)
        matrix, mask = cls._estimate(
            np.asarray(origin_points - origin_center, dtype=np.float32),
            np.asarray(destination_points - destination_center, dtype=np.float32),
            outlier_filtering_flag,
            ransac_th,
        )
        if matrix is None or mask is None:
            raise EstimationError(
                f"OpenCV could not estimate {cls.__name__} from the points"
            )
        to_centered, from_centered = np.eye(3), np.eye(3)
        to_centered[:2, 2] = -origin_center
        from_centered[:2, 2] = destination_center
        homogeneous = from_centered @ cls._from_value(matrix).homogeneous @ to_centered
        scale = homogeneous.item(2, 2)
        return cls.from_homogeneous(
            homogeneous / scale if scale != 0 else homogeneous
        ), mask

    @staticmethod
    def _center(points: FloatArray) -> FloatArray:
        """Return the median of the finite points rounded to integers, which keeps integer points exact."""
        finite_points = points[np.isfinite(points).all(axis=1)]
        if len(finite_points) == 0:
            return np.zeros(2)
        return np.round(np.median(finite_points, axis=0)).astype(np.float64)
