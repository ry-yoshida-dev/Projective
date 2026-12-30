from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import cv2
from array_type import FloatArray
from opencv_utility import OpenCVOutlierFilteringFlag

from .estimation_error import EstimationError
from .read_only import read_only_copy
from .types import MaskArray


@dataclass(frozen=True)
class EssentialMatrix:
    """
    EssentialMatrix is a class that represents an essential matrix.

    Attributes
    ----------
    value: FloatArray
        The essential matrix with shape (3, 3).
    """

    value: FloatArray

    def __post_init__(self) -> None:
        if self.value.shape != (3, 3):
            raise ValueError("Essential matrix must be a 3x3 matrix")
        # Store an independent, read-only copy so that the frozen matrix cannot change.
        object.__setattr__(self, "value", read_only_copy(self.value))

    @classmethod
    def from_points(
        cls,
        points1: FloatArray,
        points2: FloatArray,
        intrinsic_matrix: FloatArray,
        outlier_filtering_flag: OpenCVOutlierFilteringFlag = OpenCVOutlierFilteringFlag.RANSAC,
        prob: float = 0.999,
        threshold: float = 1.0,
    ) -> tuple[EssentialMatrix, MaskArray]:
        """
        Create an essential matrix from a set of points and an intrinsic matrix.

        Parameters
        ----------
        points1: FloatArray
            Points in the first image, with shape (N, 2) or (N, 1, 2), N >= 5.
        points2: FloatArray
            Points in the second image, with the shape of ``points1``.
        intrinsic_matrix: FloatArray
            Intrinsic matrix.
        outlier_filtering_flag: OpenCVOutlierFilteringFlag
            Robust estimation method passed to ``cv2.findEssentialMat``, which has
            no ``RHO``, ``SEVEN_POINT``, or ``EIGHT_POINT``. ``USAC_PROSAC`` needs the
            pairs sorted from the best match to the worst.
        prob: float
            Confidence level for RANSAC / LMedS methods.
        threshold: float
            Maximum distance from a point to an epipolar line (pixels) for RANSAC.

        Returns
        -------
        tuple[EssentialMatrix, MaskArray]:
            - EssentialMatrix: The estimated essential matrix.
            - MaskArray: The mask of the estimated essential matrix.

        Raises
        ------
        ValueError
            If the points or the intrinsic matrix have invalid shapes, or
            ``cv2.findEssentialMat`` does not support ``outlier_filtering_flag``.
        EstimationError
            If OpenCV cannot estimate an essential matrix from the points, or finds
            several that fit equally well, as ``RANSAC`` and ``LMEDS`` usually do for
            exactly 5 points.
        """
        if points1.shape != points2.shape:
            raise ValueError("Points1 and points2 must have the same shape")
        if points1.ndim not in (2, 3) or points1.shape[-1] != 2:
            raise ValueError(
                f"Points must have shape (N, 2) or (N, 1, 2), got {points1.shape}"
            )
        if points1.shape[0] < 5:
            raise ValueError(
                "At least 5 points are required to estimate an essential matrix"
            )
        if intrinsic_matrix.shape != (3, 3):
            raise ValueError("Intrinsic matrix must be a 3x3 matrix")
        if outlier_filtering_flag is OpenCVOutlierFilteringFlag.RHO:
            # cv2.findEssentialMat raises no error for RHO and runs LMEDS instead.
            raise ValueError("RHO is not supported for essential matrix estimation")

        E, e_mask = cast(
            tuple[FloatArray | None, MaskArray | None],
            cv2.findEssentialMat(
                points1=points1,
                points2=points2,
                cameraMatrix=intrinsic_matrix,
                method=outlier_filtering_flag.cv2_flag,
                prob=prob,
                threshold=threshold,
            ),
        )
        if E is None or e_mask is None:
            raise EstimationError("cv2.findEssentialMat could not estimate a matrix")
        if E.shape != (3, 3):
            # The five-point solutions come stacked as one matrix of 3-row blocks.
            raise EstimationError(
                f"{len(E) // 3} essential matrices fit the {len(points1)} points; more points are needed to choose one"
            )
        return cls(value=E), e_mask
