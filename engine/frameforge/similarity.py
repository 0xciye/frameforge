"""Measures shared by extraction and project cleanup: how sharp an image is and how much two images differ."""

from __future__ import annotations

import cv2
import numpy as np

SIGNATURE_SIZE = 32
DEFAULT_SIMILARITY_THRESHOLD = 5.0


def gray_sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian; low values mean few edges, i.e. a blurry image."""
    # A 16-bit Laplacian preserves the edges of an 8-bit image without a float buffer the size of the crop.
    _, deviation = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_16S))
    return float(deviation[0, 0] ** 2)


def gray_signature(gray: np.ndarray) -> np.ndarray:
    """A 32×32 thumbnail with its mean removed, so a global brightness flicker does not count as change."""
    small = cv2.resize(gray, (SIGNATURE_SIZE, SIGNATURE_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    return small - float(small.mean())


def signature(frame: np.ndarray) -> np.ndarray:
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray_signature(gray)


def difference_percent(first: np.ndarray, second: np.ndarray) -> float:
    """Mean absolute pixel change between two signatures, as a percentage of the 0–255 range."""
    return float(np.abs(first - second).mean()) / 255.0 * 100.0


def similarity_threshold(value: object) -> float:
    try:
        threshold = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError("Độ khác biệt tối thiểu phải là số.") from error
    if not 0 <= threshold <= 100:
        raise ValueError("Độ khác biệt tối thiểu phải nằm trong khoảng 0–100%.")
    return threshold
