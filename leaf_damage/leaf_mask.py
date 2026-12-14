"""Focus-based foreground masking adapted from mildewVision's leaf_mask.py."""

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes


def focus_leaf_mask(rgb):
    """Estimate a single foreground leaf in a focused Blackbird image."""
    window, step = 50, 6
    height, width = rgb.shape[:2]
    if min(height, width) < window:
        raise ValueError('Image is too small for automatic leaf masking')
    y = np.arange(0, height - window + 1, step)[:, None]
    x = np.arange(0, width - window + 1, step)[None, :]
    focus = np.zeros((y.size, x.size))

    def window_sum(integral):
        return integral[y + window, x + window] - integral[y, x + window] - integral[y + window, x] + integral[y, x]

    for channel in range(3):
        sums, squared = cv2.integral2(rgb[:, :, channel], sdepth=cv2.CV_64F)
        mean = window_sum(sums) / window**2
        variance = window_sum(squared) / window**2 - mean**2
        np.maximum(focus, variance, out=focus)
        del sums, squared
    np.sqrt(focus, out=focus)

    low_focus = focus <= .15 * focus.max()
    if not low_focus.any():
        raise ValueError('Automatic leaf masking found no low-focus background')
    foreground = binary_fill_holes(focus > focus[low_focus].mean()).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    foreground = cv2.erode(foreground, kernel, iterations=10)
    foreground[[0, -1], :] = 0
    foreground[:, [0, -1]] = 0
    foreground = cv2.erode(foreground, kernel, iterations=4)
    foreground = binary_fill_holes(foreground).astype(np.uint8)
    components, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    if components < 2:
        raise ValueError('Automatic leaf masking found no foreground leaf')
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = 1 + areas.argmax()
    if areas.max() < .15 * foreground.size:
        raise ValueError('Automatic leaf masking found a foreground region smaller than 15% of the image')
    foreground = cv2.erode((labels == largest).astype(np.uint8), kernel, iterations=10)
    if not foreground.any():
        raise ValueError('Automatic leaf mask is empty after erosion')
    return cv2.resize(foreground, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
