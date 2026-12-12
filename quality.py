"""Imagery-only residual registration and cloud/shadow screening."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, shift, uniform_filter


def registration(pair, available):
    """Return a translation (row, column) to apply to the second image."""
    height, width = available.shape[-2:]
    tile = min(192, height // 2, width // 2)
    estimates = []
    if tile >= 48:
        for row in (0, height - tile):
            for col in (0, width - tile):
                region = np.s_[row:row + tile, col:col + tile]
                if available[:, region[0], region[1]].mean() < .98:
                    continue
                channels = pair[:, :3, region[0], region[1]].mean(axis=1)
                high_pass = channels - gaussian_filter(channels, (0, 2, 2))
                window = cv2.createHanningWindow((tile, tile), cv2.CV_32F)
                (dx, dy), response = cv2.phaseCorrelate(*high_pass, window)
                if response >= .25 and max(abs(dx), abs(dy)) <= 3:
                    estimates.append((-dy, -dx))
    if len(estimates) >= 3:
        center = np.median(estimates, axis=0)
        agreed = (np.max(np.abs(estimates - center), axis=1) <= .5).sum()
        if agreed >= 3 and .25 <= np.linalg.norm(center) <= 2:
            return tuple(map(float, center)), int(agreed)
    return (0., 0.), len(estimates)


def screen(pair, cirrus):
    """Flag suspect clouds and nearby dark pixels using reflectance heuristics."""
    visible = pair[:, :3].mean(axis=1)
    flat = np.ptp(pair[:, :3], axis=1)
    cloud = (visible > .29) & (flat < .09) & (pair[:, 3] > .22)
    if cirrus is not None:
        cloud |= (cirrus > .015) & (visible > .13)
    shadow = np.zeros_like(cloud)
    for frame, cloud_frame in enumerate(cloud):
        if cloud_frame.any():
            nir = pair[frame, 3]
            near = distance_transform_edt(~cloud_frame) <= 15
            shadow[frame] = near & ~cloud_frame & (nir < .12) & (
                nir < .65 * uniform_filter(nir, size=13)
            )
    return cloud, shadow


def align_and_screen(pair, available, cirrus=None, *, register=True):
    offset, support = registration(pair, available) if register else ((0., 0.), 0)
    if any(offset):
        pair = pair.copy()
        available = available.copy()
        pair[1] = shift(pair[1], (0, *offset), order=1, prefilter=False)
        complete = shift(available[1].astype(np.float32), offset, order=1, prefilter=False)
        available[1] = complete >= .999
        if cirrus is not None:
            cirrus = cirrus.copy()
            cirrus[1] = shift(cirrus[1], offset, order=0, prefilter=False)
    overlap = available.all(axis=0)
    cloud, shadow = screen(pair, cirrus)
    cloud = cloud.any(axis=0) & overlap
    shadow = shadow.any(axis=0) & overlap & ~cloud
    return pair, overlap, cloud, shadow, offset, support
