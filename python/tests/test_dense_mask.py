"""Texture mask of the dense stage: the noise estimate recovers the pixel sigma with texture present, and the
mask keeps textured pixels (plus the grow margin) while dropping flat, noisy ones."""
import numpy as np

from holoscan_core.dense import image_noise, texture_mask


def test_noise_and_texture_mask():
    rng = np.random.default_rng(0)
    h, w, sigma = 240, 320, 1.5
    img = np.full((h, w), 120.0)
    yy, xx = np.mgrid[0:h, 0:w]
    tex = xx < w // 3                                      # left third: 8-px checker, contrast 30 grey levels
    img[tex] += 30.0 * (((yy[tex] // 8) + (xx[tex] // 8)) % 2)
    img = np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
    assert abs(image_noise(img) / sigma - 1) < 0.15, image_noise(img)
    m = texture_mask(img, grow=4)
    assert m[:, : w // 3 - 8].mean() > 0.6                # checker: edges and their grown margin
    assert m[:, w // 3 + 10:].mean() < 0.01                # flat noise beyond the grow margin
    assert texture_mask(np.full((h, w), 90, np.uint8)).sum() == 0    # noise-free flat image: floor on sigma
