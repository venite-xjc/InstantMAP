"""Reference formulation of InstantGS's four-level structure tensor cache."""

import cv2
import numpy as np


def structure_map(frame):
    im = np.ascontiguousarray(frame.transpose(1, 2, 0), "f") * (1.0 / 255)
    h, w = im.shape[:2]

    def smooth(x, sigma):
        r = min(int(4 * sigma), x.shape[0] - 2, x.shape[1] - 2)
        return cv2.GaussianBlur(x, (2 * r + 1, 2 * r + 1), sigma, borderType=cv2.BORDER_REFLECT_101)

    def low(x, sigma):
        scale = min(int(sigma), h // 4, w // 4)
        size = (w // scale, h // scale)
        return smooth(cv2.resize(x, size, interpolation=cv2.INTER_LINEAR), sigma * size[1] / h)

    def original(x):
        return cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)

    def response(x, y):
        d = x - y
        return np.sqrt(np.einsum("ijk,ijk->ij", d, d))

    current = smooth(im, 1.0)
    gx = cv2.Sobel(current, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_CONSTANT)
    gy = cv2.Sobel(current, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_CONSTANT)
    dot = lambda a, b: np.einsum("ijk,ijk->ij", a, b)
    product = smooth(np.stack((dot(gx, gx), dot(gx, gy), dot(gy, gy)), axis=-1), 1.0)
    product /= (product[:, :, 0] + product[:, :, 2]).max() + 1.0e-6
    total = np.zeros_like(product)
    denom = np.full((h, w), 1.0e-6, "f")
    previous = 0.0
    for scale in (1.0, 1.5, 2.25, 3.375):
        tensor = original(low(product, 3 * scale))
        if scale == 1:
            band = response(im, current)
        else:
            sigma = (scale**2 - previous**2) ** 0.5
            nxt = original(low(current, sigma)) if scale == 3.375 else smooth(current, sigma)
            band = original(low(response(current, nxt), 2 * scale))
            current = nxt
        previous = scale
        weight = band * band * band
        total += (
            tensor * (weight / (scale * scale * (tensor[:, :, 0] + tensor[:, :, 2] + 1.0e-6)))[:, :, None]
        )
        denom += weight
    xx, xy, yy = (total / denom[:, :, None]).transpose(2, 0, 1)
    half = (xx + yy) * 0.5
    return np.sqrt(half + np.sqrt(np.maximum(half * half - xx * yy + xy * xy, 0))).astype("f2")
