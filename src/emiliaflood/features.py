"""Spectral indices and terrain features."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def nd(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a - b) / (a + b)


def indices(s: dict) -> dict:
    """Water / vegetation indices.

    NDWI  (McFeeters 1996)  = (green - nir) / (green + nir)
    MNDWI (Xu 2006)         = (green - swir1) / (green + swir1): less confused by built-up land
    AWEIsh (Feyisa 2014)    = blue + 2.5 green - 1.5 (nir + swir1) - 0.25 swir2: built for shadows
    NDVI                    = (nir - red) / (nir + red)
    """
    return {
        "ndwi": nd(s["green"], s["nir"]),
        "mndwi": nd(s["green"], s["swir16"]),
        "aweish": s["blue"] + 2.5 * s["green"] - 1.5 * (s["nir"] + s["swir16"]) - 0.25 * s["swir22"],
        "ndvi": nd(s["nir"], s["red"]),
    }


def terrain(dem: np.ndarray, res_m: float, window_m: float) -> dict:
    """Slope (degrees) and height above the local minimum (a cheap HAND proxy)."""
    gy, gx = np.gradient(dem, res_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    k = max(int(window_m / res_m) | 1, 3)
    local_min = ndimage.minimum_filter(dem, size=k, mode="nearest")
    return {"elevation": dem, "slope": slope, "rel_elevation": dem - local_min}


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """Otsu threshold maximising between-class variance."""
    v = values[np.isfinite(values)]
    hist, edges = np.histogram(v, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])
