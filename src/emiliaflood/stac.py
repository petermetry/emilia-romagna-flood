"""Cloud-native Sentinel-2 access: STAC search + windowed COG reads.

Nothing is downloaded whole. For each band, GDAL fetches only the bytes of the
internal tiles that cover the AOI through HTTP range requests, then the result
is resampled onto a common 20 m grid.

Reflectance harmonisation. Since processing baseline 04.00 (25 Jan 2022), L2A
digital numbers carry a +1000 offset: reflectance = (DN - 1000) / 10000. Element 84
removes it in its COG archive and records ``earthsearch:boa_offset_applied``. The
code reads that property instead of assuming either way, because mixing
harmonised and un-harmonised scenes biases every index by up to 0.1.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "AWS_NO_SIGN_REQUEST": "YES",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
}

# Scene Classification Layer classes treated as unusable
SCL_INVALID = {0: "no data", 1: "saturated", 3: "cloud shadow", 8: "cloud medium", 9: "cloud high",
               10: "thin cirrus"}


@dataclass(frozen=True)
class Grid:
    crs: str
    transform: object
    width: int
    height: int

    @property
    def shape(self):
        return (self.height, self.width)

    def xy(self, rows, cols):
        x = self.transform.c + (np.asarray(cols) + 0.5) * self.transform.a
        y = self.transform.f + (np.asarray(rows) + 0.5) * self.transform.e
        return x, y


def make_grid(bbox_lonlat, crs: str, res: float) -> Grid:
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = zip(*[t.transform(bbox_lonlat[i], bbox_lonlat[j]) for i in (0, 2) for j in (1, 3)])
    x0, y1 = np.floor(min(xs) / res) * res, np.ceil(max(ys) / res) * res
    x1, y0 = np.ceil(max(xs) / res) * res, np.floor(min(ys) / res) * res
    return Grid(crs, from_origin(x0, y1, res, res), int((x1 - x0) / res), int((y1 - y0) / res))


def gdal_env(ca_bundle: str | None = None) -> rasterio.Env:
    opts = dict(GDAL_ENV)
    if ca_bundle:
        opts["GDAL_CURL_CA_BUNDLE"] = ca_bundle
    return rasterio.Env(**opts)


def read_to_grid(href: str, grid: Grid, resampling=Resampling.bilinear, dtype="float32") -> np.ndarray:
    """Read any raster (local or remote COG) resampled onto ``grid``."""
    with rasterio.open(href) as src, WarpedVRT(src, crs=grid.crs, transform=grid.transform, width=grid.width,
                                                height=grid.height, resampling=resampling) as vrt:
        return vrt.read(1).astype(dtype)


def reflectance(dn: np.ndarray, item_properties: dict) -> np.ndarray:
    """DN -> surface reflectance, honouring the processing-baseline offset."""
    pb = float(item_properties.get("s2:processing_baseline", "0") or 0)
    applied = bool(item_properties.get("earthsearch:boa_offset_applied", False))
    offset = 1000.0 if (pb >= 4.0 and not applied) else 0.0
    out = (dn.astype("float32") - offset) / 10000.0
    out[dn == 0] = np.nan
    return out


def get_items(url: str, collection: str, ids: list[str]):
    from pystac_client import Client
    items = {i.id: i for i in Client.open(url).search(collections=[collection], ids=ids).items()}
    missing = set(ids) - set(items)
    if missing:
        raise RuntimeError(f"STAC items not found: {sorted(missing)}")
    return [items[i] for i in ids]


def load_scene(item, bands: list[str], grid: Grid) -> tuple[dict, np.ndarray]:
    """Return {band: reflectance array} and a boolean validity mask from SCL."""
    data = {b: reflectance(read_to_grid(item.assets[b].href, grid), item.properties) for b in bands}
    scl = read_to_grid(item.assets["scl"].href, grid, resampling=Resampling.nearest, dtype="uint8")
    valid = ~np.isin(scl, list(SCL_INVALID))
    for a in data.values():
        valid &= np.isfinite(a)
    return data | {"scl": scl}, valid


def save_stack(path: Path, arrays: dict, grid: Grid, dtype="float32"):
    names = list(arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="COG", width=grid.width, height=grid.height, count=len(names),
                       dtype=dtype, crs=grid.crs, transform=grid.transform, compress="DEFLATE",
                       nodata=np.nan if dtype.startswith("float") else None) as dst:
        for i, n in enumerate(names, start=1):
            dst.write(arrays[n].astype(dtype), i)
            dst.set_band_description(i, n)


def load_stack(path: Path) -> tuple[dict, Grid]:
    with rasterio.open(path) as src:
        arrays = {d: src.read(i) for i, d in enumerate(src.descriptions, start=1)}
        grid = Grid(src.crs.to_string(), src.transform, src.width, src.height)
    return arrays, grid
