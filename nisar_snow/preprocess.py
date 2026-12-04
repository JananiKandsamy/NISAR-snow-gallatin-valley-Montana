"""Preprocessing: speckle filtering, resampling to a common analysis grid, dB conversion,
terrain layers from the Copernicus GLO-30 DEM, and GeoTIFF export."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.warp import Resampling, reproject
from scipy.ndimage import uniform_filter

from .gcov import GcovScene


# ----------------------------------------------------------------------------- speckle
def _nan_uniform(a, size):
    valid = np.isfinite(a)
    num = uniform_filter(np.where(valid, a, 0.0), size)
    den = uniform_filter(valid.astype("float32"), size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den, den


def lee_filter(a: np.ndarray, size=5, looks: np.ndarray | float | None = None) -> np.ndarray:
    """Approximate Lee (1980) adaptive filter on linear power. The speckle variance
    Cu^2 = 1/L uses the product's per-pixel number of looks (numberOfLooks layer);
    pixels without a valid look count use the scene median. Local statistics are
    computed over a size x size moving window, ignoring invalid pixels."""
    mean, frac = _nan_uniform(a, size)
    sq, _ = _nan_uniform(a * a, size)
    var = np.maximum(sq - mean ** 2, 0)
    if isinstance(looks, np.ndarray) and looks.shape == a.shape:
        ok = np.isfinite(looks) & (looks > 0)
        L = np.where(ok, looks, np.nanmedian(looks[ok]) if ok.any() else 4.0)
    else:
        L = np.full(a.shape, float(looks or 4.0))
    cu2 = 1.0 / np.maximum(L, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ci2 = var / mean ** 2
        w = np.clip(1 - cu2 / ci2, 0, 1)
    out = mean + w * (a - mean)
    out[~np.isfinite(a) | (frac < 0.5)] = np.nan
    return out.astype("float32")


def boxcar(a, size=5):
    m, frac = _nan_uniform(a, size)
    m[~np.isfinite(a) | (frac < 0.5)] = np.nan
    return m.astype("float32")


def despeckle(scene: GcovScene, method="lee", size=5) -> GcovScene:
    if method == "none":
        return scene
    for p, a in scene.bands.items():
        scene.bands[p] = lee_filter(a, size, scene.looks) if method == "lee" else boxcar(a, size)
    return scene


# ----------------------------------------------------------------------------- grid
class Grid:
    def __init__(self, crs: CRS, transform: Affine, shape):
        self.crs, self.transform, self.shape = crs, transform, shape

    @classmethod
    def from_bbox(cls, bbox_lonlat, crs: CRS, res: float):
        tr = Transformer.from_crs(4326, crs, always_xy=True)
        x0, y0, x1, y1 = tr.transform_bounds(*bbox_lonlat)
        x0, y1 = np.floor(x0 / res) * res, np.ceil(y1 / res) * res
        w, h = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
        return cls(crs, Affine(res, 0, x0, 0, -res, y1), (h, w))

    def xy(self):
        h, w = self.shape
        cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        return self.transform * (cols, rows)


def to_grid(arr, src_transform, src_crs, grid: Grid, resampling=Resampling.average):
    out = np.full(grid.shape, np.nan, dtype="float32")
    reproject(arr.astype("float32"), out, src_transform=src_transform, src_crs=src_crs,
              src_nodata=np.nan, dst_transform=grid.transform, dst_crs=grid.crs,
              dst_nodata=np.nan, resampling=resampling)
    return out


def resample_scene(scene: GcovScene, grid: Grid) -> dict:
    """Average linear power onto the analysis grid (averaging in linear units, not dB)."""
    return {p: to_grid(a, scene.transform, scene.crs, grid) for p, a in scene.bands.items()}


def db(a):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (10 * np.log10(a)).astype("float32")


# ----------------------------------------------------------------------------- DEM
COP_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{ns}{lat:02d}_00_"
           "{ew}{lon:03d}_00_DEM/Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")


def copernicus_tiles(bbox):
    for lat in range(int(np.floor(bbox[1])), int(np.floor(bbox[3])) + 1):
        for lon in range(int(np.floor(bbox[0])), int(np.floor(bbox[2])) + 1):
            yield COP_URL.format(ns="N" if lat >= 0 else "S", lat=abs(lat),
                                 ew="E" if lon >= 0 else "W", lon=abs(lon))


def load_dem(bbox, grid: Grid, cache: Path) -> np.ndarray:
    """Copernicus GLO-30 DEM (public AWS bucket, no login) resampled to the analysis grid."""
    cache = Path(cache)
    f = cache / "dem_grid.tif"
    if f.exists():
        with rasterio.open(f) as src:
            return src.read(1)
    out = np.full(grid.shape, np.nan, dtype="float32")
    for url in copernicus_tiles(bbox):
        try:
            with rasterio.open("/vsicurl/" + url) as src:
                tmp = np.full(grid.shape, np.nan, dtype="float32")
                reproject(rasterio.band(src, 1), tmp, dst_transform=grid.transform,
                          dst_crs=grid.crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
                out = np.where(np.isfinite(tmp), tmp, out)
        except rasterio.errors.RasterioIOError:
            print(f"  DEM tile not available: {url.split('/')[-1]}")
    write_tif(f, out, grid)
    return out


def geometry_to_grid(geom: dict, grid: Grid, dem: np.ndarray, src_crs: CRS):
    """Interpolate the product's radarGrid cube (incidence angle, LOS unit vector) to every
    analysis-grid pixel at its DEM height (3-D linear interpolation, as recommended in the
    NISAR data user guide). Returns incidence (deg) and LOS east/north/up components;
    NaN where the cube does not cover the pixel."""
    from scipy.interpolate import RegularGridInterpolator

    gx, gy = grid.xy()
    if CRS(src_crs) != CRS(grid.crs):
        gx, gy = Transformer.from_crs(grid.crs, src_crs, always_xy=True).transform(gx, gy)
    h = np.nan_to_num(dem, nan=float(np.nanmedian(dem)))
    out = {}
    for key, name in (("incidenceAngle", "inc"), ("losUnitVectorX", "los_e"), ("losUnitVectorY", "los_n")):
        cube = geom[key].astype("float64")
        if key == "incidenceAngle":
            cube[cube <= 0] = np.nan  # no geometry outside the radar swath
        hx, yx, xx = geom["h"], geom["y"], geom["x"]
        # interpolator needs ascending axes
        if yx[0] > yx[-1]:
            yx, cube = yx[::-1], cube[:, ::-1, :]
        if xx[0] > xx[-1]:
            xx, cube = xx[::-1], cube[:, :, ::-1]
        if hx[0] > hx[-1]:
            hx, cube = hx[::-1], cube[::-1]
        f = RegularGridInterpolator((hx, yx, xx), cube, bounds_error=False, fill_value=np.nan)
        out[name] = f(np.stack([h.ravel(), gy.ravel(), gx.ravel()], axis=-1)).reshape(grid.shape).astype("float32")
    out["los_u"] = np.sqrt(np.clip(1 - out["los_e"] ** 2 - out["los_n"] ** 2, 0, 1)).astype("float32")
    return out


def terrain(dem: np.ndarray, res: float):
    gy, gx = np.gradient(dem, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360  # 0 = north, clockwise (downslope direction)
    return slope.astype("float32"), aspect.astype("float32")


def surface_normal(dem: np.ndarray, res: float):
    """Unit surface normal (east, north, up) from the DEM. Rows run southward, so
    dz/dnorth = -d/drow."""
    gy, gx = np.gradient(dem, res)
    dz_de, dz_dn = gx, -gy
    norm = np.sqrt(dz_de ** 2 + dz_dn ** 2 + 1)
    return (-dz_de / norm).astype("float32"), (-dz_dn / norm).astype("float32"), (1 / norm).astype("float32")


# ----------------------------------------------------------------------------- IO
def write_tif(path, arr, grid: Grid, nodata=np.nan):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(arr)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype=arr.dtype, crs=grid.crs.to_wkt(), transform=grid.transform,
                       nodata=nodata, compress="deflate") as dst:
        dst.write(arr, 1)
