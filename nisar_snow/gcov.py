"""Read NISAR L2 GCOV HDF5 products (subset to an AOI) into numpy arrays with georeferencing.

GCOV diagonal terms (HHHH, HVHV, VVVV, VHVH) are radiometrically terrain-corrected
gamma-nought backscatter in linear power units on a UTM / polar-stereographic grid.

Also reads the product's radar-geometry metadata cube (/science/LSAR/GCOV/metadata/radarGrid):
incidenceAngle and the line-of-sight unit vector (losUnitVectorX = East, losUnitVectorY = North
component of the target-to-sensor vector, ENU), on axes heightAboveEllipsoid x yCoordinates x
xCoordinates in the same projection as the imagery (NISAR L2 GCOV product specification,
JPL D-102274, Section 4.5).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from affine import Affine
from pyproj import CRS, Transformer

GRID = "/science/LSAR/GCOV/grids/frequency{f}"
CUBE = "/science/LSAR/GCOV/metadata/radarGrid"
IDENT = "/science/LSAR/identification"
POL_RE = re.compile(r"^[HVRL][HV][HVRL][HV]$")


@dataclass
class GcovScene:
    name: str
    date: np.datetime64
    crs: CRS
    transform: Affine
    bands: dict = field(default_factory=dict)   # pol -> linear gamma0 (float32, NaN = invalid)
    looks: np.ndarray | None = None              # per-pixel number of looks
    meta: dict = field(default_factory=dict)
    geometry: dict | None = None                 # radarGrid cube subset (see read_geometry_cube)

    @property
    def shape(self):
        return next(iter(self.bands.values())).shape


def _epsg(grp: h5py.Group) -> int:
    proj = grp.get("projection")
    if proj is not None:
        for key in ("epsg_code", "epsg"):
            if key in proj.attrs:
                return int(np.squeeze(proj.attrs[key]))
        try:
            return int(np.squeeze(proj[()]))
        except (TypeError, ValueError):
            pass
        if "spatial_ref" in proj.attrs:
            return CRS.from_wkt(proj.attrs["spatial_ref"].decode()).to_epsg()
    raise KeyError("Could not determine EPSG code of GCOV grid")


def _decode(v):
    v = np.squeeze(v)
    return v.decode() if isinstance(v, bytes) else (v.item().decode() if hasattr(v, "item") and isinstance(v.item(), bytes) else str(v))


def list_polarizations(h5: h5py.File, frequency="A") -> list[str]:
    grp = h5[GRID.format(f=frequency)]
    return [k for k in grp.keys() if POL_RE.match(k) and grp[k].dtype.kind == "f"]


def _aoi_xy(bbox_lonlat, epsg):
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    lo, la = np.meshgrid(np.linspace(bbox_lonlat[0], bbox_lonlat[2], 21),
                         np.linspace(bbox_lonlat[1], bbox_lonlat[3], 21))
    xx, yy = tr.transform(lo.ravel(), la.ravel())
    return xx.min(), xx.max(), yy.min(), yy.max()


def read_geometry_cube(h5: h5py.File, aoi_xy=None, margin=2):
    """Subset of the radarGrid cube covering the AOI (plus `margin` cube cells).
    Returns None if the product has no usable cube."""
    try:
        g = h5[CUBE]
        x, y, h = g["xCoordinates"][()], g["yCoordinates"][()], g["heightAboveEllipsoid"][()]
        if aoi_xy is not None:
            x0, x1, y0, y1 = aoi_xy
            cols = np.where((x >= x0) & (x <= x1))[0]
            rows = np.where((y >= y0) & (y <= y1))[0]
            if cols.size == 0 or rows.size == 0:
                return None
            cs = slice(max(cols.min() - margin, 0), min(cols.max() + margin + 1, x.size))
            rs = slice(max(rows.min() - margin, 0), min(rows.max() + margin + 1, y.size))
        else:
            cs, rs = slice(None), slice(None)
        out = {"x": x[cs].astype("float64"), "y": y[rs].astype("float64"), "h": h.astype("float64")}
        for k in ("incidenceAngle", "losUnitVectorX", "losUnitVectorY"):
            out[k] = g[k][:, rs, cs].astype("float32")
        return out
    except (KeyError, ValueError, TypeError, IndexError):
        return None


def read_gcov(path, bbox_lonlat=None, frequency="A", pols=("HHHH", "HVHV"), name: str | None = None,
              with_geometry=False) -> GcovScene:
    """Read a GCOV granule, optionally subset to a lon/lat bounding box.

    `path` may be a local file or an open file-like object (e.g. from earthaccess.open);
    pass `name` (the granule file name) in the latter case. Only the AOI window is read,
    so this also works on streamed file objects without pulling the full granule.
    """
    name = name or Path(str(path)).name
    with h5py.File(path, "r") as h5:
        grp = h5[GRID.format(f=frequency)]
        x = grp["xCoordinates"][()]
        y = grp["yCoordinates"][()]
        epsg = _epsg(grp)
        crs = CRS.from_epsg(epsg)

        aoi_xy = _aoi_xy(bbox_lonlat, epsg) if bbox_lonlat is not None else None
        if aoi_xy is not None:
            x0, x1, y0, y1 = aoi_xy
            cols = np.where((x >= x0) & (x <= x1))[0]
            rows = np.where((y >= y0) & (y <= y1))[0]
            if cols.size == 0 or rows.size == 0:
                raise ValueError(f"{name}: AOI does not overlap the granule")
            rs, cs = slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1)
        else:
            rs, cs = slice(None), slice(None)

        xs, ys = x[cs], y[rs]
        dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
        # coordinates are pixel centres -> shift to upper-left corner
        transform = Affine(dx, 0, xs[0] - dx / 2, 0, dy, ys[0] - dy / 2)

        available = list_polarizations(h5, frequency)
        wanted = [p for p in pols if p in available]
        if not wanted:  # V-transmit acquisitions
            alt = {"HHHH": "VVVV", "HVHV": "VHVH"}
            wanted = [alt[p] for p in pols if alt.get(p) in available]
        if not wanted:
            raise ValueError(f"None of {pols} in product (has {available})")

        # Mask values (product specification, Section 4.3.3 / Table 5-3):
        #   0 = invalid or partially focused, 1-5 = valid (sub-swath number), 255 = fill (outside image)
        mask = grp["mask"][rs, cs] if "mask" in grp else None
        bands = {}
        for p in wanted:
            a = grp[p][rs, cs].astype("float32")
            bad = ~np.isfinite(a) | (a <= 0)
            if mask is not None:
                bad |= (mask == 0) | (mask == 255)
            a[bad] = np.nan
            bands[p] = a
        looks = grp["numberOfLooks"][rs, cs].astype("float32") if "numberOfLooks" in grp else None

        meta = {"epsg": epsg, "available_pols": available}
        geometry = read_geometry_cube(h5, aoi_xy) if with_geometry else None
        if geometry is not None:
            inc = geometry["incidenceAngle"]
            meta["mean_incidence"] = float(np.nanmean(inc[inc > 0]))
        for k in ("zeroDopplerStartTime", "orbitPassDirection", "trackNumber", "frameNumber",
                  "absoluteOrbitNumber", "productVersion"):
            if f"{IDENT}/{k}" in h5:
                meta[k] = _decode(h5[f"{IDENT}/{k}"][()])
        date = np.datetime64(meta["zeroDopplerStartTime"][:19]) if "zeroDopplerStartTime" in meta else None

    if date is None:
        from .search import parse_name
        info = parse_name(name)
        date = np.datetime64(info["start"]) if info else np.datetime64("NaT")
    return GcovScene(name=name, date=date, crs=crs, transform=transform, bands=bands, looks=looks,
                     meta=meta, geometry=geometry)
