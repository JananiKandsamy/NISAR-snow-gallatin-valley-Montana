"""Write small synthetic files that mimic the NISAR GCOV HDF5 layout, plus a synthetic DEM.

Used only to test that the pipeline runs end to end. Synthetic outputs are NOT results.
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import rasterio
from affine import Affine

EPSG, RES = 32612, 40.0
X0, Y0, NX, NY = 460000.0, 5090000.0, 1400, 1800    # UTM 12N block over Gallatin Valley
rng = np.random.default_rng(42)


def synthetic_dem():
    y, x = np.mgrid[0:NY, 0:NX] / 100.0
    valley = 1400 + 30 * x
    ridges = 900 * np.exp(-((x - 2) ** 2) / 4) + 1200 * np.exp(-((x - 12) ** 2) / 6) + 800 * np.exp(-((y - 2) ** 2) / 5)
    rough = 60 * np.sin(x * 3.1) * np.cos(y * 2.3)
    return (valley + ridges + rough).astype("float32")


def gamma0(base_db, looks=8):
    lin = 10 ** (base_db / 10)
    return (lin * rng.gamma(looks, 1 / looks, lin.shape)).astype("float32")


def write_gcov(path, date, hh_db, hv_db, direction="Ascending", rows=None, cols=None):
    hh, hv = gamma0(hh_db), gamma0(hv_db)
    keep = np.zeros(hh.shape, bool)
    keep[rows if rows is not None else slice(None), cols if cols is not None else slice(None)] = True
    with h5py.File(path, "w") as h5:
        g = h5.create_group("/science/LSAR/GCOV/grids/frequencyA")
        g["xCoordinates"] = X0 + RES / 2 + RES * np.arange(NX)
        g["yCoordinates"] = Y0 - RES / 2 - RES * np.arange(NY)
        proj = g.create_dataset("projection", data=np.uint32(EPSG))
        proj.attrs["epsg_code"] = EPSG
        g.create_dataset("HHHH", data=np.where(keep, hh, np.nan).astype("float32"), compression="gzip")
        g.create_dataset("HVHV", data=np.where(keep, hv, np.nan).astype("float32"), compression="gzip")
        mask = np.where(keep, 1, 255).astype("uint8")
        g["mask"] = mask
        g["numberOfLooks"] = np.full((NY, NX), 8, "float32")
        i = h5.create_group("/science/LSAR/identification")
        i["zeroDopplerStartTime"] = np.bytes_(f"{date}T{path.name.split('_A_')[-1][9:11]}:"
                                              f"{path.name.split('_A_')[-1][11:13]}:00.000000")
        i["orbitPassDirection"] = np.bytes_(direction)
        write_radar_cube(h5, direction)


def write_radar_cube(h5, direction):
    """radarGrid cube like the product's: 500 m spacing, heights x y x x. Incidence grows
    across the swath (33 to 47 deg); LOS (target to sensor, ENU) from a left-looking geometry."""
    cx = X0 + np.arange(0, NX * RES + 500, 500.0)
    cy = Y0 - np.arange(0, NY * RES + 500, 500.0)
    hz = np.arange(-500.0, 5000.0, 500.0)
    heading = 347.0 if direction.startswith("A") else 193.0
    toward_sensor = np.radians((heading - 90 + 180) % 360)
    frac = (cx - cx.min()) / (cx.max() - cx.min())
    # left-looking: for descending the sensor is to the west, so incidence grows eastward
    inc_x = 33 + 14 * (frac if direction.startswith("D") else 1 - frac)
    inc = np.broadcast_to(inc_x, (hz.size, cy.size, cx.size)).astype("float32")
    t = np.radians(inc)
    g = h5.create_group("/science/LSAR/GCOV/metadata/radarGrid")
    g["xCoordinates"], g["yCoordinates"], g["heightAboveEllipsoid"] = cx, cy, hz
    g["incidenceAngle"] = inc
    g["losUnitVectorX"] = (np.sin(t) * np.sin(toward_sensor)).astype("float32")
    g["losUnitVectorY"] = (np.sin(t) * np.cos(toward_sensor)).astype("float32")


def main(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    dem = synthetic_dem()
    with rasterio.open(out / "synthetic_dem.tif", "w", driver="GTiff", height=NY, width=NX, count=1,
                       dtype="float32", crs=f"EPSG:{EPSG}", transform=Affine(RES, 0, X0, 0, -RES, Y0)) as d:
        d.write(dem, 1)
    texture = rng.normal(0, 1.0, dem.shape)
    hh_ref, hv_ref = -11 + texture, -18 + 0.8 * texture
    # date 1: snow line ~2100 m, wet snow 2100-2500 m (-3 dB), dry snow above (~ -0.5 dB)
    wet1 = (dem > 2100) & (dem < 2500)
    dry1 = dem >= 2500
    # date 2: melt moves up: wet 2400-3000 m, snow-free below 2400 m
    wet2 = (dem > 2400)
    snow1 = (hh_ref - 3.0 * wet1 - 0.5 * dry1, hv_ref - 3.5 * wet1 - 0.3 * dry1)
    snow2 = (hh_ref - 2.5 * wet2, hv_ref - 3.0 * wet2)
    snow3 = (hh_ref - 2.5 * (dem > 2700), hv_ref - 3.0 * (dem > 2700))   # later date: melt higher up
    # (track, dir, frame, UTC time, data, rows, cols): track 13 D sees the west half only;
    # track 120 A is split into two frames (north/south) that must be mosaicked.
    half = slice(0, NX // 2)
    jobs = [
        (13, "D", 65, "20261001T023710", (hh_ref, hv_ref), None, half),
        (13, "D", 65, "20261013T023710", snow1, None, half),
        (13, "D", 65, "20261025T023710", snow3, None, half),
        (120, "A", 24, "20261008T122115", (hh_ref, hv_ref), slice(0, NY // 2 + 20), None),
        (120, "A", 25, "20261008T122149", (hh_ref, hv_ref), slice(NY // 2 - 20, NY), None),
        (120, "A", 24, "20261020T122115", snow2, slice(0, NY // 2 + 20), None),
        (120, "A", 25, "20261020T122149", snow2, slice(NY // 2 - 20, NY), None),
    ]
    for c, (trk, d, frm, t, (hh, hv), rows, cols) in enumerate(jobs):
        name = (f"NISAR_L2_PR_GCOV_{30 + c:03d}_{trk:03d}_{d}_{frm:03d}_4005_DHDH_A_{t}_{t[:9]}235959_"
                f"P05023_N_F_J_001.h5")
        write_gcov(out / name, f"{t[:4]}-{t[4:6]}-{t[6:8]}", hh, hv,
                   "Descending" if d == "D" else "Ascending", rows, cols)
        print("wrote", name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/synthetic")
