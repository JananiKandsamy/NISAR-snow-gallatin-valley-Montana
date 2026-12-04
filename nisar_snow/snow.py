"""Snow-related change analysis on co-registered GCOV backscatter stacks.

Method: multi-temporal change detection against a snow-free reference acquisition from
the same track (Nagler et al. 2016, developed for Sentinel-1 C-band VV/VH), adapted here to
NISAR L-band HH/HV. The adaptation has not been validated at L-band.

What a backscatter decrease can mean at L-band (~24 cm wavelength): liquid water in snow
raises dielectric loss and lowers backscatter, but dry snow is nearly transparent, so a
decrease can also come from soil freezing under dry snow, changes in soil moisture, or
changes in vegetation and snowpack scattering. The class produced here is therefore called
"backscatter decrease", not "wet snow"; its physical cause has to be judged with ancillary
data (air temperature, SNOTEL snow records).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLASS_NODATA, CLASS_NO_DECREASE, CLASS_DECREASE = 0, 1, 2
CLASS_LABELS = {CLASS_NODATA: "Masked / no data",
                CLASS_NO_DECREASE: "No significant decrease",
                CLASS_DECREASE: "Backscatter decrease"}


# ----------------------------------------------------------------------------- geometry
def local_incidence_from_los(n_e, n_n, n_u, los_e, los_n, los_u):
    """Local incidence angle (deg): angle between the terrain normal and the
    target-to-sensor line of sight (both unit vectors, east-north-up)."""
    cosl = n_e * los_e + n_n * los_n + n_u * los_u
    return np.degrees(np.arccos(np.clip(cosl, -1, 1))).astype("float32")


def layover_shadow_from_los(dem, res, inc_deg, los_e, los_n):
    """Approximate active layover and shadow per pixel.

    Layover: the terrain falls away from the sensor (faces it) more steeply than the
    radar incidence angle. Shadow: the terrain rises toward the sensor more steeply than
    90 deg minus the incidence angle (local incidence >= 90 deg). Passive layover/shadow
    cast by neighbouring terrain is not modelled.
    """
    gy, gx = np.gradient(dem, res)
    dz_de, dz_dn = gx, -gy
    horiz = np.hypot(los_e, los_n)
    with np.errstate(invalid="ignore", divide="ignore"):
        ue, un = los_e / horiz, los_n / horiz                # horizontal direction toward the sensor
    rise_toward_sensor = np.degrees(np.arctan(dz_de * ue + dz_dn * un))
    layover = (-rise_toward_sensor) > inc_deg
    shadow = rise_toward_sensor > (90 - inc_deg)
    return np.nan_to_num(layover | shadow, nan=0).astype(bool)


def look_azimuth(direction: str) -> float:
    """Fallback only (used when a product has no radarGrid cube). NISAR L-SAR is
    left-looking; nominal headings at ~45 N: ascending ~347 deg, descending ~193 deg."""
    heading = 347.0 if direction.upper().startswith("A") else 193.0
    return (heading - 90.0) % 360


def fallback_los(shape, inc_deg, direction):
    """Uniform LOS unit vector from a nominal heading and one incidence angle (fallback)."""
    toward_sensor = np.radians((look_azimuth(direction) + 180) % 360)
    t = np.radians(inc_deg)
    e, n, u = np.sin(t) * np.sin(toward_sensor), np.sin(t) * np.cos(toward_sensor), np.cos(t)
    return (np.full(shape, e, "float32"), np.full(shape, n, "float32"), np.full(shape, u, "float32"),
            np.full(shape, inc_deg, "float32"))


# ----------------------------------------------------------------------------- change detection
def nagler_weight(theta_loc, theta1=20.0, theta2=45.0, k=0.5):
    """Weight W on the cross-pol ratio (Nagler et al. 2016, Section 3.1):
    W = 1 for theta < theta1; k * [1 + (theta2 - theta) / (theta2 - theta1)] between;
    k for theta > theta2; with k = 0.5, theta1 = 20 deg, theta2 = 45 deg."""
    w = np.where(theta_loc < theta1, 1.0,
                 np.where(theta_loc > theta2, k, k * (1 + (theta2 - theta_loc) / (theta2 - theta1))))
    return w.astype("float32")


def combined_ratio(d_co, d_cross, theta_loc):
    """Rc = W * dCross + (1 - W) * dCo (dB). Where only one channel is valid, that
    channel is used on its own."""
    w = nagler_weight(theta_loc)
    both = np.isfinite(d_co) & np.isfinite(d_cross)
    rc = np.where(both, w * d_cross + (1 - w) * d_co,
                  np.where(np.isfinite(d_cross), d_cross, d_co))
    return rc.astype("float32")


def decrease_class_map(rc, valid, threshold_db=-2.0):
    """0 = masked / no data, 1 = no significant decrease, 2 = backscatter decrease (Rc <= threshold)."""
    out = np.full(rc.shape, CLASS_NODATA, dtype="uint8")
    ok = valid & np.isfinite(rc)
    out[ok] = CLASS_NO_DECREASE
    out[ok & (rc <= threshold_db)] = CLASS_DECREASE
    return out


# ----------------------------------------------------------------------------- statistics
def elevation_band_stats(date, dem, layers: dict, cls, band_m=100, min_pixels=25):
    """Per elevation band: pixel count and mean/std of each layer, plus the fraction of
    valid pixels in the 'backscatter decrease' class. Denominator = valid pixels in the band."""
    ok = np.isfinite(dem) & (cls > CLASS_NODATA)
    if not ok.any():
        return pd.DataFrame()
    edges = np.arange(np.floor(np.nanmin(dem[ok]) / band_m) * band_m,
                      np.nanmax(dem[ok]) + band_m, band_m)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ok & (dem >= lo) & (dem < hi)
        n = int(m.sum())
        if n < min_pixels:
            continue
        r = {"date": pd.Timestamp(date), "elev_lo": lo, "elev_mid": lo + band_m / 2, "n": n,
             "decrease_fraction": float((cls[m] == CLASS_DECREASE).mean())}
        for k, a in layers.items():
            r[f"{k}_mean"] = float(np.nanmean(a[m]))
            r[f"{k}_std"] = float(np.nanstd(a[m]))
        rows.append(r)
    return pd.DataFrame(rows)


def threshold_sensitivity(date, rc, valid, thresholds):
    """Fraction of valid pixels with Rc <= threshold, for each threshold."""
    ok = valid & np.isfinite(rc)
    return pd.DataFrame([{"date": pd.Timestamp(date), "threshold_db": t,
                          "decrease_fraction": float((rc[ok] <= t).mean())} for t in thresholds])


def transition_elevation(df, col, min_drop_db=-0.5, min_pixels=200, min_bands=3):
    """Lowest band above which the band-mean change in `col` stays <= min_drop_db in every
    band with at least `min_pixels` pixels, over at least `min_bands` bands. Returns None
    when no sustained decrease exists (avoids reporting a transition from noise)."""
    v = df[df["n"] >= min_pixels].sort_values("elev_mid")
    if v.empty:
        return None
    neg = (v[f"{col}_mean"] <= min_drop_db).values
    for i in range(len(neg)):
        if neg[i:].all() and len(neg) - i >= min_bands:
            return float(v["elev_lo"].iloc[i])
    return None
