"""Ancillary snowpack / soil observations: NRCS SNOTEL (AWDB REST API) and SMAP (NSIDC via earthaccess)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

AWDB = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1"


def snotel_stations(bbox, state="MT") -> pd.DataFrame:
    r = requests.get(f"{AWDB}/stations", timeout=60, params={
        "stationTriplets": f"*:{state}:SNTL", "activeOnly": "true",
        "returnForecastPointMetadata": "false", "returnReservoirMetadata": "false",
        "returnStationElements": "false"})
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    m = df.longitude.between(bbox[0], bbox[2]) & df.latitude.between(bbox[1], bbox[3])
    return df.loc[m, ["stationTriplet", "name", "latitude", "longitude", "elevation"]].reset_index(drop=True)


def snotel_daily(triplets, start, end, elements=("WTEQ", "SNWD", "TAVG", "SMS:-2:1", "STO:-2:1")) -> pd.DataFrame:
    """Daily SWE (in), snow depth (in), mean air temp (F), 2-inch soil moisture (%) and soil temp (F)."""
    r = requests.get(f"{AWDB}/data", timeout=120, params={
        "stationTriplets": ",".join(triplets), "elements": ",".join(elements),
        "duration": "DAILY", "beginDate": start, "endDate": end})
    r.raise_for_status()
    rows = []
    for st in r.json():
        for series in st.get("data", []):
            code = series["stationElement"]["elementCode"]
            depth = series["stationElement"].get("heightDepth")
            key = f"{code}{'' if depth in (None, 0) else depth}"
            for v in series.get("values", []):
                rows.append({"station": st["stationTriplet"], "date": pd.Timestamp(v["date"]),
                             "element": key, "value": v.get("value")})
    if not rows:
        return pd.DataFrame()
    return (pd.DataFrame(rows).pivot_table(index=["station", "date"], columns="element", values="value")
            .reset_index())


def soil_moisture_availability(daily: pd.DataFrame, triplets) -> dict:
    """True/False per station: did the 2-inch soil moisture request (SMS at -2 in) return any value?"""
    col = next((c for c in daily.columns if str(c).startswith("SMS")), None) if len(daily) else None
    out = {}
    for t in triplets:
        if col is None:
            out[t] = False
        else:
            v = daily.loc[daily.station == t, col]
            out[t] = bool(v.notna().any())
    return out


def station_context(daily: pd.DataFrame, station: str, local_time: pd.Timestamp) -> dict:
    """SNOTEL values bracketing a NISAR pass. SNOTEL daily SWE and snow depth are
    start-of-day (midnight) readings and TAVG is the mean over that day, so for a pass at
    local time t on day D the snowpack lies between the readings dated D and D+1."""
    d = pd.Timestamp(local_time).normalize()
    g = daily[daily.station == station].set_index("date")
    g.index = pd.to_datetime(g.index).normalize()

    def val(day, col, scale=1.0, offset=0.0):
        if col not in g or day not in g.index or pd.isna(g.at[day, col]):
            return np.nan
        return (float(g.at[day, col]) + offset) * scale

    nxt = d + pd.Timedelta(days=1)
    return {
        "swe_mm_start_of_day": val(d, "WTEQ", 25.4), "swe_mm_start_of_next_day": val(nxt, "WTEQ", 25.4),
        "snow_depth_cm_start_of_day": val(d, "SNWD", 2.54),
        "snow_depth_cm_start_of_next_day": val(nxt, "SNWD", 2.54),
        "tavg_c_pass_day": val(d, "TAVG", 5 / 9, -32.0),
    }


def sample_at_points(arr, grid, lon, lat, window=1):
    """Mean of a (2*window+1)^2 neighbourhood at lon/lat points on the analysis grid.
    A station is a point; the window (e.g. 3 x 3 pixels = 120 m at 40 m) may include
    terrain and canopy the station does not represent."""
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, grid.crs, always_xy=True)
    x, y = tr.transform(np.asarray(lon), np.asarray(lat))
    col, row = ~grid.transform * (x, y)
    out = []
    for r, c in zip(np.floor(row).astype(int), np.floor(col).astype(int)):
        if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
            out.append(np.nanmean(arr[max(r - window, 0):r + window + 1, max(c - window, 0):c + window + 1]))
        else:
            out.append(np.nan)
    return np.array(out)


def search_smap(bbox, start, end, short_name="SPL3SMP_E", out_dir="data/ancillary/smap"):
    """Download SMAP Enhanced L3 9 km soil moisture (or SPL3FTP_E freeze/thaw) granules."""
    import earthaccess
    earthaccess.login()
    res = earthaccess.search_data(short_name=short_name, bounding_box=tuple(bbox), temporal=(start, end))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    return earthaccess.download(res, local_path=out_dir)
