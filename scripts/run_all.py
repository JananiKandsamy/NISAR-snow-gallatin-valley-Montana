#!/usr/bin/env python
"""End-to-end NISAR GCOV snow analysis, all tracks over the AOI.

Each track (relative orbit + direction) is processed against its own snow-free
reference, so viewing geometry never differs within a difference image. Adjacent
frames on the same date are combined with a first-valid-pixel mosaic (frames in
frame-number order, identical for every date). All tracks share one analysis grid
and DEM, and a combined timeline compares the area with backscatter decrease across
all acquisitions.

Examples
--------
python scripts/run_all.py --search-only           # list acquisitions, no data transfer
python scripts/run_all.py --stream                # all tracks, stream AOI windows only
python scripts/run_all.py --stream --track 13 85  # selected tracks only
python scripts/run_all.py                         # all tracks, full-granule downloads
python scripts/run_all.py --local data/raw        # files you already have (grouped by track)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nisar_snow import plots, snow  # noqa: E402
from nisar_snow.gcov import read_gcov  # noqa: E402
from nisar_snow.preprocess import (Grid, db, despeckle, geometry_to_grid, load_dem,  # noqa: E402
                                   resample_scene, surface_normal, terrain, to_grid, write_tif)
from nisar_snow.search import parse_name  # noqa: E402

RESULT_VERSION = 3   # saved outputs from older versions are reprocessed automatically
MIN_ELEV_SUMMARY = 2000

DEFINITIONS = {
    "valid_fraction": "valid pixels / all pixels of the study-area grid. Valid = imaged by the track's "
                      "reference (product mask 1-5, gamma0 > 0), DEM available, slope <= max_local_slope_deg, "
                      "and not in approximate active layover/shadow.",
    "decrease_fraction_valid_area": "pixels with Rc <= threshold / valid pixels with a finite Rc on that date.",
    "decrease_fraction_above_2000m": "same as above, restricted to valid pixels at or above 2,000 m.",
    "transition_elev_m": "lowest 100 m band above which the band-mean HH change stays <= -0.5 dB in every band "
                         "with >= 200 pixels (>= 3 bands); null when no sustained decrease exists.",
    "Rc": "combined change ratio W*dHV + (1-W)*dHH in dB (Nagler et al. 2016 weighting, adapted from "
          "Sentinel-1 VV/VH to NISAR HH/HV; not validated at L-band).",
    "backscatter_decrease_class": "Rc <= threshold. Describes a radar change only; causes include wet snow, "
                                  "soil freezing under dry snow, and soil moisture or vegetation change.",
    "snotel_swe": "SNOTEL daily SWE and snow depth are start-of-day (midnight) readings; a pass on day D "
                  "lies between the readings dated D and D+1.",
}


# ============================================================================ helpers
def local_label(ts, tz):
    t = pd.Timestamp(ts).tz_localize("UTC").tz_convert(tz)
    return t.strftime("%Y-%m-%d %H:%M ") + t.tzname()


def resolve_today(v):
    return str(_date.today()) if str(v).lower() == "today" else v


def frame_key(item):
    info = parse_name(item[0])
    return (int(info["frame"]) if info else 0, item[0])


def read_mosaic(items, bbox, cfg, grid=None, pols=None, dem=None, with_geometry=False):
    """items: [(name, src), ...] for one date (one or more frames).

    First-valid-pixel mosaic: frames are processed in frame-number order and a later frame
    only fills pixels the earlier frames left empty (no averaging). Because the order is the
    same for every date, overlap pixels always come from the same frame in the reference
    and in the analysis image. Where frames overlap, the median HH difference between them
    is recorded as a radiometric consistency check.

    Returns (first scene, {pol: linear array on grid}, grid, extras) with
    extras = {"overlap": [...], "geometry": {...} or None}.
    """
    pc = cfg["processing"]
    first, acc, overlap, geom = None, {}, [], None
    for name, src in sorted(items, key=frame_key):
        try:
            s = read_gcov(src, bbox, pc["frequency"], pols or pc["polarizations"], name=name,
                          with_geometry=with_geometry)
        except ValueError as e:
            print(f"    skip {name[:60]}...: {e}")
            continue
        s = despeckle(s, pc["speckle_filter"], pc["filter_size"])
        if grid is None:
            grid = Grid.from_bbox(bbox, s.crs, pc["target_resolution_m"])
        for p, a in resample_scene(s, grid).items():
            if p in acc:
                both = np.isfinite(acc[p]) & np.isfinite(a)
                if both.sum() >= 50:
                    diff = db(a[both]) - db(acc[p][both])
                    overlap.append({"pol": p, "frame_added": name, "overlap_pixels": int(both.sum()),
                                    "median_diff_db": round(float(np.nanmedian(diff)), 3)})
                acc[p] = np.where(np.isfinite(acc[p]), acc[p], a)
            else:
                acc[p] = a
        if with_geometry and dem is not None and s.geometry is not None:
            g = geometry_to_grid(s.geometry, grid, dem, s.crs)
            geom = g if geom is None else {k: np.where(np.isfinite(geom[k]), geom[k], g[k]) for k in g}
        first = first or s
    return first, acc, grid, {"overlap": overlap, "geometry": geom}


# ============================================================================ data discovery
def find_stacks(cfg, args):
    """Return (aoi_name, bbox, stacks). Each stack:
    {"key": "T013D", "direction": "D", "ref": [(name, src)], "snow": {day: [(name, src)]}}"""
    s = cfg["search"]
    if args.local:
        files = sorted(Path(args.local).glob("*.h5"))
        groups: dict[tuple, dict] = {}
        for f in files:
            info = parse_name(f.name)
            if info is None:
                continue
            day = pd.Timestamp(info["start"]).normalize()
            groups.setdefault((int(info["track"]), info["direction"]), {}).setdefault(day, []).append((f.name, f))
        stacks = []
        for (track, d), days in sorted(groups.items()):
            if args.track and track not in args.track:
                continue
            ds = sorted(days)
            if len(ds) < 2:
                continue
            ref_day = next((x for x in ds if any(n == args.ref for n, _ in days[x])), ds[0]) if args.ref else ds[0]
            stacks.append({"key": f"T{track:03d}{d}", "direction": d, "ref": days[ref_day],
                           "snow": {x: days[x] for x in ds if x != ref_day}})
        return cfg["study_area"]["name"], cfg["study_area"]["bbox"], stacks

    from nisar_snow.search import search_gcov, select_all_stacks, to_table
    start, end = resolve_today(s["start"]), resolve_today(s["end"])
    snow_window = [resolve_today(x) for x in s["snow_window"]]
    for area in [cfg["study_area"]] + cfg["alternative_areas"]:
        print(f"Searching {area['name']} ({start} to {end}) ...")
        gr = search_gcov(area["bbox"], start, end, s["collections"], s["max_results"])
        tab = to_table(gr)
        out = ROOT / cfg["paths"]["tables"] / f"search_{area['name'].split(',')[0].replace(' ', '_')}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(out, index=False)
        counts = tab["maturity"].value_counts().to_dict() if len(tab) else {}
        print(f"  {len(gr)} unique GCOV acquisitions {counts} -> {out.name}")
        if args.search_only:
            continue
        found = select_all_stacks(gr, s["reference_window"], snow_window)
        if args.track:
            found = [st for st in found if st["track"] in args.track]
        if not found:
            print("  No track with a snow-free reference and a snow-season date; trying next area.")
            continue
        stacks = []
        for st in found:
            print(f"  Track {st['track']}{st['direction']}: reference {st['ref'][0].start:%Y-%m-%d}, "
                  f"snow dates {', '.join(f'{d:%m-%d}' for d in st['snow'])}")
            # granules are opened/downloaded only when their track is processed (see materialize)
            stacks.append({
                "key": f"T{st['track']:03d}{st['direction']}", "direction": st["direction"],
                "ref": [(g.name, g) for g in st["ref"]],
                "snow": {d: [(g.name, g) for g in day] for d, day in st["snow"].items()},
            })
        return area["name"], area["bbox"], stacks
    sys.exit(0 if args.search_only else "No usable GCOV stack found in any configured area.")


# ============================================================================ per-track processing
_MODE = {"stream": False, "raw": None}


def materialize(items):
    """Turn [(name, Granule)] into [(name, source)]: open over HTTPS (--stream) or download.
    Local paths pass through unchanged."""
    from nisar_snow.search import Granule
    gs = [g for _, g in items if isinstance(g, Granule)]
    if not gs:
        return items
    from nisar_snow.search import download, open_remote
    for attempt in range(3):
        try:
            srcs = open_remote(gs) if _MODE["stream"] else download(gs, _MODE["raw"])
            return [(g.name, s) for g, s in zip(gs, srcs)]
        except Exception as e:  # transient network errors
            print(f"    open/download failed (attempt {attempt + 1}/3): {e}")
    raise RuntimeError("could not open granules: " + ", ".join(g.name for g in gs))


def threshold_of(cfg):
    sc = cfg["snow"]
    return float(sc.get("decrease_threshold_db", sc.get("wet_snow_threshold_db", -2.0)))


def load_done(key, P):
    """Reload a finished track from its saved outputs (for resuming). Outputs written by an
    older version of this script are ignored so the track is reprocessed."""
    import rasterio
    f = P["tables"] / key / "track_result.json"
    if not f.exists():
        return None
    info = json.loads(f.read_text())
    if info.get("version") != RESULT_VERSION:
        print(f"\n=== {key} === saved outputs are from an older version of the code; reprocessing")
        return None
    with rasterio.open(P["processed"] / key / "valid_mask.tif") as src:
        valid = src.read(1).astype(bool)
    rc = []
    for d in info["rc"]:
        path = P["processed"] / key / Path(d["path"]).name  # works even if the project folder moved
        with rasterio.open(path) as src:
            rc.append((pd.Timestamp(d["date"]), d["label"], src.read(1)))
    bands = pd.read_csv(P["tables"] / key / "elevation_band_stats.csv", parse_dates=["date"])
    sens = pd.read_csv(P["tables"] / key / "threshold_sensitivity.csv", parse_dates=["date"])
    return {"summary": info["summary"], "bands": bands, "sens": sens, "rc": rc, "valid": valid}


def replot_track(key, done, grid, dem, cfg, P):
    """Redraw a finished track's figures from its saved GeoTIFFs and tables (no data download)."""
    import rasterio
    proc, figs = P["processed"] / key, P["figures"] / key
    read = lambda f: rasterio.open(f).read(1)
    refs = sorted(proc.glob("ref_*_dB.tif"))
    if not refs:
        return
    ref_db = {f.stem.split("_")[2]: read(f) for f in refs}  # ref_YYYYMMDD_<pol>_dB
    pols = list(ref_db)
    co, cross = pols[0], pols[1] if len(pols) > 1 else pols[0]
    dates, labels, D_co, D_cross, RC, CLS = [], [], [], [], [], []
    for date, lab, rc in done["rc"]:
        tag = pd.Timestamp(date).strftime("%Y%m%dT%H%M")
        if not (proc / f"{tag}_Rc_dB.tif").exists():
            continue
        dates.append(date); labels.append(lab); RC.append(rc)
        D_co.append(read(proc / f"{tag}_d{co}_dB.tif"))
        D_cross.append(read(proc / f"{tag}_d{cross}_dB.tif"))
        CLS.append(read(proc / f"{tag}_decrease_class.tif"))
    ref_label = done["summary"]["reference_local_time"]
    plots.fig_reference(grid, ref_db, dem, f"{ref_label} ({key})", None, figs / "fig1_reference.png")
    if dates:
        plots.fig_change(grid, dates, D_co, D_cross, RC, CLS, threshold_of(cfg), [co, cross],
                         figs / "fig2_change_decrease.png", labels=labels)
        plots.fig_hist_sensitivity(D_co, D_cross, done["sens"], [co, cross], figs / "fig4_hist_sensitivity.png")
    plots.fig_elevation(done["bands"], [f"d{co}", f"d{cross}"], figs / "fig3_elevation_profiles.png")


def track_geometry(ref, extras, dem, slope, grid, direction):
    """Per-pixel incidence and line of sight from the product's radarGrid cube; nominal
    heading + scene-mean incidence only where the cube is missing (logged)."""
    g = extras["geometry"]
    inc_mean = ref.meta.get("mean_incidence", 40.0)
    fe, fn, fu, finc = snow.fallback_los(dem.shape, inc_mean, direction)
    if g is not None and np.isfinite(g["inc"]).any():
        have = np.isfinite(g["inc"]) & np.isfinite(g["los_e"]) & np.isfinite(g["los_n"])
        los_e, los_n = np.where(have, g["los_e"], fe), np.where(have, g["los_n"], fn)
        los_u, inc = np.where(have, g["los_u"], fu), np.where(have, g["inc"], finc)
        source = "product radarGrid cube" + ("" if have.all() else f" ({have.mean():.0%} of grid; rest nominal)")
    else:
        los_e, los_n, los_u, inc = fe, fn, fu, finc
        source = f"nominal heading and scene-mean incidence {inc_mean:.1f} deg (no radarGrid cube)"
    n_e, n_n, n_u = surface_normal(dem, grid.transform.a)
    theta_loc = snow.local_incidence_from_los(n_e, n_n, n_u, los_e, los_n, los_u)
    ls_mask = snow.layover_shadow_from_los(dem, grid.transform.a, inc, los_e, los_n)
    return inc.astype("float32"), theta_loc, ls_mask, source


def process_track(stack, bbox, grid, dem, slope, cfg, P, tz):
    pc, sc = cfg["processing"], cfg["snow"]
    thr = threshold_of(cfg)
    key = stack["key"]
    proc, figs, tabs = P["processed"] / key, P["figures"] / key, P["tables"] / key
    print(f"\n=== {key} ===")
    print("  reference:", ", ".join(n[:70] for n, _ in stack["ref"]))
    ref, ref_lin, _, extras = read_mosaic(materialize(stack["ref"]), bbox, cfg, grid, dem=dem, with_geometry=True)
    if ref is None:
        print("  reference does not cover the AOI; skipping track")
        return None
    pols = list(ref_lin)
    co, cross = pols[0], pols[1] if len(pols) > 1 else pols[0]
    ref_db = {p: db(a) for p, a in ref_lin.items()}

    inc, theta_loc, ls_mask, geom_source = track_geometry(ref, extras, dem, slope, grid, stack["direction"])
    print(f"  geometry: {geom_source}")
    valid = np.isfinite(dem) & (slope <= pc["max_local_slope_deg"]) & ~ls_mask
    for p in pols:
        valid &= np.isfinite(ref_db[p])
    min_px = 2000  # ~3 km2 at 40 m
    if valid.sum() < min_px:
        print(f"  reference covers only {int(valid.sum())} usable pixels of the AOI; skipping track")
        return None
    write_tif(proc / "valid_mask.tif", valid.astype("uint8"), grid, nodata=None)
    write_tif(proc / "incidence.tif", inc, grid)
    write_tif(proc / "local_incidence.tif", theta_loc, grid)
    write_tif(proc / "layover_shadow.tif", ls_mask.astype("uint8"), grid, nodata=None)
    for p, a in ref_db.items():
        write_tif(proc / f"ref_{pd.Timestamp(ref.date):%Y%m%d}_{p}_dB.tif", a, grid)
    overlaps = [dict(o, date="reference") for o in extras["overlap"]]

    dates, labels, D_co, D_cross, RC, CLS, band_tabs, sens_tabs, names, rc_paths = ([] for _ in range(10))
    for day, items in stack["snow"].items():
        print("  analysis:", ", ".join(n[:70] for n, _ in items))
        s, lin, _, ex = read_mosaic(materialize(items), bbox, cfg, grid, pols)
        if s is None:
            continue
        lab = local_label(s.date, tz)
        overlaps += [dict(o, date=lab) for o in ex["overlap"]]
        sdb = {p: db(a) for p, a in lin.items()}
        d_co, d_cross = sdb[co] - ref_db[co], sdb[cross] - ref_db[cross]
        d_co[~valid], d_cross[~valid] = np.nan, np.nan
        if np.isfinite(d_co).sum() < 2000:
            print("    analysis image does not overlap the reference inside the AOI; skipping date")
            continue
        rc = snow.combined_ratio(d_co, d_cross, theta_loc)
        cls = snow.decrease_class_map(rc, valid, thr)
        tag = f"{pd.Timestamp(s.date):%Y%m%dT%H%M}"
        for k, a in {f"{co}_dB": sdb[co], f"{cross}_dB": sdb[cross], f"d{co}_dB": d_co,
                     f"d{cross}_dB": d_cross, "Rc_dB": rc}.items():
            write_tif(proc / f"{tag}_{k}.tif", a, grid)
        write_tif(proc / f"{tag}_decrease_class.tif", cls, grid, nodata=0)
        rc_paths.append({"date": str(pd.Timestamp(s.date)), "label": lab, "path": str(proc / f"{tag}_Rc_dB.tif")})
        layers = {f"d{co}": d_co, f"d{cross}": d_cross, co: sdb[co], cross: sdb[cross]}
        bt = snow.elevation_band_stats(s.date, dem, layers, cls, sc["elevation_band_m"])
        bt.insert(0, "track", key); bt.insert(2, "local_time", lab)
        band_tabs.append(bt)
        st = snow.threshold_sensitivity(s.date, rc, valid, sc["threshold_sensitivity_db"])
        st.insert(0, "track", key); st.insert(2, "local_time", lab)
        sens_tabs.append(st)
        dates.append(s.date); labels.append(lab); D_co.append(d_co); D_cross.append(d_cross)
        RC.append(rc); CLS.append(cls); names.append(", ".join(n for n, _ in items))
    if not dates:
        return None

    bands = pd.concat(band_tabs, ignore_index=True)
    sens = pd.concat(sens_tabs, ignore_index=True)
    tabs.mkdir(parents=True, exist_ok=True)
    bands.to_csv(tabs / "elevation_band_stats.csv", index=False)
    sens.to_csv(tabs / "threshold_sensitivity.csv", index=False)
    if overlaps:
        ov = pd.DataFrame(overlaps)
        ov.to_csv(tabs / "mosaic_overlap_check.csv", index=False)
        worst = ov.median_diff_db.abs().max()
        print(f"  frame overlap check: max |median HH difference| = {worst:.2f} dB "
              f"({'consistent' if worst < 0.5 else 'check for seams'})")

    ref_label = local_label(ref.date, tz)
    plots.fig_reference(grid, ref_db, dem, f"{ref_label} ({key})", None, figs / "fig1_reference.png")
    plots.fig_change(grid, dates, D_co, D_cross, RC, CLS, thr, [co, cross],
                     figs / "fig2_change_decrease.png", labels=labels)
    plots.fig_elevation(bands, [f"d{co}", f"d{cross}"], figs / "fig3_elevation_profiles.png")
    plots.fig_hist_sensitivity(D_co, D_cross, sens, [co, cross], figs / "fig4_hist_sensitivity.png")

    def frac_above(c, lab):
        hi = bands[(bands.local_time == lab) & (bands.elev_lo >= MIN_ELEV_SUMMARY)]
        return round(float((hi.decrease_fraction * hi.n).sum() / max(hi.n.sum(), 1)), 3)

    summary = {
        "track": key, "direction": "Descending" if stack["direction"] == "D" else "Ascending",
        "reference": ", ".join(n for n, _ in stack["ref"]), "reference_local_time": ref_label,
        "geometry_source": geom_source,
        "incidence_deg_in_valid_area": {"min": round(float(np.nanmin(inc[valid])), 1),
                                        "median": round(float(np.nanmedian(inc[valid])), 1),
                                        "max": round(float(np.nanmax(inc[valid])), 1)},
        "valid_fraction": round(float(valid.mean()), 3),
        "mosaic": "first-valid-pixel, frames in frame-number order" if len(stack["ref"]) > 1 else "single frame",
        "per_date": [{
            "local_time": lab, "granules": nm,
            "median_d_co_db": round(float(np.nanmedian(a)), 2),
            "median_d_cross_db": round(float(np.nanmedian(b)), 2),
            "decrease_fraction_valid_area": round(float((c == 2).sum() / max((c > 0).sum(), 1)), 3),
            "decrease_fraction_above_2000m": frac_above(c, lab),
            "transition_elev_m": snow.transition_elevation(bands[bands.local_time == lab], f"d{co}"),
        } for lab, nm, a, b, c in zip(labels, names, D_co, D_cross, CLS)],
    }
    (tabs / "track_result.json").write_text(json.dumps(
        {"version": RESULT_VERSION, "summary": summary, "rc": rc_paths}, indent=2, default=str))
    return {"summary": summary, "bands": bands, "sens": sens, "rc": list(zip(dates, labels, RC)), "valid": valid}


# ============================================================================ SNOTEL
def snotel_step(results, bbox, grid, cfg, P):
    """SNOTEL SWE/depth/temperature, radar Rc sampled at each station, soil-moisture availability."""
    from pyproj import Transformer
    from nisar_snow import ancillary
    stations = ancillary.snotel_stations(bbox)
    all_dates = [d for r in results for d, _, _ in r["rc"]]
    t0 = str((pd.Timestamp(min(all_dates)) - pd.Timedelta(days=40)).date())
    t1 = str((pd.Timestamp(max(all_dates)) + pd.Timedelta(days=5)).date())
    sno = ancillary.snotel_daily(stations.stationTriplet.tolist(), t0, t1)
    sno.to_csv(P["tables"] / "snotel_daily.csv", index=False)

    sm = ancillary.soil_moisture_availability(sno, stations.stationTriplet.tolist())
    missing = [stations.set_index("stationTriplet").at[t, "name"] for t, ok in sm.items() if not ok]
    if missing:
        print(f"\n  NOTE: no 2-inch soil moisture data returned for {len(missing)} of {len(sm)} SNOTEL "
              f"stations ({', '.join(missing)}). They cannot be used to validate soil moisture.")

    win = cfg["processing"].get("snotel_window_pixels", 1)
    rows = []
    for r in results:
        for d, lab, rc in r["rc"]:
            v = ancillary.sample_at_points(rc, grid, stations.longitude, stations.latitude, window=win)
            t_local = pd.Timestamp(lab.rsplit(" ", 1)[0])
            for (_, st), val in zip(stations.iterrows(), v):
                row = {"track": r["summary"]["track"], "local_time": lab, "station": st.stationTriplet,
                       "name": st["name"], "elevation_m": round(st.elevation * 0.3048),
                       "Rc_dB": round(float(val), 2) if np.isfinite(val) else np.nan}
                if len(sno):
                    row.update({k: round(v_, 1) if np.isfinite(v_) else np.nan
                                for k, v_ in ancillary.station_context(sno, st.stationTriplet, t_local).items()})
                rows.append(row)
    pts = pd.DataFrame(rows)
    pts.to_csv(P["tables"] / "snotel_vs_nisar.csv", index=False)
    tr = Transformer.from_crs(4326, grid.crs, always_xy=True)
    stations["x"], stations["y"] = tr.transform(stations.longitude.values, stations.latitude.values)
    if len(sno):
        passes = [(lab, r["summary"]["track"]) for r in results for _, lab, _ in r["rc"]]
        plots.fig_snotel(sno, passes, P["figures"] / "fig5_snotel_swe.png",
                         names=dict(zip(stations.stationTriplet, stations["name"])))
    covered = pts.dropna(subset=["Rc_dB"])
    print(f"  SNOTEL stations inside imaged area: {covered.station.nunique()} "
          f"({', '.join(covered['name'].unique()) or 'none'})")
    return stations, {stations.set_index("stationTriplet").at[t, "name"]: ok for t, ok in sm.items()}


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--local", help="folder with GCOV .h5 files (skip search/download)")
    ap.add_argument("--ref", help="with --local: file name of the reference granule")
    ap.add_argument("--track", type=int, nargs="*", help="only these track numbers")
    ap.add_argument("--search-only", action="store_true")
    ap.add_argument("--stream", action="store_true",
                    help="read only the AOI window over HTTPS instead of downloading whole granules")
    ap.add_argument("--no-snotel", action="store_true")
    ap.add_argument("--redo", action="store_true", help="reprocess tracks that already have saved outputs")
    ap.add_argument("--dem", help="optional local DEM GeoTIFF instead of Copernicus download")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    P = {k: ROOT / v for k, v in cfg["paths"].items()}
    tz = cfg["study_area"].get("timezone", "UTC")

    _MODE.update(stream=args.stream, raw=ROOT / cfg["paths"]["raw"])
    aoi_name, bbox, stacks = find_stacks(cfg, args)
    if not stacks:
        sys.exit("No track with a reference and at least one snow-season date.")

    # common grid + terrain (grid from the first reference; reused on later runs)
    grid_file = P["processed"] / "dem.tif"
    if grid_file.exists() and not args.redo:
        import rasterio
        from pyproj import CRS
        with rasterio.open(grid_file) as src:
            grid = Grid(CRS.from_wkt(src.crs.to_wkt()), src.transform, (src.height, src.width))
    else:
        _, _, grid, _ = read_mosaic(materialize(stacks[0]["ref"]), bbox, cfg)
    if args.dem:
        import rasterio
        with rasterio.open(args.dem) as src:
            dem = to_grid(src.read(1).astype("float32"), src.transform, src.crs, grid)
    elif grid_file.exists() and not args.redo:
        import rasterio
        with rasterio.open(grid_file) as src:
            dem = src.read(1)
    else:
        dem = load_dem(bbox, grid, P["ancillary"])
    slope, _ = terrain(dem, grid.transform.a)
    write_tif(P["processed"] / "dem.tif", dem, grid)
    write_tif(P["processed"] / "slope.tif", slope, grid)

    results, failed = [], []
    for st in stacks:
        done = None if args.redo else load_done(st["key"], P)
        if done:
            print(f"\n=== {st['key']} === already processed, reusing saved outputs and redrawing its figures "
                  "(use --redo to reprocess from the NISAR files)")
            replot_track(st["key"], done, grid, dem, cfg, P)
            results.append(done)
            continue
        try:
            r = process_track(st, bbox, grid, dem, slope, cfg, P, tz)
            if r:
                results.append(r)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  !! {st['key']} failed: {e}. Continuing with the next track.")
            failed.append(st["key"])
    if failed:
        print(f"\nTracks that failed: {', '.join(failed)}. Re-run the same command to retry only these.")
    if not results:
        sys.exit("No track produced results.")

    # ------------------------------------------------------------------ combined outputs
    bands = pd.concat([r["bands"] for r in results], ignore_index=True)
    bands.to_csv(P["tables"] / "elevation_band_stats_all_tracks.csv", index=False)
    pd.concat([r["sens"] for r in results]).to_csv(P["tables"] / "threshold_sensitivity_all_tracks.csv", index=False)
    plots.fig_timeline(bands, P["figures"] / "fig6_timeline_all_tracks.png", min_elev=MIN_ELEV_SUMMARY,
                      periods=(cfg.get("plots") or {}).get("fig6_periods"))
    plots.fig_coverage(grid, dem, [(r["summary"]["track"], r["valid"]) for r in results],
                       P["figures"] / "fig0_track_coverage.png")

    stations, soil_ok = None, None
    if not args.no_snotel:
        try:
            stations, soil_ok = snotel_step(results, bbox, grid, cfg, P)
        except Exception as e:  # network / API changes should not stop the SAR analysis
            print(f"  SNOTEL step skipped: {e}")
    plots.fig_reference(grid, {}, dem, "", stations, P["figures"] / "fig_dem_snotel.png")

    summary = {"aoi": aoi_name, "bbox": bbox, "grid_epsg": grid.crs.to_epsg(),
               "grid_res_m": grid.transform.a, "decrease_threshold_db": threshold_of(cfg),
               "collections_searched": cfg["search"]["collections"],
               "snotel_soil_moisture_available": soil_ok,
               "definitions": DEFINITIONS,
               "tracks": [r["summary"] for r in results]}
    (P["tables"] / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "definitions"}, indent=2, default=str))


if __name__ == "__main__":
    main()
