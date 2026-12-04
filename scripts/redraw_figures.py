#!/usr/bin/env python
"""Redraw every figure from the saved outputs only. No search, no download, no internet.

Run this after changing nisar_snow/plots.py:
    python scripts/redraw_figures.py

Needs a finished run of scripts/run_all.py (data/processed and outputs/tables must exist).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import rasterio
import yaml
from pyproj import CRS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nisar_snow import plots  # noqa: E402
from nisar_snow.preprocess import Grid  # noqa: E402
from run_all import MIN_ELEV_SUMMARY, load_done, replot_track  # noqa: E402


def main():
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    P = {k: ROOT / v for k, v in cfg["paths"].items()}

    dem_file = P["processed"] / "dem.tif"
    if not dem_file.exists():
        sys.exit(f"{dem_file} not found. Run scripts/run_all.py once first.")
    with rasterio.open(dem_file) as src:
        grid = Grid(CRS.from_wkt(src.crs.to_wkt()), src.transform, (src.height, src.width))
        dem = src.read(1)

    results = []
    for f in sorted(P["tables"].glob("T*/track_result.json")):
        key = f.parent.name
        done = load_done(key, P)
        if not done:
            continue
        print(f"{key}: redrawing figures 1 to 4")
        replot_track(key, done, grid, dem, cfg, P)
        results.append(done)
    if not results:
        sys.exit("No saved track outputs found in outputs/tables.")

    print("Redrawing figures 0 and 6")
    bands = pd.concat([r["bands"] for r in results], ignore_index=True)
    plots.fig_timeline(bands, P["figures"] / "fig6_timeline_all_tracks.png", min_elev=MIN_ELEV_SUMMARY,
                      periods=(cfg.get("plots") or {}).get("fig6_periods"))
    plots.fig_coverage(grid, dem, [(r["summary"]["track"], r["valid"]) for r in results],
                       P["figures"] / "fig0_track_coverage.png")

    sno_file, pts_file = P["tables"] / "snotel_daily.csv", P["tables"] / "snotel_vs_nisar.csv"
    if sno_file.exists():
        print("Redrawing figure 5")
        sno = pd.read_csv(sno_file)
        names = None
        if pts_file.exists():
            pts = pd.read_csv(pts_file)
            names = dict(zip(pts["station"], pts["name"]))
        passes = [(lab, r["summary"]["track"]) for r in results for _, lab, _ in r["rc"]]
        plots.fig_snotel(sno, passes, P["figures"] / "fig5_snotel_swe.png", names=names)
    else:
        print("snotel_daily.csv not found; figure 5 not redrawn")
    print(f"Done. Figures are in {P['figures']}")


if __name__ == "__main__":
    main()
