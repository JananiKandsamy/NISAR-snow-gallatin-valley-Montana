"""Figures for the technical report (matplotlib, 300 dpi)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, GRID = "#191919", "#d9d9d9"
SERIES = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
# diverging: decrease (blue) - neutral gray - increase (orange)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#0b4a99", BLUE, "#e6e6e6", ORANGE, "#9c3a0b"])
MASKED = "#8c8c8c"  # masked / no data, the same in every map
CLASSCMAP = ListedColormap([MASKED, "#d0d0d0", BLUE])  # masked, no significant decrease, decrease
MINUS = "\u2212"
from matplotlib.ticker import FuncFormatter  # noqa: E402
THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}")  

import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # quiet font fallback warnings
FS = 9  # single font size for all figure text
plt.rcParams.update({
    # Times New Roman (Windows/Mac); Liberation Serif has identical metrics on Linux
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": "serif", "mathtext.it": "serif:italic",
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
    "ytick.labelsize": FS, "legend.fontsize": FS, "figure.titlesize": FS,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "xtick.color": "#555555",
    "ytick.color": "#555555", "axes.grid": False, "savefig.dpi": 300, "figure.dpi": 110,
    "legend.frameon": False,
})


def _extent(grid):
    h, w = grid.shape
    t = grid.transform
    return [t.c / 1e3, (t.c + w * t.a) / 1e3, (t.f + h * t.e) / 1e3, t.f / 1e3]


def _hillshade(dem, res, az=315, alt=45):
    gy, gx = np.gradient(dem, res)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(az), np.radians(alt)
    return np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)


def _fmt(ax, title):
    ax.set_title(title, loc="center", color=TEXT)
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.tick_params(labelsize=FS)


def fig_reference(grid, ref_db: dict, dem, ref_label, stations=None, out=None):
    pols = list(ref_db)
    fig, axs = plt.subplots(1, len(pols) + 1, figsize=(3.2 * (len(pols) + 1), 3.2), constrained_layout=True,
                            squeeze=False)
    axs = axs[0]
    ext = _extent(grid)
    hs = _hillshade(np.nan_to_num(dem, nan=np.nanmean(dem)), grid.transform.a)
    axs[0].imshow(hs, cmap="gray", extent=ext, vmin=-0.2, vmax=1)
    im = axs[0].imshow(dem, cmap="Greys", alpha=0.35, extent=ext)
    if stations is not None and len(stations):
        axs[0].scatter(stations["x"] / 1e3, stations["y"] / 1e3, s=18, c=ORANGE, edgecolor="white", lw=0.8,
                       label="SNOTEL", zorder=3)
        if "name" in stations:
            xy = stations[["x", "y"]].values
            for i, (_, r) in enumerate(stations.iterrows()):
                # stations within 5 km of an earlier one get their label on the center
                near = any(np.hypot(*(xy[i] - xy[j])) < 5000 for j in range(i))
                axs[0].annotate(r["name"], (r["x"] / 1e3, r["y"] / 1e3), xytext=(-5 if near else 5, 3),
                                textcoords="offset points", ha="right" if near else "center",
                                fontsize=FS, color=TEXT)
        axs[0].legend(loc="lower center", fontsize=FS, frameon=True, facecolor="white")
    fig.colorbar(im, ax=axs[0], shrink=0.8, label="Elevation (m)")
    _fmt(axs[0], "(a) Copernicus DEM")
    for i, p in enumerate(pols, 1):
        a = ref_db[p]
        lo, hi = np.nanpercentile(a, [2, 98])
        im = axs[i].imshow(a, cmap="gray", vmin=lo, vmax=hi, extent=ext)
        fig.colorbar(im, ax=axs[i], shrink=0.8, label=r"$\gamma^0$ (dB)")
        _fmt(axs[i], f"({chr(97 + i)}) {p[:2]} reference {ref_label}")
    _save(fig, out)


def fig_change(grid, dates, d_co, d_cross, rc, cls, threshold, pols, out=None, labels=None):
    n = len(dates)
    fig, axs = plt.subplots(n, 4, figsize=(12, 3.0 * n), constrained_layout=True, squeeze=False)
    ext = _extent(grid)
    thr = f"{threshold:g}".replace("-", MINUS)
    for r, d in enumerate(dates):
        lab = labels[r] if labels else pd.Timestamp(d).strftime("%Y-%m-%d")
        for c, (arr, ttl) in enumerate([(d_co[r], f"\u0394{pols[0][:2]}"), (d_cross[r], f"\u0394{pols[1][:2]}"),
                                        (rc[r], "Rc")]):
            axs[r, c].set_facecolor(MASKED)  # NaN pixels
            im = axs[r, c].imshow(arr, cmap=DIVERGING, vmin=-6, vmax=6, extent=ext)
            _fmt(axs[r, c], f"{ttl}, {lab}")
            fig.colorbar(im, ax=axs[r, c], shrink=0.8, label="dB vs. reference")
        axs[r, 3].imshow(cls[r], cmap=CLASSCMAP, vmin=0, vmax=2, extent=ext, interpolation="nearest")
        frac = (cls[r] == 2).sum() / max((cls[r] > 0).sum(), 1)
        pct = "<1%" if 0 < frac < 0.005 else f"{frac:.0%}"
        _fmt(axs[r, 3], f"Decrease, {lab}: {pct}")
    fig.legend(handles=[Patch(color=BLUE, label=f"Backscatter decrease (Rc \u2264 {thr} dB)"),
                        Patch(color="#d0d0d0", label="No significant decrease"),
                        Patch(color=MASKED, label="Masked / no data")],
               loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, fontsize=FS)
    _save(fig, out)


def fig_elevation(bands: pd.DataFrame, pols, out=None):
    dates = sorted(bands["date"].unique())
    colors = _date_colors(len(dates))
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True, sharey=True)
    for d, col in zip(dates, colors):
        g = bands[bands.date == d].sort_values("elev_mid")
        lab = g["local_time"].iloc[0] if "local_time" in g else pd.Timestamp(d).strftime("%Y-%m-%d")
        for ax, p in zip(axs[:2], pols):
            ax.plot(g[f"{p}_mean"], g["elev_mid"], color=col, lw=2, label=lab)
        axs[2].plot(g["decrease_fraction"] * 100, g["elev_mid"], color=col, lw=2, label=lab)
    for ax, ttl, xl in [(axs[0], f"(a) {pols[0].lstrip('d')[:2]} change by elevation", "Δγ⁰ (dB)"),
                        (axs[1], f"(b) {pols[1].lstrip('d')[:2]} change by elevation", "Δγ⁰ (dB)"),
                        (axs[2], "(c) Area with backscatter decrease", "Share of valid pixels in band (%)")]:
        ax.set_title(ttl, loc="center")
        ax.set_xlabel(xl)
        ax.grid(color=GRID, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs[:2]:
        ax.axvline(0, color="#888888", lw=0.8)
    axs[0].set_ylabel("Elevation (m a.s.l.)")
    axs[0].yaxis.set_major_formatter(THOUSANDS)
    handles, labels = axs[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=len(labels), fontsize=FS)
    _save(fig, out)


def fig_hist_sensitivity(d_co, d_cross, sens: pd.DataFrame, pols, out=None):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.0), constrained_layout=True)
    bins = np.linspace(-10, 10, 81)
    for arr, col, p in [(d_co, BLUE, pols[0]), (d_cross, ORANGE, pols[1])]:
        v = np.concatenate([a[np.isfinite(a)].ravel() for a in arr])
        axs[0].hist(v, bins=bins, histtype="step", lw=2, color=col, density=True, label=p[:2])
    axs[0].axvline(0, color="#888888", lw=0.8)
    axs[0].set_title("(a) Backscatter change vs. reference, all dates pooled", loc="center")
    axs[0].set_xlabel("Δγ⁰ (dB)")
    axs[0].set_ylabel("Density")
    axs[0].legend()
    dates = sorted(sens["date"].unique())
    for d, col in zip(dates, _date_colors(len(dates))):
        g = sens[sens.date == d]
        axs[1].plot(g.threshold_db, g.decrease_fraction * 100, "-o", ms=4, color=col, lw=2,
                    label=g["local_time"].iloc[0] if "local_time" in g else pd.Timestamp(d).strftime("%Y-%m-%d"))
    ths = sorted(sens["threshold_db"].unique())
    axs[1].set_xticks(ths)
    axs[1].set_xticklabels([f"{t:g}".replace("-", MINUS) for t in ths])
    axs[1].set_title("(b) Threshold sensitivity", loc="center")
    axs[1].set_xlabel("Rc threshold (dB)")
    axs[1].set_ylabel("Valid area with Rc \u2264 threshold (%)")
    axs[1].legend(fontsize=FS)
    for ax in axs:
        ax.grid(color=GRID, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out)


def fig_snotel(snotel: pd.DataFrame, passes, out=None, names=None, lead_days=3):
    """SNOTEL SWE with NISAR acquisitions.
    passes: [(local_time_label, track_key)], e.g. ("2026-10-12 20:37 MDT", "T013D").
    The time axis starts `lead_days` before the first snow so the snow-free months are not shown."""
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7, 3.3), constrained_layout=True)
    snotel = snotel.assign(date=pd.to_datetime(snotel["date"]))
    stations = snotel["station"].unique()[:6]
    for st, col in zip(stations, SERIES):
        g = snotel[snotel.station == st].sort_values("date")
        if "WTEQ" in g:
            ax.plot(g.date, g.WTEQ * 25.4, color=col, lw=2, label=(names or {}).get(st, st))

    # NISAR passes at local clock time (SNOTEL dates are local)
    times = []
    for lab, key in passes:
        t = pd.Timestamp(lab.rsplit(" ", 1)[0])
        times.append(t)
        ax.axvline(t, color="#555555", lw=1.0, ls="--" if key.endswith("D") else ":")

    snow = snotel[snotel.get("WTEQ", pd.Series(dtype=float)) > 0]
    start = (snow.date.min() if len(snow) else min(times)) - pd.Timedelta(days=lead_days)
    end = max(snotel.date.max(), max(times)) + pd.Timedelta(days=1)
    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))  # one label per week
    ax.xaxis.set_minor_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color="#555555", lw=1.0, ls="--"), Line2D([], [], color="#555555", lw=1.0, ls=":")]
    labels += ["NISAR acquisition, evening pass", "NISAR acquisition, morning pass"]
    ax.legend(handles, labels, fontsize=FS, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_ylabel("SWE (mm)")
    ax.set_xlabel("Date")
    ax.set_title("SNOTEL snow water equivalent and NISAR acquisitions", loc="center")
    ax.grid(color=GRID, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out)


def fig_timeline(bands: pd.DataFrame, out=None, min_elev=2000, min_pixels=200, periods=None):
    """All tracks and dates.
    (a) Area with backscatter decrease by elevation, one line per snow period.
        periods: [(label, track, local date "YYYY-MM-DD")]; if empty, each track's date with the
        largest decrease above `min_elev` is used. Bands with < `min_pixels` valid pixels are center out.
    (b) Area with backscatter decrease above `min_elev` through time, one series per track."""
    import matplotlib.dates as mdates

    acq = bands[["track", "date", "local_time"]].drop_duplicates().sort_values("date").reset_index(drop=True)
    acq["t_local"] = [pd.Timestamp(x.rsplit(" ", 1)[0]) for x in acq.local_time]
    tracks = sorted(acq.track.unique())
    tcol = {t: SERIES[i % len(SERIES)] for i, t in enumerate(tracks)}

    pts = []
    for _, a in acq.iterrows():
        g = bands[(bands.track == a.track) & (bands.date == a.date)]
        hi = g[g.elev_lo >= min_elev]
        pts.append((a.t_local, (hi.decrease_fraction * hi.n).sum() / max(hi.n.sum(), 1) * 100, a.track, a.date))

    if not periods:  # fallback: each track's strongest date
        periods = []
        for t in tracks:
            d, f = max(((d, f) for d, f, tt, _ in pts if tt == t), key=lambda x: x[1])
            periods.append((f"Largest decrease", t, d.strftime("%Y-%m-%d")))

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    pcols = ["#8c8c8c"] + SERIES  # first period (baseline) in grey, then the fixed series order
    for (label, t, day), col in zip(periods, pcols):
        hit = [(tl, d) for tl, _, tt, d in pts if tt == t and tl.strftime("%Y-%m-%d") == str(day)]
        if not hit:
            print(f"  fig 6: no acquisition for {t} on {day}; line skipped")
            continue
        tl, d = hit[0]
        g = bands[(bands.track == t) & (bands.date == d) & (bands.n >= min_pixels)].sort_values("elev_mid")
        axs[0].plot(g.decrease_fraction * 100, g.elev_mid, color=col, lw=2,
                    label=f"{label}, {tl.strftime('%d %b')} ({t})")
    axs[0].set_title("(a) Area with backscatter decrease by elevation", loc="center")
    axs[0].set_xlabel("Share of valid pixels in band (%)")
    axs[0].set_ylabel("Elevation (m a.s.l.)")
    axs[0].yaxis.set_major_formatter(THOUSANDS)
    axs[0].set_xlim(0, 100)
    axs[0].legend(fontsize=FS, loc="lower right")

    for t in tracks:
        p = sorted((d, f) for d, f, tt, _ in pts if tt == t)
        axs[1].plot([d for d, _ in p], [f for _, f in p], "-" + ("o" if t.endswith("D") else "s"), ms=6,
                    lw=1.2, color=tcol[t], mec="white", mew=1.0,
                    label=f"{t} ({'evening' if t.endswith('D') else 'morning'} pass)")
    axs[1].set_title(f"(b) Area with backscatter decrease above {min_elev:,} m", loc="center")
    axs[1].set_ylabel(f"Share of valid pixels above {min_elev:,} m (%)")
    axs[1].set_ylim(0, 100)
    axs[1].set_xlabel("Date")
    axs[1].legend(fontsize=FS, loc="upper center")
    axs[1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    for ax in axs:
        ax.grid(color=GRID, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out)


def fig_coverage(grid, dem, masks, out=None):
    """Valid (imaged, unmasked) area of each track over a hillshade."""
    n = len(masks)
    fig, axs = plt.subplots(1, n, figsize=(2.6 * n, 3.0), constrained_layout=True, squeeze=False)
    ext = _extent(grid)
    hs = _hillshade(np.nan_to_num(dem, nan=np.nanmean(dem)), grid.transform.a)
    for ax, (key, m), col in zip(axs[0], masks, SERIES):
        ax.imshow(hs, cmap="gray", extent=ext, vmin=-0.2, vmax=1)
        ax.imshow(np.where(m, 1.0, np.nan), cmap=ListedColormap([col]), alpha=0.45, extent=ext)
        ax.set_title(f"{key}: {m.mean():.0%} usable coverage", loc="center")
        ax.set_xticks([]); ax.set_yticks([])
    _save(fig, out)


def _date_colors(n):
    if n <= 3:
        return SERIES[:n]
    return [plt.cm.Blues(x) for x in np.linspace(0.35, 0.95, n)]  # sequential for longer series


def _save(fig, out):
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
