"""Search and download NISAR L2 GCOV granules from ASF DAAC via earthaccess.

Earthdata Login credentials are read by earthaccess from ~/.netrc,
EARTHDATA_USERNAME / EARTHDATA_PASSWORD, or an interactive prompt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

# NISAR_L2_PR_GCOV_005_172_A_008_2005_DHDH_A_20251122T024618_20251122T024652_X05007_N_F_J_001.h5
GCOV_RE = re.compile(
    r"NISAR_(?P<instr>[LS])2_(?P<ptype>[A-Z]{2})_GCOV_(?P<cycle>\d{3})_(?P<track>\d{3})_"
    r"(?P<direction>[AD])_(?P<frame>\d{3})_(?P<mode>\d{4})_(?P<pol>[A-Z]{4})_(?P<source>[AM])_"
    r"(?P<start>\d{8}T\d{6})_(?P<end>\d{8}T\d{6})_(?P<crid>[A-Z]\d{5})_(?P<accuracy>[PMNF])_"
    r"(?P<coverage>[FP])_(?P<loc>[A-Z])_(?P<counter>\d{3})"
)


@dataclass
class Granule:
    name: str
    url: str
    collection: str
    track: int
    direction: str
    frame: int
    mode: str
    pol: str
    crid: str
    coverage: str
    start: datetime
    obj: object = None  # earthaccess DataGranule

    @property
    def stack_key(self) -> tuple:
        """Granules with the same key share viewing geometry and can be differenced."""
        return (self.track, self.direction, self.frame)


def parse_name(name: str) -> dict | None:
    m = GCOV_RE.search(name)
    if not m:
        return None
    d = m.groupdict()
    d["start"] = datetime.strptime(d["start"], "%Y%m%dT%H%M%S")
    return d


def search_gcov(bbox, start, end, collections, max_results=200) -> list[Granule]:
    import earthaccess

    earthaccess.login()
    out: list[Granule] = []
    for short_name in collections:
        results = earthaccess.search_data(
            short_name=short_name,
            bounding_box=tuple(bbox),
            temporal=(start, end),
            count=max_results,
        )
        for g in results:
            links = [u for u in g.data_links(access="external") if u.endswith(".h5")]
            if not links:
                continue
            name = Path(links[0]).name
            meta = parse_name(name)
            if meta is None or meta["instr"] != "L":
                continue
            out.append(Granule(
                name=name, url=links[0], collection=short_name,
                track=int(meta["track"]), direction=meta["direction"], frame=int(meta["frame"]),
                mode=meta["mode"], pol=meta["pol"], crid=meta["crid"], coverage=meta["coverage"],
                start=meta["start"], obj=g,
            ))
    return dedupe(out)


def dedupe(granules: list[Granule]) -> list[Granule]:
    """Keep one granule per acquisition: prefer VALIDATED over PROVISIONAL over BETA,
    then the newest CRID (processing version)."""
    rank = {"NISAR_L2_GCOV_V1": 2, "NISAR_L2_GCOV_PROVISIONAL_V1": 1, "NISAR_L2_GCOV_BETA_V1": 0}
    best: dict[tuple, Granule] = {}
    for g in granules:
        key = (g.stack_key, g.start)
        cur = best.get(key)
        if cur is None or (rank.get(g.collection, 0), g.crid) > (rank.get(cur.collection, 0), cur.crid):
            best[key] = g
    return sorted(best.values(), key=lambda g: (g.stack_key, g.start))


def to_table(granules: list[Granule]) -> pd.DataFrame:
    maturity = {"NISAR_L2_GCOV_V1": "VALIDATED", "NISAR_L2_GCOV_PROVISIONAL_V1": "PROVISIONAL",
                "NISAR_L2_GCOV_BETA_V1": "BETA"}
    return pd.DataFrame([{
        "name": g.name, "collection": g.collection, "maturity": maturity.get(g.collection, "?"), "track": g.track, "direction": g.direction,
        "frame": g.frame, "mode": g.mode, "pol": g.pol, "crid": g.crid, "coverage": g.coverage,
        "start": g.start,
    } for g in granules])


def select_stack(granules: list[Granule], reference_window, snow_window, min_images=2):
    """Pick the track/frame stack with a snow-free reference plus the most snow-season dates.

    Returns (reference_granule, [analysis granules]) or (None, []) if nothing qualifies.
    """
    ref0, ref1 = (pd.Timestamp(x) for x in reference_window)
    snw0, snw1 = (pd.Timestamp(x) for x in snow_window)
    stacks: dict[tuple, list[Granule]] = {}
    for g in granules:
        stacks.setdefault(g.stack_key, []).append(g)

    best, best_score = (None, []), -1
    for key, gs in stacks.items():
        refs = [g for g in gs if ref0 <= pd.Timestamp(g.start) <= ref1]
        snow = [g for g in gs if snw0 <= pd.Timestamp(g.start) <= snw1]
        if not refs or len(snow) + 1 < min_images:
            continue
        # Prefer dual-pol, full-coverage granules; latest reference = closest in vegetation state
        refs.sort(key=lambda g: (g.coverage == "F", g.start))
        score = len(snow) * 10 + sum(g.coverage == "F" for g in snow)
        if score > best_score:
            best, best_score = (refs[-1], sorted(snow, key=lambda g: g.start)), score
    return best


def select_all_stacks(granules: list[Granule], reference_window, snow_window):
    """Group by track + direction (frames are mosaicked per date).

    Returns a list of stacks: {"track", "direction", "ref": [granules on the reference day],
    "snow": {day: [granules]}}. The reference day is the latest day in the reference window.
    """
    ref0, ref1 = (pd.Timestamp(x) for x in reference_window)
    snw0, snw1 = (pd.Timestamp(x) for x in snow_window)
    by_track: dict[tuple, dict] = {}
    for g in granules:
        day = pd.Timestamp(g.start).normalize()
        by_track.setdefault((g.track, g.direction), {}).setdefault(day, []).append(g)
    stacks = []
    for (track, direction), days in sorted(by_track.items()):
        refs = sorted(d for d in days if ref0 <= d <= ref1)
        snow = {d: days[d] for d in sorted(days) if snw0 <= d <= snw1}
        if refs and snow:
            # frames sorted by frame number so every date is mosaicked in the same order
            srt = lambda gs: sorted(gs, key=lambda g: (g.frame, g.name))
            stacks.append({"track": track, "direction": direction, "ref": srt(days[refs[-1]]),
                           "snow": {d: srt(v) for d, v in snow.items()}})
    return stacks


def download(granules: list[Granule], out_dir: str | Path) -> list[Path]:
    import earthaccess

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [g for g in granules if not (out_dir / g.name).exists()]
    if todo:
        earthaccess.download([g.obj for g in todo], local_path=str(out_dir))
    return [out_dir / g.name for g in granules]


def open_remote(granules: list[Granule]):
    """Open granules over HTTPS without downloading. Only the byte ranges that are read
    (the AOI window) are transferred, so local disk use stays in the tens of MB."""
    import earthaccess

    return earthaccess.open([g.obj for g in granules])
