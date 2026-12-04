# NISAR L-band GCOV snow analysis: Gallatin Valley, Montana

Reproducible code for the Montana State University NISAR technical assessment.

## What it does

|Task|Where|
|-|-|
|1. Find and download NISAR L2 GCOV granules|`nisar\_snow/search.py` (earthaccess, ASF DAAC)|
|2. Preprocess and map backscatter|`nisar\_snow/gcov.py`, `nisar\_snow/preprocess.py`|
|3. Spatial and temporal backscatter change|`nisar\_snow/snow.py`, `nisar\_snow/plots.py`|
|4. NISAR + SMAP + ancillary soil moisture (prototype)|`nisar\_snow/soil\_moisture.py`, `tests/test\_soil\_moisture.py`|
|Ancillary SNOTEL / SMAP|`nisar\_snow/ancillary.py`|

### Processing chain

1. Read only the study-area window from each HDF5 grid. Mask pixels with product `mask` = 0 (invalid or partially focused) or 255 (fill), and γ⁰ ≤ 0 (mask values per the GCOV product specification, JPL D-102274).
2. Approximate Lee filter in linear power, with speckle variance from each pixel's number of looks (`numberOfLooks`).
3. Average linear power onto a common 40 m UTM grid, then convert to dB.
4. Adjacent frames on one date: first-valid-pixel mosaic (no averaging). Frames are always used in frame-number order, so overlap pixels come from the same frame on every date. The median HH difference in each overlap is written to `mosaic\_overlap\_check.csv` as a seam check.
5. Geometry per pixel from the product's own radar-geometry cube (`metadata/radarGrid`): incidence angle and line-of-sight unit vector, interpolated in 3-D to each pixel at its Copernicus GLO-30 DEM height. Local incidence angle = angle between the DEM surface normal and the line of sight. If a product has no cube, a nominal heading and scene-mean incidence are used, and `summary.json` says so (`geometry\_source`).
6. Residual terrain screening (GCOV is already radiometrically terrain corrected; this is quality control, not a second correction): pixels steeper than 35° and pixels in approximate active layover or shadow are excluded. Passive layover/shadow cast by neighbouring terrain is not modelled.
7. Change detection: each post-storm image is differenced against a snow-free reference from the same track. HH and HV changes are combined into Rc with the Nagler et al. (2016) incidence-dependent weighting (k = 0.5, θ1 = 20°, θ2 = 45°). That method was developed for Sentinel-1 C-band VV/VH; applying it to NISAR L-band HH/HV is an adaptation that has not been validated.
8. Pixels with Rc ≤ −2 dB form the **backscatter decrease** class. This describes a radar change only. At L-band a decrease can come from wet snow, soil freezing under dry snow, or soil moisture or vegetation change, so the cause is judged with SNOTEL snow and air-temperature records, not assumed. The threshold is exploratory and tested from −1 to −3 dB.
9. Elevation-band statistics, threshold sensitivity, transition elevation, SNOTEL comparison, figures.

## Setup

```bash
pip install -r requirements.txt
```

Earthdata Login: create an account at https://urs.earthdata.nasa.gov, then either add it to `\~/.netrc` (Windows: `%USERPROFILE%\\\_netrc`) as `machine urs.earthdata.nasa.gov login USER password PASS`, or let `earthaccess.login()` prompt you.

## Run

```bash
# 1. List available GCOV acquisitions over the study area (writes outputs/tables/search\_\*.csv)
python scripts/run\_all.py --search-only

# 2. Full run, streaming only the study-area window of each granule (low disk use)
python scripts/run\_all.py --stream

# Other options
python scripts/run\_all.py                    # download whole granules instead of streaming
python scripts/run\_all.py --stream --track 13 85   # selected tracks only
python scripts/run\_all.py --stream --redo    # reprocess everything from the NISAR files
python scripts/run\_all.py --local data/raw   # granules you already have
```

To redraw only the figures from saved outputs (no search, no download, no internet; about a minute): `python scripts/redraw\_figures.py`. Close any open figure files first; Windows will not overwrite an open PNG. `fig\_dem\_snotel.png` is not redrawn by this script.

Finished tracks are reused on later runs and only their figures are redrawn. Outputs saved by an older version of the code are reprocessed automatically. If a track fails (e.g. a network error), the others continue; rerun the same command to retry it.

Edit `config.yaml` to change the study area, dates, polarizations, grid resolution, threshold or the Fig 6 snow periods (`plots: fig6\_periods`). If the Gallatin Valley has no usable pair, the script tries the alternative areas listed in the assessment brief.

## Data collections

|Collection|Maturity|Acquisitions|
|-|-|-|
|`NISAR\_L2\_GCOV\_V1`|VALIDATED (fully calibrated and validated)|from 2026-10-21|
|`NISAR\_L2\_GCOV\_PROVISIONAL\_V1`|PROVISIONAL (calibrated, partially validated)|from 2026-06-17|
|`NISAR\_L2\_GCOV\_BETA\_V1`|BETA (pre-calibration)|subset of 2025-10-17 to 2026-01-20|

All three are searched. When the same acquisition exists in more than one, the most mature is used. The maturity of every granule is listed in the search CSV. Check ASF for the current status of the NISAR Level-3 soil moisture product (SME2).

## Outputs

* `data/processed/T###X/`: per track: reference HH/HV (dB), per-date HH/HV, ΔHH, ΔHV, Rc, `\*\_decrease\_class.tif` (0 masked, 1 no significant decrease, 2 backscatter decrease), incidence, local incidence, layover/shadow, valid mask. Also `dem.tif` and `slope.tif`.
* `outputs/figures/T###X/`: `fig1\_reference.png` (HH/HV backscatter maps), `fig2\_change\_decrease.png`, `fig3\_elevation\_profiles.png`, `fig4\_hist\_sensitivity.png`.
* `outputs/figures/`: `fig0\_track\_coverage.png`, `fig5\_snotel\_swe.png`, `fig6\_timeline\_all\_tracks.png`, `fig\_dem\_snotel.png`.
`fig6` (a): area with backscatter decrease by elevation, one line per snow period set in `config.yaml` (if the list is empty, each track's strongest date is used). Bands with fewer than 200 valid pixels are left out. (b): share of valid area with a decrease above 2,000 m through time, one series per track.
* In all maps, masked / no-data pixels are mid grey.
* `outputs/tables/`: `summary.json` (includes a `definitions` block for every reported fraction), per-track and combined elevation-band statistics, threshold sensitivity, `mosaic\_overlap\_check.csv`, `snotel\_daily.csv`, `snotel\_vs\_nisar.csv`.
* Times are local (America/Denver): descending passes are evening (about 20:30), ascending passes morning (about 06:15).

### How fractions are defined

* `valid\_fraction`: valid pixels divided by all pixels of the study-area grid.
* `decrease\_fraction\_valid\_area`: pixels in the decrease class divided by valid pixels on that date.
* `decrease\_fraction\_above\_2000m`: the same, for valid pixels at or above 2,000 m.
* `transition\_elev\_m`: the lowest 100 m band above which the band-mean HH change stays at or below −0.5 dB in every band with at least 200 pixels (at least 3 bands). It is null when there is no sustained decrease, so a transition is never reported from noise.

## SNOTEL comparison

* SNOTEL daily SWE and snow depth are start-of-day (midnight) readings. For a pass on day D, `snotel\_vs\_nisar.csv` gives the readings dated D and D+1, which bracket the pass, plus that day's mean air temperature in °C.
* Radar values at a station are the mean of a 3 × 3 pixel window (120 m; `snotel\_window\_pixels` in the config). A station is a point, often in a forest opening, so the window can include terrain and canopy the station does not represent.
* The script reports which stations returned 2-inch soil moisture. The four Gallatin stations returned none, so they cannot validate soil moisture.

## Assumptions and known limitations

* Rc weighting and the −2 dB threshold come from Sentinel-1 C-band work and are not validated for NISAR L-band HH/HV.
* The decrease class is not a wet-snow product. Dry snow is nearly transparent at L-band, and frozen soil lowers backscatter too.
* The layover/shadow screening is approximate: active layover/shadow per pixel only.
* Cross-track comparisons mix different footprints and reference dates (each track has its own snow-free reference), so the percentages are not strictly comparable between tracks.
* The soil moisture module is a prototype. Its synthetic test was designed around the method's own assumption (HV responds mainly to vegetation), so it shows the code works, not that the method works on real data.

## Tests (no real data needed)

```bash
python tests/test\_units.py            # weighting, fallback, block mean, geometry, layover, transition elevation
python tests/test\_soil\_moisture.py    # disaggregation prototype on synthetic data
python tests/make\_synthetic\_gcov.py /tmp/synth
python scripts/run\_all.py --local /tmp/synth --dem /tmp/synth/synthetic\_dem.tif --no-snotel
```

The synthetic files mimic the GCOV HDF5 layout, including the radar-geometry cube, and contain known change zones. They test the code only; outputs from them are not results.

