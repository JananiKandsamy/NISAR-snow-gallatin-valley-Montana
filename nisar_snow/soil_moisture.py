"""Prototype for Task 4: spring soil moisture at 30-100 m from NISAR + SMAP + ancillary data.

Two components:
1. Physically based disaggregation of SMAP 9 km soil moisture with NISAR backscatter
   (SMAP active-passive / SMAP-Sentinel-1 baseline algorithm, Das et al. 2014, 2019):
       theta_f = theta_C + beta_C * {[s_pp_f - s_pp_C] + Gamma_C * [s_pq_C - s_pq_f]}
   beta_C (m3/m3/dB) and Gamma_C (dB/dB) are estimated per coarse cell from the time
   series of SMAP soil moisture and aggregated NISAR backscatter.
2. A machine-learning residual correction (random forest) using terrain, soil, vegetation
   and snowmelt-timing predictors, trained/validated against in situ stations with
   leave-one-station-out cross validation.
Snow-covered or frozen pixel-dates are excluded before either step.

Status: prototype. The equations are a proposed adaptation of the SMAP active-passive
algorithm to NISAR; they have only been run on synthetic data (tests/test_soil_moisture.py),
whose design follows the method's own assumption that HV responds mainly to vegetation.
That test checks the code, not the method's skill on real data. Expected signs: beta > 0
(wetter soil -> stronger HH); Gamma > 0 (HH and HV co-vary with vegetation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def block_reduce(a, k):
    """Mean of all valid pixels in each k x k block (every valid pixel weighted equally).
    Blocks with no valid pixel are NaN."""
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    b = a[:h, :w].reshape(h // k, k, w // k, k)
    valid = np.isfinite(b)
    total = np.where(valid, b, 0).sum(axis=(1, 3))
    count = valid.sum(axis=(1, 3))
    return np.divide(total, count, out=np.full(total.shape, np.nan, dtype="float32"),
                     where=count > 0).astype("float32")


def block_expand(c, k, shape):
    out = np.full(shape, np.nan, dtype="float32")
    e = np.kron(c, np.ones((k, k), dtype="float32"))
    out[:e.shape[0], :e.shape[1]] = e
    return out


def estimate_beta_gamma(theta_c_ts, spp_c_ts, spq_c_ts, min_obs=4):
    """Per-coarse-cell regression slopes across time.
    theta_c_ts, spp_c_ts, spq_c_ts: arrays (t, ny, nx). Backscatter in dB."""
    t, ny, nx = theta_c_ts.shape
    beta = np.full((ny, nx), np.nan, dtype="float32")
    gamma = np.full((ny, nx), np.nan, dtype="float32")
    for i in range(ny):
        for j in range(nx):
            th, pp, pq = theta_c_ts[:, i, j], spp_c_ts[:, i, j], spq_c_ts[:, i, j]
            ok = np.isfinite(th) & np.isfinite(pp) & np.isfinite(pq)
            if ok.sum() < min_obs or np.ptp(pp[ok]) < 0.5:
                continue
            beta[i, j] = np.polyfit(pp[ok], th[ok], 1)[0]
            gamma[i, j] = np.polyfit(pq[ok], pp[ok], 1)[0]
    return beta, gamma


def disaggregate(theta_c, spp_f, spq_f, beta, gamma, k, exclude=None, bounds=(0.02, 0.60)):
    """Fine-scale soil moisture for one date. theta_c, beta, gamma on coarse grid; spp_f/spq_f (dB) fine."""
    spp_c = block_reduce(spp_f, k)
    spq_c = block_reduce(spq_f, k)
    E = lambda c: block_expand(c, k, spp_f.shape)
    theta_f = E(theta_c) + E(beta) * ((spp_f - E(spp_c)) + E(gamma) * (E(spq_c) - spq_f))
    theta_f = np.clip(theta_f, *bounds)
    if exclude is not None:
        theta_f[exclude] = np.nan
    return theta_f.astype("float32")


def rf_residual_model(df: pd.DataFrame, features, target="theta_insitu", base="theta_disagg",
                      station_col="station", n_estimators=400, seed=0):
    """Random forest on the residual (in situ - disaggregated) with leave-one-station-out CV.
    Returns fitted model and CV metrics."""
    from sklearn.ensemble import RandomForestRegressor

    d = df.dropna(subset=list(features) + [target, base]).copy()
    d["resid"] = d[target] - d[base]
    preds = pd.Series(np.nan, index=d.index)
    for st in d[station_col].unique():
        tr, te = d[station_col] != st, d[station_col] == st
        m = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=5, random_state=seed)
        m.fit(d.loc[tr, features], d.loc[tr, "resid"])
        preds[te] = d.loc[te, base] + m.predict(d.loc[te, features])
    metrics = {"baseline": score(d[target], d[base]), "rf_corrected": score(d[target], preds)}
    model = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=5, random_state=seed)
    model.fit(d[features], d["resid"])
    return model, metrics


def score(obs, est):
    obs, est = np.asarray(obs, float), np.asarray(est, float)
    ok = np.isfinite(obs) & np.isfinite(est)
    e = est[ok] - obs[ok]
    return {"n": int(ok.sum()), "bias": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "ubrmse": float(np.sqrt(((e - e.mean()) ** 2).mean())),
            "r": float(np.corrcoef(obs[ok], est[ok])[0, 1]) if ok.sum() > 2 else np.nan}
