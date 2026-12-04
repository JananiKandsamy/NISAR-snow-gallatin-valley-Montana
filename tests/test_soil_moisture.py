"""Synthetic check of the SMAP-NISAR disaggregation (Task 4 prototype). Run: python tests/test_soil_moisture.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nisar_snow.soil_moisture import block_reduce, disaggregate, estimate_beta_gamma, score  # noqa: E402

rng = np.random.default_rng(1)
k, ny, nx, T = 90, 270, 270, 10          # 100 m pixels, 9 km SMAP cells (3 x 3 cells)
pattern = rng.normal(0, 0.04, (ny, nx))  # persistent fine-scale wetness pattern (terrain/soil)
veg = rng.normal(0, 1.5, (ny, nx))       # static vegetation heterogeneity (dB), seen by both channels
true_beta = 0.03                         # m3/m3 per dB
theta_true, spp, spq = [], [], []
for t in range(T):
    base = 0.15 + 0.15 * rng.random()    # spring wetting/drying
    th = np.clip(base + pattern + rng.normal(0, 0.01, (ny, nx)), 0.02, 0.6)
    growth = 0.3 * t                      # spring green-up (dB)
    v = veg + growth
    s_pp = -14 + (th - 0.15) / true_beta + 0.5 * v + rng.normal(0, 0.4, th.shape)
    s_pq = -21 + 1.0 * v + 0.1 * (th - 0.15) / true_beta + rng.normal(0, 0.4, th.shape)
    theta_true.append(th); spp.append(s_pp); spq.append(s_pq)

theta_c = np.stack([block_reduce(t, k) for t in theta_true])
spp_c = np.stack([block_reduce(s, k) for s in spp])
spq_c = np.stack([block_reduce(s, k) for s in spq])
beta, gamma = estimate_beta_gamma(theta_c, spp_c, spq_c)
print("estimated beta (true 0.03):", np.round(np.nanmean(beta), 4))

t = T - 1
est = disaggregate(theta_c[t], spp[t], spq[t], beta, gamma, k)
coarse_only = np.kron(theta_c[t], np.ones((k, k)))
print("coarse SMAP only :", {k_: round(v, 3) for k_, v in score(theta_true[t].ravel(), coarse_only.ravel()).items()})
print("disaggregated    :", {k_: round(v, 3) for k_, v in score(theta_true[t].ravel(), est.ravel()).items()})
