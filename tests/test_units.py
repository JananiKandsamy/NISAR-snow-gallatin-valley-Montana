"""Unit checks for the calculations questioned in review. Run: python tests/test_units.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nisar_snow.snow import (combined_ratio, layover_shadow_from_los, local_incidence_from_los,  # noqa: E402
                             nagler_weight, transition_elevation)
from nisar_snow.soil_moisture import block_reduce  # noqa: E402
from nisar_snow.preprocess import surface_normal  # noqa: E402

nan = np.nan
ok = True


def check(name, got, want, tol=1e-6):
    global ok
    good = np.allclose(np.asarray(got, float), np.asarray(want, float), atol=tol, equal_nan=True)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {name}: got {np.round(np.asarray(got, float), 3)}, want {want}")


# Nagler et al. (2016) weights: W = 1 below 20 deg, 0.5 above 45 deg, 0.75 at 32.5 deg
check("Nagler weight", nagler_weight(np.array([10, 20, 32.5, 45, 60.0])), [1, 1, 0.75, 0.5, 0.5])
# Polarization fallback: both, HH missing, HV missing, both missing (W = 0.5 at 50 deg)
check("combined ratio fallback",
      combined_ratio(np.array([-3, nan, -3, nan]), np.array([-1, -1, nan, nan]), np.full(4, 50.0)),
      [-2, -1, -3, nan])
# Block mean weights every valid pixel equally
check("block mean [[1,nan],[3,5]]", block_reduce(np.array([[1, nan], [3, 5.0]]), 2), [[3.0]])
check("block mean all-NaN block", block_reduce(np.full((2, 2), nan), 2), [[nan]])
# Local incidence on flat ground equals the radar incidence
inc = 40.0
los = (np.sin(np.radians(inc)), 0.0, np.cos(np.radians(inc)))   # sensor to the east
flat = np.zeros((5, 5))
n = surface_normal(flat, 40.0)
check("flat-ground local incidence", local_incidence_from_los(*n, *[np.full((5, 5), v) for v in los])[2, 2], inc)
# Slope facing the sensor (east-facing, ground falls toward east) more steeply than incidence -> layover
x = np.arange(9) * 40.0
facing = np.tile(-np.tan(np.radians(50)) * x, (9, 1))   # 50 deg slope falling to the east
check("layover on 50 deg slope facing sensor",
      layover_shadow_from_los(facing, 40.0, np.full((9, 9), 40.0), np.full((9, 9), los[0]),
                              np.zeros((9, 9)))[4, 4], True)
gentle = np.tile(-np.tan(np.radians(10)) * x, (9, 1))
check("no layover on 10 deg slope",
      layover_shadow_from_los(gentle, 40.0, np.full((9, 9), 40.0), np.full((9, 9), los[0]),
                              np.zeros((9, 9)))[4, 4], False)
# Transition elevation needs a sustained drop of at least 0.5 dB, not noise
bands = pd.DataFrame({"elev_mid": np.arange(1550, 3050, 100.0), "elev_lo": np.arange(1500, 3000, 100.0),
                      "n": 500, "dHHHH_mean": [1, 1, .5, .2, -.1, -.6, -.8, -1, -1.2, -1, -.9, -.7, -.6, -.6, -.7]})
check("transition elevation", transition_elevation(bands, "dHHHH"), 2000.0)
noisy = bands.assign(dHHHH_mean=[.1, -.1, .2, -.2, .1, -.1, .2, -.1, .1, -.2, .1, -.1, .2, -.1, -.3])
check("no transition from noise", transition_elevation(noisy, "dHHHH") is None, True)
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
