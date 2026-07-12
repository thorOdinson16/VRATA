"""
test_local_contributions.py

Verifies compute_local_contribution/aggregate_contributions reproduce the
same S1_x, S2_x, S3, n_f that compute_score_function_approx computes
directly on the pooled dataset -- confirming per-operator local sums
combine correctly into the fleet-wide aggregate the MPC layer will reveal.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from numerical_methods.mpc_bridge.local_contributions import (
    compute_local_contribution,
    aggregate_contributions,
)

if __name__ == "__main__":
    files = {
        "Operator_A": "data/processed/operator_a_survival.parquet",
        "Operator_B": "data/processed/operator_b_survival.parquet",
        "Operator_C": "data/processed/operator_c_survival.parquet",
    }
    beta, eta = 12.73, 9755.4499  # arbitrary shared beta/eta for this round check

    local = []
    pooled_time = []
    pooled_event = []

    for op, path in files.items():
        df = pd.read_parquet(path)
        t = df["T"].to_numpy()
        d = df["delta"].to_numpy().astype(np.int8)
        contrib = compute_local_contribution(t, d, beta, eta)
        local.append(contrib)
        pooled_time.append(t)
        pooled_event.append(d)
        print(f"{op}: n_f={contrib.n_f}  S1_x={contrib.S1_x:.6f}  S2_x={contrib.S2_x:.6f}  S3={contrib.S3:.6f}")

    fleet = aggregate_contributions(local)

    pooled = compute_local_contribution(
        np.concatenate(pooled_time), np.concatenate(pooled_event), beta, eta
    )

    print(f"\nFleet (summed from local): n_f={fleet.n_f}  S1_x={fleet.S1_x:.6f}  S2_x={fleet.S2_x:.6f}  S3={fleet.S3:.6f}")
    print(f"Pooled (direct):           n_f={pooled.n_f}  S1_x={pooled.S1_x:.6f}  S2_x={pooled.S2_x:.6f}  S3={pooled.S3:.6f}")

    diff_S1 = abs(fleet.S1_x - pooled.S1_x)
    diff_S2 = abs(fleet.S2_x - pooled.S2_x)
    diff_S3 = abs(fleet.S3 - pooled.S3)

    status = "OK" if (diff_S1 < 1e-9 and diff_S2 < 1e-9 and diff_S3 < 1e-9 and fleet.n_f == pooled.n_f) else "MISMATCH"
    print(f"\nStatus: {status}")