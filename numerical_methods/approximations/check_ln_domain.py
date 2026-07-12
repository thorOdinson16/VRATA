"""
check_ln_domain.py

Determines the actual range of x = t/eta seen across real operator data,
at realistic beta/eta values. This range is the domain the ln(x)
approximation (Step 3) must cover accurately — no point approximating
ln over a domain wider than what ever occurs in practice.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OPERATOR_FILES = [
    "data/processed/operator_a_survival.parquet",
    "data/processed/operator_b_survival.parquet",
    "data/processed/operator_c_survival.parquet",
]

if __name__ == "__main__":
    all_ratios = []

    for path in OPERATOR_FILES:
        df = pd.read_parquet(path)
        t = df["T"].to_numpy()
        # Use the converged eta values already in ground_truth_manifest.json
        # as realistic eta estimates (~9600-9850 per your manifest)
        for eta_guess in [9600.0, 9750.0, 9850.0]:
            ratios = t / eta_guess
            all_ratios.append(ratios)
        print(f"{path}: n={len(t)}  t range=[{t.min():.1f}, {t.max():.1f}]")

    all_ratios = np.concatenate(all_ratios)
    print(f"\nx = t/eta range across all operators, all eta guesses:")
    print(f"  min: {all_ratios.min():.6f}")
    print(f"  max: {all_ratios.max():.6f}")