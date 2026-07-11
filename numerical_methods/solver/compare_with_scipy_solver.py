import sys
from pathlib import Path

# Make reliability_estimation importable
vrata_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(vrata_root))

import pandas as pd
import numpy as np
from reliability_estimation.estimation.models import SurvivalDataset
from reliability_estimation.estimation.scipy_solver import SciPySolver

def load_as_survival_dataset(parquet_path, operator_id="Operator_A"):
    """Load the Reliability Estimation module's parquet into their own SurvivalDataset object."""
    df = pd.read_parquet(parquet_path)

    return SurvivalDataset(
        name=operator_id,
        operator_id=operator_id,
        component="pooled",
        time=df["T"].to_numpy(),
        event=df["delta"].to_numpy(),
        metadata={"source": str(parquet_path)},
    )

if __name__ == "__main__":
    dataset = load_as_survival_dataset(
        "data/processed/operator_a_survival.parquet"
    )

    print(f"Dataset: n={dataset.n}, r={dataset.r} failures")
    print(f"Censoring fraction: {dataset.censoring_fraction:.1%}")
    print()

    solver = SciPySolver(dataset)
    result = solver.fit()

    print(f"Reliability Estimation Module's SciPy solver -> beta: {result.estimate.beta:.4f}   eta: {result.estimate.eta:.4f}")
    print(f"Converged: {result.optimization.converged}")
    print(f"Iterations: {result.optimization.iterations}")
    print(f"Log-likelihood: {result.log_likelihood:.4f}")
    print()