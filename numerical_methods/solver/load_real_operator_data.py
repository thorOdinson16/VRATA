import pandas as pd
import numpy as np

def load_operator_survival_data(parquet_path):
    """
    Load real survival dataset for one operator.
    Columns: T (time_to_event_hours), delta (1=failure, 0=censored)
    """
    df = pd.read_parquet(parquet_path)

    failure_times = df.loc[df["delta"] == 1, "T"].to_numpy()
    censored_times = df.loc[df["delta"] == 0, "T"].to_numpy()

    return failure_times, censored_times

if __name__ == "__main__":
    failure_times, censored_times = load_operator_survival_data(
        "data/processed/operator_a_survival.parquet"
    )

    print(f"Operator A: {len(failure_times)} failures, {len(censored_times)} censored")
    print(f"Failure times range: [{failure_times.min():.1f}, {failure_times.max():.1f}]")
    print(f"Censored times range: [{censored_times.min():.1f}, {censored_times.max():.1f}]")