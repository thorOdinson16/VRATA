import numpy as np
import csv

def generate_synthetic_operator_data(
    n_failures=30,
    n_censored=20,
    true_beta=2.0,
    true_eta=800.0,
    censoring_horizon=1500.0,
    min_censoring_time=500.0,
    seed=42
):
    """
    Generates fake failure + censored time-to-failure data from a known
    Weibull(true_beta, true_eta) distribution, for validating the
    Newton-Raphson censored-MLE solver against a known ground truth.

    Censored units get VARIED censoring times (each turbine has been
    running for a different amount of time when observed), rather than
    all sharing one fixed horizon -- more realistic than a single cutoff.
    """
    rng = np.random.default_rng(seed)

    raw_lifetimes = true_eta * rng.weibull(true_beta, size=n_failures + n_censored)
    raw_lifetimes = np.sort(raw_lifetimes)

    failure_times = raw_lifetimes[:n_failures]

    # Each censored unit has a different "observed up to" time --
    # simulates turbines at different points in their operating life,
    # all still running (no failure) as of that time.
    censored_times = rng.uniform(min_censoring_time, censoring_horizon, n_censored)
    censored_times = np.sort(censored_times)

    return {
        "failure_times": failure_times,
        "censored_times": censored_times,
        "true_beta": true_beta,
        "true_eta": true_eta,
    }


def write_to_csv(data, filepath="numerical_methods/exploration/synthetic_operator_data.csv"):
    """
    Writes failure + censored times to a CSV with columns:
        time_to_event_hours, event_observed
    event_observed = 1 for observed failures, 0 for censored (still running)
    Matches the canonical schema in shared/schemas/operator_dataset_schema.md
    """
    with open(filepath, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_to_event_hours", "event_observed"])

        for t in data["failure_times"]:
            writer.writerow([round(t, 3), 1])

        for t in data["censored_times"]:
            writer.writerow([round(t, 3), 0])

    print(f"Wrote {len(data['failure_times']) + len(data['censored_times'])} rows to {filepath}")


if __name__ == "__main__":
    data = generate_synthetic_operator_data()
    write_to_csv(data, "numerical_methods/exploration/synthetic_operator_data.csv")

    print("True beta:", data["true_beta"], " True eta:", data["true_eta"])
    print("n_failures:", len(data["failure_times"]), " n_censored:", len(data["censored_times"]))