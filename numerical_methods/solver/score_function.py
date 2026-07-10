import numpy as np

def compute_score_function(beta, failure_times, censored_times):
    """
    Computes f(beta), the censored-Weibull MLE score equation (profiled over eta):

        f(beta) = n_f/beta + S3 - n_f * (S2 / S1)

    where:
        S1  = sum of x_i^beta over ALL observations (failures + censored)
        S2  = sum of x_i^beta * ln(x_i) over ALL observations
        S3  = sum of ln(x_i) over FAILURES ONLY
        n_f = number of failures

    Root of f(beta) = 0 gives the MLE for beta.
    """
    all_times = np.concatenate([failure_times, censored_times])
    n_f = len(failure_times)

    S1 = np.sum(all_times ** beta)
    S2 = np.sum((all_times ** beta) * np.log(all_times))
    S3 = np.sum(np.log(failure_times))

    f_beta = (n_f / beta) + S3 - n_f * (S2 / S1)

    return f_beta, {"S1": S1, "S2": S2, "S3": S3, "n_f": n_f}


if __name__ == "__main__":
    import csv

    failure_times = []
    censored_times = []

    with open("numerical_methods/exploration/synthetic_operator_data.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = float(row["time_to_event_hours"])
            if int(row["event_observed"]) == 1:
                failure_times.append(t)
            else:
                censored_times.append(t)

    failure_times = np.array(failure_times)
    censored_times = np.array(censored_times)

    for test_beta in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        f_val, sums = compute_score_function(test_beta, failure_times, censored_times)
        print(f"beta={test_beta:.2f}  f(beta)={f_val:.5f}")