import numpy as np
import csv
from score_function import compute_score_function


def newton_raphson_beta(
    failure_times,
    censored_times,
    beta_init=1.0,
    tol=1e-6,
    max_iter=50,
    h=1e-5
):
    """
    Solves f(beta) = 0 via Newton-Raphson using a NUMERICAL derivative
    (central difference), rather than a hand-derived f'(beta).

    Returns the converged beta, iteration count, and convergence history.
    """
    beta = beta_init
    history = []

    for i in range(max_iter):
        f_beta, _ = compute_score_function(beta, failure_times, censored_times)

        # Numerical derivative via central difference
        f_plus, _ = compute_score_function(beta + h, failure_times, censored_times)
        f_minus, _ = compute_score_function(beta - h, failure_times, censored_times)
        f_prime = (f_plus - f_minus) / (2 * h)

        beta_new = beta - f_beta / f_prime

        history.append({"iteration": i, "beta": beta, "f_beta": f_beta})

        if abs(beta_new - beta) < tol:
            beta = beta_new
            history.append({"iteration": i + 1, "beta": beta, "f_beta": None})
            return beta, i + 1, history

        beta = beta_new

        # Guard against beta going negative or non-physical during iteration
        if beta <= 0:
            raise ValueError(f"Newton-Raphson diverged: beta went non-positive at iteration {i}")

    raise RuntimeError(f"Newton-Raphson did not converge within {max_iter} iterations")


def compute_eta(beta, failure_times, censored_times):
    """
    Closed-form eta given converged beta:
        eta(beta) = ( (1/n_f) * sum(x_i^beta over ALL obs) )^(1/beta)
    """
    all_times = np.concatenate([failure_times, censored_times])
    n_f = len(failure_times)
    S1 = np.sum(all_times ** beta)
    eta = (S1 / n_f) ** (1.0 / beta)
    return eta


if __name__ == "__main__":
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

    beta_hat, n_iter, history = newton_raphson_beta(failure_times, censored_times)
    eta_hat = compute_eta(beta_hat, failure_times, censored_times)

    print(f"Converged beta: {beta_hat:.4f}")
    print(f"Converged eta:  {eta_hat:.4f}")
    print(f"Iterations:     {n_iter}")
    print()
    print("True beta: 2.0   True eta: 800.0")