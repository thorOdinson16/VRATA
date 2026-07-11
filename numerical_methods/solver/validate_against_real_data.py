import numpy as np
from load_real_operator_data import load_operator_survival_data
from newton_raphson_solver import newton_raphson_beta, compute_eta

failure_times, censored_times = load_operator_survival_data(
    "data/processed/operator_a_survival.parquet"
)

beta_hat, n_iter, history = newton_raphson_beta(failure_times, censored_times)
eta_hat = compute_eta(beta_hat, failure_times, censored_times)

print(f"Implemented solver  -> beta: {beta_hat:.4f}   eta: {eta_hat:.4f}")
print(f"Iterations: {n_iter}")
print()