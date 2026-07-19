"""
orchestration_evaluation/results/run_all.py

Phase 5: run every estimation method (real MPC, plaintext-stub loop,
and all 4 baselines) and produce a single comparison table -- runtime,
iterations, accuracy vs the true fleet-wide MLE.

Ground truth: an independently-computed centralized MLE over all 3
operators pooled (see driver.py's docstring for how this was derived):
    beta = 16.011445, eta = 9771.684924

Writes orchestration_evaluation/results/comparison.csv and prints a
summary table.

NOTE: driver_mpc.py requires a built MP-SPDZ install. If that's not
available in the environment this runs in, its row will show FAILED
rather than crashing the whole comparison.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

TRUE_BETA = 16.011445
TRUE_ETA = 9771.684924

RESULTS_DIR = Path(__file__).resolve().parent
RESULTS_CSV = RESULTS_DIR / "comparison.csv"


def pct_error(value: float, true_value: float) -> float:
    return 100.0 * abs(value - true_value) / true_value


def run_all() -> list[dict]:
    rows = []

    # --- Fleet MLE, plaintext stub aggregator ---
    print("=== driver.py (plaintext stub aggregation) ===")
    try:
        from orchestration_evaluation import driver

        t0 = time.time()
        beta, eta, n_iter = driver.run(verbose=False)
        elapsed = time.time() - t0
        rows.append({
            "method": "Fleet MLE (plaintext stub)",
            "beta": beta,
            "eta": eta,
            "beta_pct_error": pct_error(beta, TRUE_BETA),
            "eta_pct_error": pct_error(eta, TRUE_ETA),
            "n_iter": n_iter,
            "elapsed_seconds": round(elapsed, 4),
            "mpc_calls": "",
            "total_data_sent_mb": "",
            "status": "OK",
        })
        print(f"  beta={beta:.6f} eta={eta:.6f} ({n_iter} iters, {elapsed:.4f}s)")
    except Exception as e:
        rows.append({"method": "Fleet MLE (plaintext stub)", "status": f"FAILED: {e}"})
        print(f"  FAILED: {e}")

    # --- Fleet MLE, real MPC aggregator ---
    print("=== driver_mpc.py (real MP-SPDZ aggregation) ===")
    try:
        from orchestration_evaluation import driver_mpc

        result = driver_mpc.run(verbose=False)
        rows.append({
            "method": "Fleet MLE (real MPC)",
            "beta": result["beta"],
            "eta": result["eta"],
            "beta_pct_error": pct_error(result["beta"], TRUE_BETA),
            "eta_pct_error": pct_error(result["eta"], TRUE_ETA),
            "n_iter": result["n_iter"],
            "elapsed_seconds": round(result["elapsed_seconds"], 4),
            "mpc_calls": result["mpc_calls"],
            "total_data_sent_mb": round(result["total_data_sent_mb"], 4),
            "status": "OK",
        })
        print(
            f"  beta={result['beta']:.6f} eta={result['eta']:.6f} "
            f"({result['n_iter']} iters, {result['elapsed_seconds']:.4f}s, "
            f"{result['mpc_calls']} MPC calls, {result['total_data_sent_mb']:.4f} MB)"
        )
    except Exception as e:
        rows.append({"method": "Fleet MLE (real MPC)", "status": f"FAILED: {e}"})
        print(f"  FAILED: {e}  (MP-SPDZ not installed/built? see driver_mpc.py docstring)")

    # --- Fleet MLE, real MPC aggregator, network-isolated Docker deployment ---
    print("=== driver_mpc_docker.py (real MP-SPDZ, 3 isolated containers) ===")
    try:
        from orchestration_evaluation import driver_mpc_docker

        result = driver_mpc_docker.run(verbose=False)
        rows.append({
            "method": "Fleet MLE (real MPC, Docker-isolated)",
            "beta": result["beta"],
            "eta": result["eta"],
            "beta_pct_error": pct_error(result["beta"], TRUE_BETA),
            "eta_pct_error": pct_error(result["eta"], TRUE_ETA),
            "n_iter": result["n_iter"],
            "elapsed_seconds": round(result["elapsed_seconds"], 4),
            "mpc_calls": result["mpc_calls"],
            "total_data_sent_mb": round(result["total_data_sent_mb"], 4),
            "status": "OK",
        })
        print(
            f"  beta={result['beta']:.6f} eta={result['eta']:.6f} "
            f"({result['n_iter']} iters, {result['elapsed_seconds']:.4f}s, "
            f"{result['mpc_calls']} MPC calls, {result['total_data_sent_mb']:.4f} MB)"
        )
    except Exception as e:
        rows.append({"method": "Fleet MLE (real MPC, Docker-isolated)", "status": f"FAILED: {e}"})
        print(f"  FAILED: {e}  (Docker not available/built? see driver_mpc_docker.py docstring)")

    # --- Baseline 1: local-only ---
    print("=== Baseline: local-only ===")
    try:
        from orchestration_evaluation.baselines import local_only

        t0 = time.time()
        local_results = local_only.run(verbose=False)
        elapsed = time.time() - t0
        for name, (beta, eta, converged) in local_results.items():
            rows.append({
                "method": f"Local-only (Operator_{name.upper()})",
                "beta": beta,
                "eta": eta,
                "beta_pct_error": pct_error(beta, TRUE_BETA),
                "eta_pct_error": pct_error(eta, TRUE_ETA),
                "n_iter": "",
                "elapsed_seconds": round(elapsed, 4),
                "mpc_calls": "",
                "total_data_sent_mb": "",
                "status": "OK" if converged else "DID NOT CONVERGE",
            })
        print(f"  done ({elapsed:.4f}s)")
    except Exception as e:
        rows.append({"method": "Local-only", "status": f"FAILED: {e}"})
        print(f"  FAILED: {e}")

    # --- Baseline 2: federated averaging ---
    print("=== Baseline: federated averaging ===")
    try:
        from orchestration_evaluation.baselines import federated_avg

        t0 = time.time()
        beta, eta = federated_avg.run(verbose=False)
        elapsed = time.time() - t0
        rows.append({
            "method": "Federated averaging",
            "beta": beta,
            "eta": eta,
            "beta_pct_error": pct_error(beta, TRUE_BETA),
            "eta_pct_error": pct_error(eta, TRUE_ETA),
            "n_iter": "",
            "elapsed_seconds": round(elapsed, 4),
            "mpc_calls": "",
            "total_data_sent_mb": "",
            "status": "OK",
        })
        print(f"  beta={beta:.6f} eta={eta:.6f} ({elapsed:.4f}s)")
    except Exception as e:
        rows.append({"method": "Federated averaging", "status": f"FAILED: {e}"})
        print(f"  FAILED: {e}")

    # --- Baseline 3: DP-based (sweep of sigma) ---
    print("=== Baseline: DP-based (sigma sweep) ===")
    try:
        from orchestration_evaluation.baselines import dp_estimation

        for sigma in [0.0, 0.1, 0.5, 1.0, 2.0]:
            t0 = time.time()
            beta, eta, n_iter = dp_estimation.run(sigma=sigma, verbose=False)
            elapsed = time.time() - t0
            rows.append({
                "method": f"DP-based (sigma={sigma})",
                "beta": beta,
                "eta": eta,
                "beta_pct_error": pct_error(beta, TRUE_BETA),
                "eta_pct_error": pct_error(eta, TRUE_ETA),
                "n_iter": n_iter,
                "elapsed_seconds": round(elapsed, 4),
                "mpc_calls": "",
                "total_data_sent_mb": "",
                "status": "OK",
            })
            print(f"  sigma={sigma}: beta={beta:.6f} eta={eta:.6f} ({n_iter} iters)")
    except Exception as e:
        rows.append({"method": "DP-based", "status": f"FAILED: {e}"})
        print(f"  FAILED: {e}")

    # --- Baseline 4: method of moments ---
    print("=== Baseline: method of moments ===")
    try:
        from orchestration_evaluation.baselines import method_of_moments

        t0 = time.time()
        beta, eta = method_of_moments.run(verbose=False)
        elapsed = time.time() - t0
        rows.append({
            "method": "Method of moments (naive)",
            "beta": beta,
            "eta": eta,
            "beta_pct_error": pct_error(beta, TRUE_BETA),
            "eta_pct_error": pct_error(eta, TRUE_ETA),
            "n_iter": "",
            "elapsed_seconds": round(elapsed, 4),
            "mpc_calls": "",
            "total_data_sent_mb": "",
            "status": "OK",
        })
        print(f"  beta={beta:.6f} eta={eta:.6f} ({elapsed:.4f}s)")
    except Exception as e:
        rows.append({"method": "Method of moments", "status": f"FAILED: {e}"})
        print(f"  FAILED: {e}")

    return rows


def write_csv(rows: list[dict]) -> None:
    fieldnames = [
        "method", "beta", "eta", "beta_pct_error", "eta_pct_error",
        "n_iter", "elapsed_seconds", "mpc_calls", "total_data_sent_mb", "status",
    ]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with RESULTS_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def print_summary(rows: list[dict]) -> None:
    print()
    print("=" * 90)
    print(f"{'Method':<35} {'beta':>10} {'eta':>10} {'beta err%':>10} {'time(s)':>9}")
    print("=" * 90)
    for row in rows:
        if row.get("status", "").startswith("FAILED"):
            print(f"{row['method']:<35} {'FAILED':>10}")
            continue
        beta = row.get("beta", "")
        eta = row.get("eta", "")
        beta_err = row.get("beta_pct_error", "")
        elapsed = row.get("elapsed_seconds", "")
        beta_s = f"{beta:.4f}" if isinstance(beta, float) else str(beta)
        eta_s = f"{eta:.2f}" if isinstance(eta, float) else str(eta)
        err_s = f"{beta_err:.4f}" if isinstance(beta_err, float) else str(beta_err)
        time_s = f"{elapsed:.4f}" if isinstance(elapsed, float) else str(elapsed)
        print(f"{row['method']:<35} {beta_s:>10} {eta_s:>10} {err_s:>10} {time_s:>9}")
    print("=" * 90)
    print(f"(ground truth: beta={TRUE_BETA} eta={TRUE_ETA})")
    print(f"Results written to {RESULTS_CSV}")


if __name__ == "__main__":
    rows = run_all()
    write_csv(rows)
    print_summary(rows)