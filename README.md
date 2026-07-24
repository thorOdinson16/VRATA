# VRATA

**V**eiled **R**eliability **A**ggregation via **T**rustless **A**nalytics

Privacy-preserving federated Weibull reliability estimation for wind turbine fleets using malicious-secure multi-party computation (MPC).

---

## Overview

Multiple independent wind farm operators need to estimate fleet-wide Weibull distribution parameters (shape β, scale η) for reliability analysis, but cannot share proprietary failure and maintenance records. VRATA solves this by:

1. Computing four sufficient statistics locally at each operator (raw data never leaves)
2. Secret-sharing those statistics via the **MASCOT** malicious-secure protocol in **MP-SPDZ**
3. Aggregating across all operators and performing Newton-Raphson iteration on the censored-Weibull MLE score equation

**Key result:** The MPC estimate matches the centralized ground truth to within **0.0022% on β and 0.00001% on η**, outperforming four lower-cost alternatives (local-only, federated averaging, differential privacy, method of moments) by roughly two orders of magnitude.

---

## Table of Contents

- [Architecture](#architecture)
- [Directory Structure](#directory-structure)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [Baselines & Results](#baselines--results)
- [Testing](#testing)
- [Deployment Modes](#deployment-modes)
- [Publication](#publication)
- [Citation](#citation)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                 ORCHESTRATION & EVALUATION                       │
│  driver.py / driver_mpc.py / baselines / results                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────┐   ┌──────────────────┐   ┌─────────────┐  │
│  │ RELIABILITY EST. │   │ NUMERICAL METHODS │   │ MPC INFRA   │  │
│  │                  │   │                   │   │             │  │
│  │ • Data loading   │   │ • Score function  │   │ • Bridge    │  │
│  │ • Canonical form │   │ • Newton-Raphson  │   │ • Protocols │  │
│  │ • Partitioning   │   │ • Approximations  │   │ • Config    │  │
│  │ • MLE pipeline   │   │ • Contributions   │   │             │  │
│  └──────────────────┘   └──────────────────┘   └─────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow

```
Raw CARE Dataset
      │
      ▼
care_loader.py ──► validate, canonicalize
      │
      ▼
prepare_survival_dataset.py
      │
      ▼
partition_operators.py ──► K=3 operator partitions
      │
      ▼
┌─────────────────────────────────────────┐
│   Per Newton Iteration:                 │
│                                         │
│   load_operator_data()                  │
│        │                                │
│        ▼                                │
│   compute_local_contribution() per op   │
│   (n_f, S1_x, S2_x, S3)               │
│        │                                │
│        ▼                                │
│   MPCSerializer ──► write input files   │
│        │                                │
│        ▼                                │
│   MPCRunner ──► compile & run MASCOT    │
│        │                                │
│        ▼                                │
│   parse_output() ──► aggregated stats   │
│        │                                │
│        ▼                                │
│   score() ──► f(β)                     │
│        │                                │
│        ▼                                │
│   newton_step() ──► (β, η)ₖ₊₁          │
│        │                                │
│        ▼                                │
│   repeat until convergence              │
└─────────────────────────────────────────┘
```

### Security Model

- **MASCOT** protocol: malicious security, active-adversary protection, authenticated secret sharing
- Only aggregated sufficient statistics are ever revealed — raw failure/censoring records never leave the operator
- 3-party computation; dishonest participants cannot manipulate results without detection

---

## Directory Structure

```
vrata/
├── data/
│   ├── raw/                              # Raw CARE dataset (gitignored)
│   └── processed/                        # Partitioned parquet files, metadata, reports
│
├── docs/                                 # Supplementary documentation
│
├── mpc_infrastructure/                   # MPC layer — interface to MP-SPDZ
│   ├── bridge/                           #   aggregator.py, runner.py, serializer.py
│   ├── config/                           #   settings.py, mpc_coeffs.json
│   ├── protocols/                        #   secure_aggregation.mpc (MASCOT DSL)
│   └── scripts/                          #   export_mpc_coeffs.py
│
├── numerical_methods/                    # Score function, Newton-Raphson, approximations
│   ├── solver/                           #   newton_raphson_solver.py, score_function.py
│   ├── approximations/                   #   ln_approx.py, exp_approx.py, x_pow_beta_approx.py
│   ├── mpc_bridge/                       #   local_contributions.py, score_function_approx.py
│   └── exploration/                      #   synthetic_data_generator.py
│
├── orchestration_evaluation/             # Iteration loop, baselines, results
│   ├── driver.py                         #   Plaintext Newton-Raphson benchmark
│   ├── driver_mpc.py                     #   Real MPC (single-host, subprocesses)
│   ├── driver_mpc_docker.py              #   Real MPC (Docker-isolated containers)
│   ├── mpc_adapter.py                    #   RealMPCAggregator
│   ├── docker_mpc_adapter.py             #   DockerMPCAggregator
│   ├── baselines/                        #   local_only, federated_avg, dp_estimation, method_of_moments
│   ├── docker/                           #   Dockerfile, docker-compose.yml, entrypoint.sh
│   └── results/                          #   run_all.py, comparison.csv
│
├── reliability_estimation/               # Data pipeline and standalone MLE
│   ├── datasets/                         #   CARE loader, survival preparation, partitioning
│   ├── estimation/                       #   MLE pipeline, Newton & SciPy solvers, diagnostics
│   └── numerical_methods/
│
├── shared/
│   ├── schemas/                          #   operator_dataset_schema.md
│   └── utils/                            #   constants.py (PROJECT_SEED=42)
│
├── tests/
│   ├── mpc_infrastructure/
│   ├── numerical_methods/
│   ├── reliability_estimation/
│   └── orchestration_evaluation/
│
├── paper.tex                             # LNCS-format academic paper
└── repomix-output.md                     # Merged codebase representation (for AI analysis)
```

---

## Prerequisites

- **Python** 3.10+
- **NumPy**, **SciPy**, **Pandas**, **PyArrow**

### MP-SPDZ (required for MPC)

```bash
git clone https://github.com/data61/MP-SPDZ.git ~/MP-SPDZ
cd ~/MP-SPDZ && make mascot-party.x
```

The MP-SPDZ root is configured in `mpc_infrastructure/config/settings.py`.

### Docker (optional, for container-isolated deployment)

```bash
docker compose version  # 3-party network-isolated MPC
```

---

## Quick Start

```bash
# Set the project root on PYTHONPATH
export PYTHONPATH=.

# Plaintext benchmark (no MPC required)
python3 orchestration_evaluation/driver.py

# Real MPC — single host, 3 subprocesses (requires MP-SPDZ)
python3 orchestration_evaluation/driver_mpc.py

# Real MPC — Docker-isolated containers (requires Docker)
python3 orchestration_evaluation/driver_mpc_docker.py

# Run all methods and produce comparison table
python3 orchestration_evaluation/results/run_all.py
```

---

## How It Works

### Weibull MLE with Censored Data

For censored failure data, the Weibull log-likelihood has no closed-form solution. The standard approach profiles out the scale parameter η and applies Newton-Raphson to the score equation:

```
f(β) = n_f/β + S3 - n_f · (S2/S1)
```

where the four sufficient statistics are:

| Symbol | Meaning                    | MPC input? |
|--------|----------------------------|------------|
| n_f    | Number of failures         | Yes        |
| S1_x   | Σ x^β                      | Yes        |
| S2_x   | Σ x^β ln(x)                | Yes        |
| S3     | Σ ln(t)                    | Yes        |

with x = t/η (normalized times). These are the **only** quantities that leave each operator — raw records are never shared.

### MPC Aggregation

Each Newton iteration:

1. Each operator computes its local contributions from raw data using the current `(β, η)` estimate
2. The four statistics are serialized and secret-shared across all parties
3. MP-SPDZ runs the **MASCOT** malicious-secure protocol to sum the statistics
4. The aggregated fleet-wide sums are revealed to all parties
5. Each party computes `f(β)`, `f'(β)` (finite-difference), and the Newton step `β ← β - f(β)/f'(β)`

### Polynomial Approximations

For potential in-MPC evaluation, polynomial approximations of `ln(x)`, `exp(x)`, and `x^β` are pre-computed (4th-degree polynomials with coefficients stored in `mpc_infrastructure/config/mpc_coeffs.json`). Using x = t/η normalization keeps the domain in `[0.85, 1.20]` where the approximations are accurate.

### Finite-Difference Nuance

The MPC version uses a finite-difference step of **H = 1e-2** (vs. 1e-5 in plaintext) to stay above the MP-SPDZ `sfix` quantization noise floor (~1e-5). This is a deliberate trade-off: point-aggregated data under fixed-point arithmetic requires the step to be at least 3 orders of magnitude above the noise floor.

---

## Baselines & Results

| Method | β error | η error | Time | MPC calls | Data sent |
|--------|---------|---------|------|-----------|-----------|
| Fleet MLE (plaintext) | ~0.000003% | ~0.0000003% | 0.036 s | — | — |
| **Fleet MLE (real MPC)** | **0.0022%** | **0.00001%** | 25.3 s | 27 | 3,320 MB |
| Fleet MLE (Docker) | 0.0022% | 0.00001% | 110.6 s | 27 | 13,280 MB |
| Local-only (avg) | 10–55% | 0.2–1.5% | 0.05 s | — | — |
| Federated averaging | 14.9% | 0.28% | 0.03 s | — | — |
| DP (σ=0.1) | 0.29% | 0.01% | 0.03 s | — | — |
| Method of moments | 66.3% | 3.18% | 0.015 s | — | — |

The MPC approach is the **only method achieving sub-0.01% error**; the next-best alternative (differential privacy with σ=0.1) is roughly **100× less accurate**.

---

## Testing

```bash
export PYTHONPATH=.

# MPC integration test (requires MP-SPDZ)
python3 tests/mpc_infrastructure/test_secure_aggregation.py

# Numerical methods tests
python3 -m pytest tests/numerical_methods/

# Synthetic operator validation
python3 tests/reliability_estimation/validate_synthetic_operator.py

# Newton solver comprehensive tests
python3 tests/reliability_estimation/test_newton_solver_comprehensive.py
```

### Regenerate Approximation Coefficients

```bash
python3 -m mpc_infrastructure.scripts.export_mpc_coeffs
```

---

## Deployment Modes

### Single-Host (`driver_mpc.py`)

All 3 parties run as subprocesses on a single machine via `mascot-party.x`. Communication uses local IPC. Compilation is cached once and reused across all Newton iterations.

### Docker-Isolated (`driver_mpc_docker.py`)

Each party runs in its own container on an isolated bridge network. Uses static `ip-file` networking mode (not the coordination-server mode) to avoid `127.0.0.1` address collisions across containers. Party-specific directories are bind-mounted via `docker-compose.yml`.

---