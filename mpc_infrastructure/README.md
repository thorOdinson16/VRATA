# MPC Infrastructure

The MPC infrastructure provides the privacy-preserving computation layer for the VRATA framework, enabling multiple railway operators to collaboratively estimate fleet-wide reliability parameters without exposing proprietary operational data.

## Overview

This module implements the secure multi-party computation (MPC) layer for the **VRATA** framework.

Its purpose is to allow multiple independent railway operators to collaboratively estimate fleet-wide Weibull reliability parameters **without revealing their raw maintenance or failure data**.

Instead of sharing datasets, each operator computes a small set of sufficient statistics locally. These statistics are securely aggregated using the **MP-SPDZ** framework with the **MASCOT** malicious-secure protocol.

The resulting aggregated statistics are then used by the Newton-Raphson parameter estimation pipeline.

---

# Architecture

```
                    LOCAL OPERATOR
               (Raw Maintenance Data)
                         │
                         ▼
          compute_local_contribution()
                         │
                         ▼
              LocalContribution Object
                         │
                         ▼
                 MPCSerializer
                         │
                         ▼
         Player-Data/Input-P*-0 files
                         │
                         ▼
             MP-SPDZ Secure Protocol
               (MASCOT - Malicious)
                         │
                         ▼
          Secure Aggregation Protocol
                         │
                         ▼
            Aggregated Fleet Statistics
                         │
                         ▼
               MPCSerializer.parse_output()
                         │
                         ▼
              LocalContribution Object
                         │
                         ▼
          Newton-Raphson Parameter Solver
```

---

# Directory Structure

```
mpc_infrastructure/
│
├── bridge/
│   ├── aggregator.py
│   ├── runner.py
│   └── serializer.py
│
├── config/
│   ├── settings.py
│   └── mpc_coeffs.json
│
├── protocols/
│   └── secure_aggregation.mpc
│
├── scripts/
│   └── export_mpc_coeffs.py
│
└── README.md
```

---

# Components

## bridge/

Contains the Python interface between the VRATA codebase and MP-SPDZ.

### serializer.py

Responsible for

- converting LocalContribution objects into MP-SPDZ input files
- parsing MP-SPDZ output back into Python objects

No cryptographic operations occur here.

---

### runner.py

Responsible for

- copying MPC programs into MP-SPDZ
- compiling MPC programs
- executing MP-SPDZ protocols
- capturing program output

---

### aggregator.py

High-level interface used by the rest of VRATA.

The complete MPC workflow is encapsulated inside

```python
SecureAggregator.aggregate(...)
```

The caller never directly interacts with MP-SPDZ.

---

## config/

Contains configuration shared by the MPC layer.

### settings.py

Defines

- MP-SPDZ installation path
- default protocol
- protocol filename
- Player-Data location

### mpc_coeffs.json

Polynomial approximation coefficients used for secure evaluation of

- ln(x)
- exp(x)
- x^β

These coefficients are generated once using

```
export_mpc_coeffs.py
```

and are committed so experiments remain reproducible.

---

## protocols/

Contains MP-SPDZ programs.

Current protocol:

```
secure_aggregation.mpc
```

This protocol performs malicious-secure aggregation of

- number of failures
- Σ(x^β)
- Σ(x^β ln(x))
- Σ(ln(t))

using the MASCOT protocol.

---

## scripts/

Utility scripts.

### export_mpc_coeffs.py

Exports polynomial approximation coefficients into

```
config/mpc_coeffs.json
```

These coefficients are later loaded by the numerical approximation layer.

---

# Secure Aggregation Workflow

Each railway operator keeps its raw data locally.

Instead of sharing raw observations

```
(time, event)
```

each operator computes

```
n_f
S1_x
S2_x
S3
```

where

```
n_f
```

Number of failures

```
S1_x
```

Σ(x^β)

```
S2_x
```

Σ(x^β ln(x))

```
S3
```

Σ(ln(t))

Only these four values are secret-shared.

No raw maintenance records ever leave the operator.

---

# Data Flow

```
Operator Data
      │
      ▼
compute_local_contribution()
      │
      ▼
LocalContribution
      │
      ▼
Serializer
      │
      ▼
MP-SPDZ Inputs
      │
      ▼
MASCOT Protocol
      │
      ▼
Secure Aggregation
      │
      ▼
Aggregated Statistics
      │
      ▼
Newton-Raphson Solver
```

---

# Security Model

This implementation uses the **MASCOT** protocol provided by MP-SPDZ.

Security guarantees:

- malicious security
- active adversary protection
- authenticated secret sharing
- dishonest participants cannot manipulate computation without detection

This satisfies the security goals described in the VRATA proposal.

---

# Requirements

## Software

- Python 3.10+
- MP-SPDZ
- GCC (or Clang)
- NumPy

---

# MP-SPDZ Setup

Clone MP-SPDZ

```bash
git clone https://github.com/data61/MP-SPDZ.git
```

Build the malicious-secure runtime

```bash
make mascot-party.x
```

Configure

```
MP_SPDZ_ROOT
```

inside

```
config/settings.py
```

to point to the local MP-SPDZ installation.

---

# Running the Integration Test

From the project root

```bash
PYTHONPATH=. python3 tests/mpc_infrastructure/test_secure_aggregation.py
```

Expected output

```
LocalContribution(
    n_f=12,
    S1_x=22.0,
    S2_x=41.5,
    S3=62.5,
)
```

This verifies

- serialization
- protocol compilation
- MP-SPDZ execution
- secure aggregation
- deserialization

---

# Regenerating Approximation Coefficients

Run

```bash
python3 -m mpc_infrastructure.scripts.export_mpc_coeffs
```

This regenerates

```
config/mpc_coeffs.json
```

---

# Future Improvements

Potential future work includes

- support for an arbitrary number of operators
- automated protocol compilation caching
- distributed execution across multiple hosts
- secure computation of additional sufficient statistics
- benchmarking communication and computation overhead
- continuous integration for MPC integration tests

---

# References

- MP-SPDZ Framework
- Keller, Marcel. MP-SPDZ: A Versatile Framework for Multi-Party Computation.
- MASCOT Protocol (Malicious Secure Computation)
- VRATA Research Proposal