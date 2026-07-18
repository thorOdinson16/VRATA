# Handoff Spec: Person 3 (Numerical) → Person 2 (MPC)

This documents the exact contract between the numerical layer (what each
operator computes locally) and the MPC layer (what gets secret-shared and
aggregated across operators). Every Newton-Raphson iteration follows this
sequence.

---

## The `LocalContribution` Contract

```python
@dataclass(frozen=True, slots=True)
class LocalContribution:
    n_f:  int    # number of failures (uncensored) for this operator
    S1_x: float  # sum(x^beta) over ALL observations, x = t / eta
    S2_x: float  # sum(x^beta * ln(x)) over ALL observations
    S3:   float  # sum(ln(t)) over FAILURES ONLY (exact, not x-based)
```

These four scalars are the **only** quantities that leave an operator's
local machine. Raw `(t, delta)` arrays never cross the MPC boundary.

---

## Score Function Formula

```
f(beta) = n_f / beta + S3 - n_f * (ln(eta) + S2_x / S1_x)
```

### Derivation (why `ln(eta) + S2_x/S1_x`, not raw `S2/S1`)

Standard censored-Weibull score function:

```
f(beta) = n_f/beta + sum(ln(t) over failures) - sum((t/eta)^beta * ln(t/eta) over all)
```

Rewrite in terms of `x = t/eta`:

```
S1 = sum(t^beta)     = eta^beta * sum(x^beta)     = eta^beta * S1_x
S2 = sum(t^beta*ln(t)) = eta^beta * ln(eta) * S1_x + eta^beta * S2_x
```

The ratio `S2/S1` simplifies:

```
S2 / S1 = ln(eta) + S2_x / S1_x          (eta^beta cancels exactly)
```

Substituting back into the score function:

```
f(beta) = n_f/beta + S3 - n_f * (ln(eta) + S2_x/S1_x)
```

The `ln(eta)` term comes from the `ln(t)` inside S2, not from any
approximation — it's an exact algebraic consequence of `x = t/eta`.
`eta` is a public revealed scalar each round (not secret-shared), so
`ln(eta)` can be computed exactly in plaintext.

### Eta Update

```
eta_new = eta * (S1_x / n_f) ^ (1/beta)
```

This is the standard conditional MLE: `eta(beta) = (sum(t^beta)/n_f)^(1/beta)`,
reformulated in terms of the x-normalized S1_x. The x-based form avoids
recomputing `sum(t^beta)` — the MPC layer already reveals `S1_x`.

---

## What Runs Where (Architecture Decision)

| Step | Where | Implementation |
|---|---|---|
| `x = t / eta` | Operator's machine (plaintext) | `compute_local_contribution()` |
| `x^beta`, `ln(x)` | Operator's machine (plaintext) | numpy `np.power` / `np.log` |
| Summation of S1_x, S2_x, S3, n_f | Operator's machine (plaintext) | numpy `np.sum` |
| Secret-share the 4 scalars | MPC transition | `sint/sfix.get_input_from()` |
| Cross-operator summation of scalars | Inside MPC | `secure_aggregation.mpc` |
| `f(beta)` evaluation | Orchestration loop (plaintext) | `score()` in `driver_mpc.py` |
| `ln(eta)` | Orchestration loop (plaintext) | `np.log(eta)` — eta is public |
| `eta_new` update | Orchestration loop (plaintext) | `driver_mpc.py` |

The polynomial approximations (`ln_approx.py`, `exp_approx.py`,
`x_pow_beta_approx.py`) are **not currently used** in the active code
path. They exist as a fallback for an MPC-native variant where
everything runs inside the protocol, but the current threat model
(local plaintext aggregation → MPC cross-operator summation) is
sufficient and validated.

---

## Incompatibility Warning

**`numerical_methods/solver/score_function_aggregated.py` is NOT
compatible with `compute_local_contribution()`'s output.**

`score_function_aggregated.py` uses the raw-t-based formula:

```python
f(beta) = n_f/beta + S3 - n_f * (S2 / S1)    # WRONG for x-normalized S1_x/S2_x
```

It expects `S1 = sum(t^beta)` and `S2 = sum(t^beta * ln(t))` — the
original, non-normalized sums. But `compute_local_contribution()` returns
`S1_x = sum((t/eta)^beta)` and `S2_x = sum((t/eta)^beta * ln(t/eta))`,
which are x-normalized and have a different algebraic relationship:

```
S2 / S1 = ln(eta) + S2_x / S1_x              # correct
S2 / S1 != S2_x / S1_x                       # error if used raw
```

Mixing the two silently produces a wrong-but-plausible-looking beta.
This already happened once — see `driver.py`'s own docstring warning
(lines 15–18). **Always use `ln(eta) + S2_x/S1_x` when operating on
S1_x/S2_x output.**

---

## Input File Format (for MP-SPDZ)

Each operator's `Player-Data/Input-P{i}-0` file contains four lines:

```
<n_f>
<S1_x>
<S2_x>
<S3>
```

Written by `MPCSerializer.write_inputs()` and consumed by
`secure_aggregation.mpc` via `sint.get_input_from(player)` /
`sfix.get_input_from(player)`.

---

## Protocol Program Name

The compiled program is `secure_aggregation` (stem of
`mpc_infrastructure/protocols/secure_aggregation.mpc`). It currently
hardcodes `NUM_OPERATORS = 3` — change that line for a different fleet
size.
