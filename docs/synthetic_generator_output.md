```
python3 tests/reliability_estimation/validate_synthetic_operator.py
```

```
=== Validating synthetic operator generation ===

--- target beta=16.0, eta=9770.0 ---
  [Check 1: sampling correctness, n=5000, ~no censoring, SciPy cross-check]
    target beta=16.0000 eta=9770.0000
    scipy-fit beta=15.9485 eta=9764.9296
    beta rel err=0.0032  eta rel err=0.0005  [OK]

  [Check 2: small-sample averaged, n_turbines=200, 20 seeds]
    mean beta rel err=+0.0221 (std=0.0771)
    mean eta rel err=+0.0004 (std=0.0048)  [OK]

--- target beta=8.0, eta=9000.0 ---
  [Check 1: sampling correctness, n=5000, ~no censoring, SciPy cross-check]
    target beta=8.0000 eta=9000.0000
    scipy-fit beta=7.9743 eta=8990.6609
    beta rel err=0.0032  eta rel err=0.0010  [OK]

  [Check 2: small-sample averaged, n_turbines=200, 20 seeds]
    mean beta rel err=+0.0221 (std=0.0771)
    mean eta rel err=+0.0009 (std=0.0097)  [OK]

--- target beta=30.0, eta=10000.0 ---
  [Check 1: sampling correctness, n=5000, ~no censoring, SciPy cross-check]
    target beta=30.0000 eta=10000.0000
    scipy-fit beta=29.9035 eta=9997.2318
    beta rel err=0.0032  eta rel err=0.0003  [OK]

  [Check 2: small-sample averaged, n_turbines=200, 20 seeds]
    mean beta rel err=+0.0221 (std=0.0771)
    mean eta rel err=+0.0002 (std=0.0026)  [OK]

--- realistic per-operator scale (n=15, matching real data) ---
  [Check 2: small-sample averaged, n_turbines=15, 50 seeds]
    mean beta rel err=+0.0731 (std=0.4126)
    mean eta rel err=+0.0074 (std=0.0266)  [OK]

=== Testing a heterogeneous multi-operator synthetic fleet ===

  Generated fleet: 45 total turbines across 3 operators
  Columns match CANONICAL_COLUMNS: ['operator_id', 'turbine_id', 'component', 'time_to_event_hours', 'event_observed']

=== Summary ===
  7/7 checks passed
```