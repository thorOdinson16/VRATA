```
python numerical_methods/exploration/synthetic_data_generator.py 
Wrote 50 rows to numerical_methods/exploration/synthetic_operator_data.csv
True beta: 2.0  True eta: 800.0
n_failures: 30  n_censored: 20
```

```
python numerical_methods/solver/score_function.py 
beta=0.50  f(beta)=46.41105
beta=1.00  f(beta)=12.87602
beta=1.50  f(beta)=-0.12648
beta=2.00  f(beta)=-7.58122
beta=2.50  f(beta)=-12.53397
beta=3.00  f(beta)=-16.06068
```

```
python numerical_methods/solver/newton_raphson_solver.py 
Converged beta: 1.4933
Converged eta:  979.2664
Iterations:     5

True beta: 2.0   True eta: 800.0
```

```
python numerical_methods/solver/scipy_validation.py 
SciPy beta (shape): 1.4933
SciPy eta (scale):  979.2664

Your solver  -> beta: 1.4933   eta: 979.2664
True values  -> beta: 2.0000   eta: 800.0000
```

```
python numerical_methods/solver/load_real_operator_data.py 
Operator A: 13 failures, 7 censored
Failure times range: [8681.0, 9379.0]
Censored times range: [9133.7, 11025.7]
python numerical_methods/solver/validate_against_real_data.py 
Implemented solver  -> beta: 12.7273   eta: 9755.4498
Iterations: 8
```

```
python numerical_methods/solver/compare_with_scipy_solver.py 
Dataset: n=20, r=13 failures
Censoring fraction: 35.0%

Reliability Estimation Module's SciPy solver -> beta: 12.7273   eta: 9755.4499
Converged: True
Iterations: 20
Log-likelihood: -110.5588
```

```
python tests/numerical_methods/test_score_function_aggregated.py
beta=0.50  original=46.411046  aggregated=46.411046  diff=0.00e+00  [OK]
beta=1.00  original=12.876024  aggregated=12.876024  diff=0.00e+00  [OK]
beta=1.50  original=-0.126484  aggregated=-0.126484  diff=0.00e+00  [OK]
beta=2.00  original=-7.581223  aggregated=-7.581223  diff=0.00e+00  [OK]
beta=2.50  original=-12.533970  aggregated=-12.533970  diff=0.00e+00  [OK]
beta=3.00  original=-16.060679  aggregated=-16.060679  diff=0.00e+00  [OK]

eta check @ beta=2.0: original=945.9843  aggregated=945.9843
```

```
python numerical_methods/approximations/check_ln_domain.py
data/processed/operator_a_survival.parquet: n=20  t range=[8681.0, 11025.7]
data/processed/operator_b_survival.parquet: n=20  t range=[8839.3, 10248.2]
data/processed/operator_c_survival.parquet: n=20  t range=[8808.0, 10500.5]

x = t/eta range across all operators, all eta guesses:
  min: 0.881320
  max: 1.148507
```

```
python tests/numerical_methods/test_ln_approx.py
Fitted coefficients (degree 4, highest first):
  [-0.23263538  1.26947667 -2.91300942  3.94809816 -2.07192917]

Validation over real observed domain (0.8813, 1.1485):
  max absolute error: 1.701e-06  (at x=0.8899)
  mean absolute error: 8.879e-07
  max relative error (excluding |x-1|<0.01 neighborhood): 1.136e-04

Validation over fitted domain (0.85, 1.2):
  max absolute error: 4.131e-06
```

```
python numerical_methods/approximations/check_exp_domain.py
ln(x) range: [-0.126357, 0.138457]
exponent = beta * ln(x) range: [-3.790716, 4.153702]
```

```
python tests/numerical_methods/test_exp_approx_standalone.py
exp() standalone validation over domain (-4.0, 4.5):
  max absolute error: 3.820e-05  (at z=4.5000, exact=90.0171)
  max relative error: 1.530e-03  (at z=-4.0000)
```

```
python tests/numerical_methods/test_x_pow_beta_approx.py
x^beta approximation validation over x in [0.8813, 1.1485], beta in [0.5, 30.0]:
  max absolute error: 2.634e-03  (at x=1.1485, beta=30.00)
  mean absolute error: 5.288e-05
  max relative error: 5.206e-04  (at x=0.8813, beta=30.00)
```

```
python tests/numerical_methods/test_score_function_approx_shape.py 
    beta        f_exact       f_approx     abs_diff
    0.50        25.7978        25.7978     0.000002
    1.00        12.7818        12.7818     0.000002
    2.00         6.2467         6.2467     0.000002
    4.00         2.9115         2.9115     0.000003
    6.00         1.7192         1.7192     0.000004
    8.00         1.0408         1.0408     0.000006
   10.00         0.5493         0.5492     0.000010
   11.00         0.3371         0.3371     0.000012
   12.00         0.1383         0.1382     0.000014
   12.73        -0.0005        -0.0005     0.000015
   14.00        -0.2316        -0.2316     0.000016
   16.00        -0.5719        -0.5719     0.000016
   20.00        -1.1546        -1.1546     0.000012
```

```
python tests/numerical_methods/test_newton_raphson_with_approximation.py 
Operator       beta_exact  beta_approx    rel_err   status
------------------------------------------------------------

Operator_A:
    iter 0: beta=1.0000  f=12.7818  f'=-13.0343
    iter 1: beta=1.9806  f=6.3109  f'=-3.3513
    iter 2: beta=3.8638  f=3.0326  f'=-0.9182
    iter 3: beta=7.1666  f=1.2903  f'=-0.3227
    iter 4: beta=11.1653  f=0.3034  f'=-0.2026
    iter 5: beta=12.6626  f=0.0121  f'=-0.1875
    iter 6: beta=12.7271  f=0.0000  f'=-0.1869
    iter 7: beta=12.7272  f=0.0000  f'=-0.1869
Operator_A      12.727288    12.727209   6.25e-06       OK

Operator_B:
    iter 0: beta=1.0000  f=12.0479  f'=-12.0135
    iter 1: beta=2.0029  f=6.0267  f'=-3.0045
    iter 2: beta=4.0088  f=3.0012  f'=-0.7612
    iter 3: beta=7.9513  f=1.4530  f'=-0.2078
    iter 4: beta=14.9431  f=0.5970  f'=-0.0786
    iter 5: beta=22.5376  f=0.1149  f'=-0.0536
    iter 6: beta=24.6807  f=0.0039  f'=-0.0501
    iter 7: beta=24.7584  f=0.0000  f'=-0.0500
    iter 8: beta=24.7585  f=0.0000  f'=-0.0500
Operator_B      24.758253    24.758485   9.36e-06       OK

Operator_C:
    iter 0: beta=1.0000  f=13.0389  f'=-13.0376
    iter 1: beta=2.0001  f=6.5013  f'=-3.2880
    iter 2: beta=3.9773  f=3.1907  f'=-0.8638
    iter 3: beta=7.6712  f=1.4504  f'=-0.2686
    iter 4: beta=13.0705  f=0.4823  f'=-0.1263
    iter 5: beta=16.8906  f=0.0712  f'=-0.0922
    iter 6: beta=17.6629  f=0.0020  f'=-0.0871
    iter 7: beta=17.6857  f=0.0000  f'=-0.0870
    iter 8: beta=17.6857  f=0.0000  f'=-0.0870
Operator_C      17.685545    17.685711   9.37e-06       OK
```

```
python tests/numerical_methods/test_local_contributions.py 
Operator_A: n_f=13  S1_x=13.000176  S2_x=0.065401  S3=118.456241
Operator_B: n_f=12  S1_x=11.240674  S2_x=-0.397700  S3=109.648998
Operator_C: n_f=13  S1_x=14.789807  S2_x=-0.006200  S3=118.911896

Fleet (summed from local): n_f=38  S1_x=39.030656  S2_x=-0.338499  S3=347.017135
Pooled (direct):           n_f=38  S1_x=39.030656  S2_x=-0.338499  S3=347.017135

Status: OK
```