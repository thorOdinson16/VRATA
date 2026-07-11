python numerical_methods/exploration/synthetic_data_generator.py 
Wrote 50 rows to numerical_methods/exploration/synthetic_operator_data.csv
True beta: 2.0  True eta: 800.0
n_failures: 30  n_censored: 20

python numerical_methods/solver/score_function.py 
beta=0.50  f(beta)=46.41105
beta=1.00  f(beta)=12.87602
beta=1.50  f(beta)=-0.12648
beta=2.00  f(beta)=-7.58122
beta=2.50  f(beta)=-12.53397
beta=3.00  f(beta)=-16.06068

python numerical_methods/solver/newton_raphson_solver.py 
Converged beta: 1.4933
Converged eta:  979.2664
Iterations:     5

True beta: 2.0   True eta: 800.0

python numerical_methods/solver/scipy_validation.py 
SciPy beta (shape): 1.4933
SciPy eta (scale):  979.2664

Your solver  -> beta: 1.4933   eta: 979.2664
True values  -> beta: 2.0000   eta: 800.0000

python numerical_methods/solver/load_real_operator_data.py 
Operator A: 13 failures, 7 censored
Failure times range: [8681.0, 9379.0]
Censored times range: [9133.7, 11025.7]
python numerical_methods/solver/validate_against_real_data.py 
Implemented solver  -> beta: 12.7273   eta: 9755.4498
Iterations: 8

python numerical_methods/solver/compare_with_scipy_solver.py 
Dataset: n=20, r=13 failures
Censoring fraction: 35.0%

Reliability Estimation Module's SciPy solver -> beta: 12.7273   eta: 9755.4499
Converged: True
Iterations: 20
Log-likelihood: -110.5588