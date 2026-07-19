```
python3 -m orchestration_evaluation.results.run_all
```

```
[+] build 1/1
 ✔ Image vrata-mpc-party:latest Built                                                                                                                                               2.2s
Default bit length for compilation: 64
Default security parameter for compilation: 40
Compiling file Programs/Source/secure_aggregation.mpc
Writing to Programs/Schedules/secure_aggregation.sch
Writing to Programs/Bytecode/secure_aggregation-0.bc
Hash: 02cc97df9ff2c97f63008c15c55aba6590eb2cb5a255321b875d1fb30dc8f40b
Program requires at most:
           4 integer inputs from player 0
           4 integer inputs from player 1
           4 integer inputs from player 2
           4 integer opens
           2 virtual machine rounds
  beta=16.011091 eta=9771.683954 (9 iters, 110.5510s, 27 MPC calls, 13279.7934 MB)
=== Baseline: local-only ===
  done (0.0491s)
=== Baseline: federated averaging ===
  beta=18.390364 eta=9744.053959 (0.0343s)
=== Baseline: DP-based (sigma sweep) ===
  sigma=0.0: beta=16.011445 eta=9771.684899 (9 iters)
  sigma=0.1: beta=15.965438 eta=9770.676563 (50 iters)
  sigma=0.5: beta=41.905355 eta=9792.069432 (14 iters)
  sigma=1.0: beta=43.702407 eta=9786.051264 (9 iters)
  sigma=2.0: beta=11.577857 eta=9770.064956 (4 iters)
=== Baseline: method of moments ===
  beta=26.631099 eta=9461.217850 (0.0153s)

==========================================================================================
Method                                    beta        eta  beta err%   time(s)
==========================================================================================
Fleet MLE (plaintext stub)             16.0114    9771.68     0.0000    0.0359
Fleet MLE (real MPC)                   16.0111    9771.68     0.0022   25.2937
Fleet MLE (real MPC, Docker-isolated)    16.0111    9771.68     0.0022  110.5510
Local-only (Operator_A)                12.7273    9755.45    20.5113    0.0491
Local-only (Operator_B)                24.7583    9625.14    54.6285    0.0491
Local-only (Operator_C)                17.6855    9851.57    10.4556    0.0491
Federated averaging                    18.3904    9744.05    14.8576    0.0343
DP-based (sigma=0.0)                   16.0114    9771.68     0.0000    0.0156
DP-based (sigma=0.1)                   15.9654    9770.68     0.2873    0.0303
DP-based (sigma=0.5)                   41.9054    9792.07   161.7213    0.0206
DP-based (sigma=1.0)                   43.7024    9786.05   172.9448    0.0186
DP-based (sigma=2.0)                   11.5779    9770.06    27.6901    0.0159
Method of moments (naive)              26.6311    9461.22    66.3254    0.0153
==========================================================================================
(ground truth: beta=16.011445 eta=9771.684924)
Results written to /orchestration_evaluation/results/comparison.csv
```