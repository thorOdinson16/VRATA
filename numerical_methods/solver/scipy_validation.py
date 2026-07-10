import numpy as np
import csv
from scipy.stats import weibull_min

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

# SciPy's weibull_min.fit does NOT natively support censored data --
# it only fits fully-observed samples. To get a fair comparison, we use
# scipy's CensoredData support (available in scipy >= 1.9), which DOES
# handle right-censoring properly via MLE.

from scipy.stats import CensoredData

censored_data = CensoredData(
    uncensored=failure_times,
    right=censored_times
)

# Fit Weibull (floc=0 fixes location at 0, standard for reliability data)
shape_hat, loc_hat, scale_hat = weibull_min.fit(censored_data, floc=0)

print(f"SciPy beta (shape): {shape_hat:.4f}")
print(f"SciPy eta (scale):  {scale_hat:.4f}")
print()
print("Your solver  -> beta: 1.4933   eta: 979.2664")
print("True values  -> beta: 2.0000   eta: 800.0000")