# Phase 4 — Survival Dataset Report
_Generated: 2026-07-10 16:54 UTC_

## 1  Statistical Model and Assumptions

**Model:** Time-to-First-Failure (TTFF).

Each `(turbine_id, component)` pair is treated as an independent renewal process.
The observed lifetime for unit $i$ is defined as:

$$T_i = \min(T_{i,1},\; T_{i,2},\; \ldots)$$

where $T_{i,1} < T_{i,2} < \ldots$ are successive failure times.
Only $T_{i,1}$ — the first observed failure — contributes to the
Weibull log-likelihood.  Right-censored observations enter as $S(t_i; \theta)$.

**Censoring indicator:**

$$\delta_i = \begin{cases} 1 & \text{failure observed} \\ 0 & \text{right-censored} \end{cases}$$

**Independence assumption:**
Component types within a turbine are modelled as independent sub-systems.
Multiple failures from the same unit violate the renewal independence
required by the classical Weibull MLE and are excluded from the
likelihood sample.  They are preserved in the audit file.

**Censoring mechanism:**
Administrative right-censoring (Type I).  A turbine component that has not
failed by the end of the CARE observation window contributes a censored
lifetime equal to its total monitored hours.

## 2  Global Diagnostics

| Metric | Value |
|--------|------:|
| Total independent lifetimes | 60 |
| Observed failures  (δ = 1) | 38 |
| Censored observations  (δ = 0) | 22 |
| Global censoring rate  (%) | 36.67 |
| Minimum T  (hours) | 8681.0 |
| 25th-percentile T  (hours) | 9007.42 |
| Median T  (hours) | 9213.75 |
| Mean T  (hours) | 9268.91 |
| 75th-percentile T  (hours) | 9342.54 |
| Maximum T  (hours) | 11025.67 |
| Std Dev T  (hours) | 434.91 |

> **Audit trail:** 35 repeat failure observation(s) were removed and
> preserved in `audit/removed_repeat_failures.parquet`.
> The pipeline is fully reproducible by concatenating the survival dataset
> with the audit file.

## 3  Per-Operator Summary

| Operator | Turbines | Total | Failures | Censored | Cens% | Median T (h) | Mean T (h) | Components |
|----------|----------|-------|----------|----------|------|--------------|------------|------------|
| Operator_A | 9 | 20 | 13 | 7 | 35.0% | 9154.75 | 9205.73 | Bearing, Blade, Converter, Gearbox, Hydraulic, Lubrication, Pitch, Rotor, Thermal, Transformer, Turbine |
| Operator_B | 9 | 20 | 12 | 8 | 40.0% | 9189.25 | 9255.0 | Bearing, Blade, Control, Gearbox, Hydraulic, Pitch, Thermal, Transformer, Turbine, Yaw |
| Operator_C | 9 | 20 | 13 | 7 | 35.0% | 9262.67 | 9345.99 | Bearing, Brake, Control, Cooling, Hydraulic, Lubrication, Pitch, Rotor, Thermal, Turbine |

## 4  Exported Artefacts

| File | Description |
|------|-------------|
| `<op>_survival.parquet` | Per-operator survival dataset (T, delta, all cols) |
| `by_component/<op>_<component>.parquet` | Pre-filtered per-component slices for Weibull MLE |
| `audit/removed_repeat_failures.parquet` | All rows discarded by TTFF filter (audit trail) |
| `survival_metadata.json` | Machine-readable pipeline metadata and assumptions |
| `survival_dataset_report.md` | This report |

## 5  Threats to Validity

1. **Within-turbine independence.**  Component types are assumed independent.
   Shared environmental stressors (e.g., wind regime) may induce positive
   correlation between Gearbox and Generator lifetimes on the same turbine.
   Future work: shared frailty model.

2. **Non-informative censoring (MAR).**  The CARE dataset does not indicate
   why monitoring ended.  If turbines are decommissioned preferentially
   because of high failure rates, the censoring is informative and the MLE
   will be biased.  This is accepted as an MVP limitation.

3. **TTFF vs. recurrent-event models.**  Renewal process models (e.g.,
   NHPP) would exploit all failure events but require stronger assumptions.
   The TTFF model is the correct baseline for a federated Weibull MLE.

4. **Observation window.**  Lifetimes are measured in operational hours,
   not calendar time.  Periods of planned downtime are excluded by the
   CARE dataset definition.
