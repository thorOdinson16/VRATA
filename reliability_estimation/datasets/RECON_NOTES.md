# CARE Dataset Reconnaissance Notes

**Project:** VRATA – Secure Multi-Party Weibull Reliability Estimation
**Phase:** Dataset Reconnaissance (Phase 1)
**Dataset:** CARE (To Compare Data)
**Date:** July 2026

---

# 1. Objective

The objective of this reconnaissance phase was to determine whether the CARE dataset is suitable for centralized censored Weibull Maximum Likelihood Estimation (MLE), and to identify the minimum information required to build the canonical reliability dataset used throughout the VRATA pipeline.

This phase intentionally focuses only on information required for reliability estimation. Telemetry engineering and feature harmonization are considered out of scope for the baseline Weibull estimator.

---

# 2. Dataset Overview

## Overall Structure

The CARE dataset contains:

* **95 independent SCADA time-series datasets**
* **3 wind farms**
* Approximately **89 turbine-years** of operational history
* Both anomaly and normal operating periods

Distribution:

| Wind Farm   | Datasets |
| ----------- | -------: |
| Wind Farm A |       22 |
| Wind Farm B |       15 |
| Wind Farm C |       58 |
| **Total**   |   **95** |

Each wind farm contains:

```
Wind Farm X/
│
├── datasets/
│      ├── event_*.csv
│      └── ...
│
├── event_info.csv
│
└── feature_description.csv
```

Dataset integrity was verified successfully.

---

# 3. Event Labels

Each event is classified as either:

* anomaly
* normal

Observed distribution:

| Farm      | Anomaly | Normal |
| --------- | ------: | -----: |
| A         |      11 |     11 |
| B         |       6 |      9 |
| C         |      27 |     31 |
| **Total** |  **44** | **51** |

The dataset is reasonably balanced and therefore suitable for baseline reliability estimation without severe class imbalance concerns.

---

# 4. Event Metadata

Each event contains:

* event_id
* event_label
* event_start
* event_end
* event_start_id
* event_end_id
* event_description

These fields provide the necessary metadata to derive operating duration, event status, and component information.

---

# 5. Component Granularity

Initial expectations assumed only turbine-level anomaly labels.

Reconnaissance revealed that CARE provides component-specific failure descriptions for many anomaly events.

Examples include:

* Gearbox Failure
* Generator Bearing Failure
* Main Bearing Damage
* Rotor Bearing Damage
* Hydraulic Group
* Hydraulic Problems
* Converter Failure
* Transformer Failure
* High Temperature

However, approximately half of the events contain no component description.

Therefore the canonical component mapping will support:

* Gearbox
* Bearing
* Generator
* Converter
* Hydraulic
* Transformer
* Electrical
* Other
* Unknown

Unknown will be assigned whenever no reliable component description is available.

---

# 6. Time-Series Structure

Each dataset contains:

Metadata columns:

* time_stamp
* asset_id
* id
* train_test
* status_type (or equivalent status field)

Remaining columns consist of anonymized SCADA sensor measurements.

Sequence lengths are approximately:

* minimum ≈ 53,000 observations
* maximum ≈ 66,000 observations

Sampling interval is nominally 10 minutes.

---

# 7. Feature Space

Feature dimensionality differs substantially between farms.

Approximate column counts:

| Farm | Columns |
| ---- | ------: |
| A    |      86 |
| B    |     257 |
| C    |     957 |

This confirms that feature spaces are not directly compatible across farms.

For the Reliability Estimation baseline implementation, these telemetry variables will not be harmonized because they are not required for censored Weibull estimation.

---

# 8. Timestamp Integrity

Reconnaissance verified:

* timestamps are sortable
* no duplicate timestamps detected
* timestamps can be converted successfully to datetime
* long continuous operational histories are available

Timestamp integrity is sufficient for operating-hour calculations.

---

# 9. Data Quality

## Missing Values

Only limited missing metadata was observed.

Most missing values occur within telemetry rather than event metadata.

These missing telemetry values do not affect baseline Weibull estimation.

---

## Zero Padding

Large numbers of zero values exist within SCADA sensor measurements, particularly in Wind Farms B and C.

These zeros are consistent with the CARE documentation describing anonymized SCADA measurements and operational logging.

Since the Reliability Estimation module's implementation excludes telemetry from the reliability estimation pipeline, these values do not affect Weibull parameter estimation.

---

# 10. Reliability-Relevant Fields

The centralized censored Weibull estimator requires only a small subset of the available dataset.

The required fields are:

| Canonical Field | CARE Source                   |
| --------------- | ----------------------------- |
| asset_id        | asset_id                      |
| component       | mapped from event_description |
| operating_hours | derived from timestamps       |
| event_label     | event_label                   |
| event_observed  | derived from failure status   |
| source_dataset  | CARE                          |
| operator_id     | assigned during partitioning  |

All remaining telemetry variables are excluded from the baseline implementation.

---

# 11. Canonical Failure Representation

The centralized Weibull estimator operates on:

```
(time_to_event, event_observed)
```

where

```
event_observed = 1
```

represents an observed failure

and

```
event_observed = 0
```

represents a right-censored observation.

These variables form the sufficient statistics required for censored Weibull Maximum Likelihood Estimation.

---

# 12. Implications for Reliability Estimation

The reconnaissance confirms that the CARE dataset fully supports the responsibilities assigned to Reliability Estimation.

The implementation pipeline will therefore consist of:

1. Load CARE datasets.
2. Map free-text component descriptions into standardized component classes.
3. Compute operating duration from timestamps.
4. Construct right-censoring flags.
5. Generate the canonical reliability dataset.
6. Partition turbines into simulated operators.
7. Implement centralized censored Weibull Maximum Likelihood Estimation.
8. Derive:

   * Shape parameter (β)
   * Scale parameter (η)
   * Reliability function
   * Hazard function
   * MTTF / MTBF
   * Reliability Block Diagram parameters

No telemetry preprocessing, feature engineering, or cross-farm feature alignment is required for the centralized baseline.

---

# 13. Key Decisions

### Included

* Component mapping
* Failure/censoring generation
* Operating-hour calculation
* Canonical schema generation
* Centralized Weibull benchmark

### Explicitly Excluded

* Sensor feature engineering
* Cross-farm telemetry harmonization
* Missing-value imputation for sensor data
* Zero-padding correction for telemetry
* Predictive modelling using SCADA measurements

These tasks are intentionally excluded because they do not contribute to the mathematical formulation of centralized censored Weibull Maximum Likelihood Estimation.

---

