# Canonical Operator Dataset Schema

**File format:** `parquet`
**Location:** `data/processed/canonical_care.parquet`

| Column | Type | Description |
| :--- | :--- | :--- |
| `operator_id` | string | Origin wind farm (e.g., "Wind Farm A", "Wind Farm B") |
| `turbine_id` | string | The anonymized `asset_id` |
| `component` | string | Mapped component (e.g., "Gearbox", "Bearing", "Turbine" if unknown) |
| `time_to_event_hours` | float | Total operating hours up to the event or censoring point |
| `event_observed` | int | 1 = Failure/Anomaly, 0 = Censored/Normal |