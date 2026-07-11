# Phase 6 — RAMS Metrics Report
_Generated: 2026-07-11 15:26 UTC   ·   RAMS Engine v1.0.0_

## 1  Configuration

| Parameter | Value |
|-----------|-------|
| Mission time(s) T_m | 8,760 h |
| Confidence level | 95% (z = 1.9600) |
| Curve resolution | [0.001η, 1.2η] at 100 points |
| Covariance method | Full (J Σ Jᵀ) |

## 2  Point-in-Time Metrics

| Operator | Comp | β | η (h) | MTTF (h) | MTTF CI | R(T_m) | F(T_m) | h(T_m) /h | H(T_m) | Obs | Fail | Cens % |
|----------|------|---|-------|----------|---------|--------|--------|-----------|--------|-----|------|--------|
| Operator_A | pooled | 12.7273 | 9,755.4 | 9,368.6 | [8,960, 9,796] | 0.775577 | 0.224423 | 3.6925e-04 | 0.254148 | 20 | 13 | 35.0% |
| Operator_B | pooled | 24.7583 | 9,625.1 | 9,415.7 | [9,192, 9,645] | 0.907447 | 0.092553 | 2.7449e-04 | 0.097120 | 20 | 12 | 40.0% |
| Operator_C | pooled | 17.6855 | 9,851.6 | 9,559.7 | [9,253, 9,876] | 0.882216 | 0.117784 | 2.5301e-04 | 0.125319 | 20 | 13 | 35.0% |

## 3  Statistical Notes

**MTTF** = η · Γ(1 + 1/β)  —  two-parameter Weibull, non-repairable.

**MTTF CI** computed via full delta method J Σ Jᵀ (∂MTTF/∂β by central difference; ∂MTTF/∂η analytically; includes β–η covariance). 
Log-normal interval guarantees strictly positive bounds.

**Curves** span t ∈ [0.001η, 1.2η].  Load `reliability_curves.parquet` for direct import into matplotlib or pgfplots.

## 4  Exported Artefacts

| File | Content |
|------|---------|
| `rams_metrics.json` | Full per-entry metrics + CI |
| `rams_summary.csv` | LaTeX-ready table |
| `reliability_curves.parquet` | R(t), F(t), H(t) |
| `hazard_curves.parquet` | h(t), H(t) |
