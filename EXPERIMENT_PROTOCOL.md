# LF-DualView Experimental Protocol

## Research question

Can a provenance anomaly detector be fitted and calibrated without attack
labels, and which parts of its graph--text evidence remain valid after
temporal, entity-identifier and common-scorer audits?

The primary unit is the dependency-preserving chunk. Window results are
reference evidence. Event-level attribution is outside the main claim.

## Data protocol

| Platform | Fitting/calibration | Test | Label |
|---|---|---|---|
| CADETS | before 2018-04-06 14:00 UTC | 2018-04-06 14:00--16:09 UTC | malicious subject UUID |
| THEIA | 2018-04-05 and 2018-04-10 16:44--18:00 UTC | 2018-04-10 18:00--19:14 UTC | malicious subject UUID |
| TRACE | 2018-04-13 14:35--15:40 UTC | 2018-04-13 16:21--18:47 UTC | malicious subject UUID |

The CADETS fitting interval contains one positive window under the official
subject rule. Its label is not used by the model, and a sensitivity analysis
excludes the positive fitting chunks.

THEIA and TRACE contain no positive fitting windows under the subject rule.
The TRACE protocol is a backward-in-time stress test because the available
release starts inside the campaign. Cross-day THEIA is retained only as a
domain-shift audit.

## Primary estimation

Primary seeds:

`42, 123, 456, 789, 2024, 11, 101, 777, 2025, 31337`.

The primary score is:

```text
score = 0.5 * (direct_normal_state_z + causal_normal_state_z)
```

It uses no attack label, test quantile, test threshold or test-time component
selection. The benign fit and calibration intervals are disjoint.

Metrics:

- AUC-ROC and AUC-PR;
- AUC-PR divided by test positive prevalence;
- recall at 1% and 0.1% false-positive rate;
- within-window AUC using windows containing both classes;
- macro per-window AUC;
- contiguous ten-window block Bootstrap;
- fixed-budget recall and first true-alert delay.

## Experiment flow

1. Build dependency closure and dependency-preserving chunks.
2. Encode each chunk once in graph and text views over identical event IDs.
3. Align the two views without attack labels.
4. Fit a Ledoit--Wolf joint normal state on benign chunks.
5. Calibrate the direct score and causal residual on disjoint benign data.
6. Score held-out chunks and reveal labels only for evaluation.
7. Audit final fused scores by time and granularity.
8. Audit entity overlap, entity-disjoint subsets and identifier masking.
9. Refit the normal state under leave-one-entity-out.
10. Retrain component-removal and simplified controls.
11. Apply identical Mahalanobis and kNN readouts to external representations.
12. Measure chunk-size, window, threshold, merge, memory, efficiency and
    fixed-budget alert behaviour.

## Statistics

- Primary model and external comparisons use ten seeds.
- Component, chunking and masking controls use five paired seeds.
- Chunk Bootstrap uses 1,000 resamples.
- Time-block Bootstrap uses 500 draws over contiguous ten-window blocks.
- Permutation tests use 400 label permutations per seed.
- With five paired seeds the minimum exact two-sided sign-flip p-value is
  0.0625; intervals and cross-seed consistency remain primary.

## Reproduction

Use the `lf-dualview` environment:

```powershell
$env:LF_DUALVIEW_WORK_ROOT = "<large-work-directory>"
python scripts/run_reproduction.py
```

Progress:

```powershell
python scripts/check_reproduction_progress.py
```
