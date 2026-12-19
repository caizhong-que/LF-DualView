# Scripts and Reproduction Entry Points

Run commands from the repository root after installing the package. The
canonical end-to-end workflow is implemented by
`scripts/run_reproduction.py`; it is resumable and validates completed
outputs before skipping them.

Large processed data and score artifacts are written below
`LF_DUALVIEW_WORK_ROOT`. Set this environment variable as described in the
repository root `README.md`.

## Primary entry points

| Script | Purpose |
|---|---|
| `run_reproduction.py` | Train, audit and aggregate the complete reported study |
| `check_reproduction_progress.py` | Report driver state and completed artifact counts |

## Preprocessing and model pipeline

| Script | Purpose |
|---|---|
| `preprocess.py` | Parse raw telemetry, construct dependency closure, chunks and graphs, and encode text |
| `merge_processed.py` | Merge separately processed platform segments |
| `resplit.py` | Construct or audit dataset splits |
| `train.py` | Train an individual configured model variant |
| `pilot_consistency.py` | Fit graph--text alignment and export representations |
| `label_free_manifold.py` | Fit and evaluate the benign normal-state scorer |

## Protocol audits

| Script | Purpose |
|---|---|
| `audit_final_score_time.py` | Global, within-window and per-window temporal analysis of the final score |
| `audit_entity_identifiers.py` | Entity overlap, masking and entity-disjoint analysis |
| `evaluate_leave_one_entity_out.py` | Leave-one-entity-out normal-state refitting |
| `audit_cross_dataset_availability.py` | Audit availability of additional raw datasets |
| `audit_data_coverage.py` | Summarize processed-data coverage |
| `audit_ground_truth.py` | Audit official entity annotations and label matching |
| `audit_trace_members.py` | Audit annotation coverage across TRACE archive members |
| `check_purity.py` | Report chunk-size and positive-purity statistics |
| `module_validation.py` | Validate individual model components and their information paths |
| `module_diagnostics.py` | Compute deterministic diagnostic statistics for modules |

## Controlled comparisons and robustness analysis

| Script | Purpose |
|---|---|
| `run_external_baselines.py` | Run controlled contrastive-baseline training for all methods and seeds |
| `run_graph_baselines.py` | Implement the shared-protocol contrastive baseline objectives |
| `evaluate_unified_scorers.py` | Apply common Mahalanobis and k-NN readouts to all representations |
| `extract_embedding_cache.py` | Export representation caches for unified-readout analysis |
| `measure_efficiency.py` | Measure inference latency, throughput and memory use |
| `summarize_parameter_sensitivity.py` | Aggregate window, dependency, merge and causal-memory grids |
| `compare_chunking.py` | Compare dependency-aware and dependency-free chunking |
| `controlled_eval.py` | Evaluate controlled graph--text score variants |
| `analyze_audit_cases.py` | Select auditable true-positive, false-positive and false-negative candidates |

## Supplementary utilities

The remaining scripts implement exploratory diagnostics, early-stage
ablation pipelines, plotting helpers and small data-inspection utilities.
They are retained to document the analysis methods but are not required by
the primary reproduction entry point. Generated metrics, tables, figures,
embeddings and checkpoints remain local and are not committed by default.
