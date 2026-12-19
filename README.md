# LF-DualView

LF-DualView is research software for dependency-preserving graph--text anomaly
ranking in security provenance data. It constructs graph and text views over
the same chunk event IDs, learns a contrastive alignment without attack
labels, and scores deviation from a benign joint normal state with a causal
temporal residual.

This public repository contains code and protocol documentation only. It
excludes generated evaluation figures and tables, raw telemetry, model
weights and checkpoints.

## Repository structure

| Path | Description |
|---|---|
| `lf_dualview/` | Python package for data adapters, chunking, encoders, models, training and metrics |
| [scripts/](scripts/README.md) | Reproduction entry points, preprocessing, audits and controlled comparisons |
| `configs/` | Dataset and evaluation configurations |
| `tests/` | Dataset-free unit and pipeline regression tests |
| `EXPERIMENT_PROTOCOL.md` | Analysis units, metrics, controls and evaluation design |
| `THIRD_PARTY.md` | Upstream contrastive-method references and redistribution notes |

The source distribution is named `lf-dualview`; the Python import package is
`lf_dualview`, since Python package names cannot contain a hyphen.

## Installation

The recorded environment uses Python 3.12 and PyTorch 2.11 on an NVIDIA GPU.
CPU-only machines can run the dataset-free tests but are not expected to run
the full experiment workflow within the recorded compute budget.

```bash
conda env create -f environment.yml
conda activate lf-dualview
python -m pip install -e . --no-deps
pytest -q
```

For another platform, install the appropriate PyTorch build first and then
install the remaining dependencies from `requirements.txt`.

The default text encoder is `sentence-transformers/all-MiniLM-L6-v2`.
Offline runs require a local copy of the model. The dataset-free tests use the
deterministic hashing backend and do not download model weights.

## Data

Raw DARPA Transparent Computing telemetry and official entity annotations are
not redistributed by this repository. Obtain CADETS, THEIA and TRACE under
their original data-distribution terms and place them in the following local
layout:

```text
data/
  raw/
    cadets/
    theia/
    trace/
  Ground_Truth/
```

The evaluation label marks an event positive only when its subject UUID is an
officially annotated malicious entity. File and flow annotations are excluded
because long-lived objects create broad benign overlap. The audited fitting,
calibration and test intervals are defined in
[`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md).

## Running the code

Processed graphs, checkpoints, embeddings and raw score runs are large derived
artifacts and are not stored in Git. By default the reproduction driver writes
them below the ignored directory `work/reproduction/`. Set
`LF_DUALVIEW_WORK_ROOT` to use another local or attached volume.

Linux or macOS:

```bash
export LF_DUALVIEW_WORK_ROOT=/path/to/large-work-directory
python scripts/run_reproduction.py --help
python scripts/run_reproduction.py
```

Windows PowerShell:

```powershell
$env:LF_DUALVIEW_WORK_ROOT = "<large-work-directory>"
python scripts/run_reproduction.py --help
python scripts/run_reproduction.py
```

The driver validates completed outputs and skips finished stages. An
interrupted run can therefore be resumed with the same command. Inspect its
state and artifact counts with:

```bash
python scripts/check_reproduction_progress.py
```

Generated results remain local unless the user chooses to publish them
separately. The repository does not ship scores, derived embeddings or trained
checkpoints.

## Evaluation design

The primary analysis unit is the dependency-preserving chunk. The implemented
protocol covers:

- benign fitting and disjoint benign calibration intervals;
- attack-label-free model fitting, calibration and scoring;
- AUC-ROC, AUC-PR and fixed-false-positive-rate recall;
- within-window and macro per-window temporal analysis;
- entity-identifier masking, entity-disjoint subsets and
  leave-one-entity-out refitting;
- paired component controls and common-scorer baseline comparisons;
- chunk-size, window, dependency-threshold, merge-interval and causal-memory
  sensitivity;
- inference latency, memory use and fixed-alert-budget operation.

See [`scripts/README.md`](scripts/README.md) for the complete list of entry
points and protocol-audit scripts.

## Scope

The score requires no attack labels, but it does require benign fitting and
calibration intervals. It is therefore an attack-label-free one-class setting,
not fully unsupervised learning.

ContrastMatcher, Pro-Trap and ProvGuard are implemented as controlled
contrastive mechanisms on shared chunk graphs. The software does not claim an
official-package reproduction of those systems. Their upstream repositories,
reference commits and redistribution status are documented in
[`THIRD_PARTY.md`](THIRD_PARTY.md).

## License and citation

The software is released under the MIT License. Citation metadata is provided
in [`CITATION.cff`](CITATION.cff). Raw data and third-party materials remain
subject to their respective terms.
