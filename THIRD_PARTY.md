# Third-party provenance baselines

The repository implements controlled contrastive comparisons of the specified
learning objectives on shared LF-DualView chunk graphs. Their upstream
checkouts were used as references during development but are not included in
this repository. No implementation is represented as an official upstream
package reproduction.

| Method | Upstream repository | Local reference commit | Redistribution note |
|---|---|---|---|
| ContrastMatcher | <https://github.com/foresthao/ContrastMatcher> | `b4df4eeec26851e27da514d1ff5e790ddea3d381` | No repository-root license was found at the inspected commit; source is not redistributed. The delivered tree also lacked a complete training entry point. |
| Pro-Trap | <https://github.com/xueboQiu/Pro-Trap> | `e681a539de536a9234173b0feae197ebac70172a` | No repository-root license was found at the inspected commit; source is not redistributed. |
| ProvGuard | <https://github.com/anyuan1999/ProvGuard> | `d17bdbe07df8a1455615eb12f251f93aa98aba2e` | No repository-root license was found at the inspected commit; source is not redistributed. |
| STAGE | <https://github.com/zhanglabtools/STAGE> | `73954b44e999e456d494ed3b8316e0824bf54d74` | Separate upstream checkout with its own license; not part of the main contrastive comparison artifact. |

## What this repository provides

- `scripts/run_graph_baselines.py` implements the three contrastive mechanisms
  on the same benign split and graph objects used by the main study.
- `scripts/evaluate_unified_scorers.py` applies identical Mahalanobis and kNN
  readouts and calibration to all representations.

## Runtime note

The inspected Windows DGL 2.2.1 wheel could not load its GraphBolt binary with
the PyTorch 2.11 environment. This runtime incompatibility is one reason the
comparison is implemented independently with PyTorch and PyTorch Geometric.
Readers who need official-package results should reproduce each method in its
own supported environment and use the audit protocol here as the comparison
contract.
