# Who Pays for Privacy? Per-Client Effects of DP in Federated Learning under Non-IID Data

Code and results for my semester paper in Scientific Writing (HS26, University of Basel).

FedAvg with 20 clients is trained on Fashion-MNIST with sample-level DP-SGD (Opacus). Client data is split with a Dirichlet distribution (IID, alpha = 1.0, 0.5, 0.1), and every run is repeated with three seeds. Each client is compared with itself with and without DP, and the clipping of every example is logged per class.

## Setup

Python 3 with the packages in `requirements.txt`.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Fashion-MNIST is downloaded into `data/` on the first run.

## Files

| File | Purpose |
|---|---|
| `data.py` | loading Fashion-MNIST, IID and Dirichlet splits, class skew |
| `model.py` | small CNN (two conv layers, no batch norm) |
| `fedavg.py` | FedAvg with DP-SGD: fixed clipping, adaptive quantile clipping, clipping without noise |
| `run.py` | one training run, writes `results/<name>.json` and `.txt` |
| `run_grid.py` | main grid: 4 alpha x 4 epsilon x 3 seeds = 48 runs |
| `run_adaptive.py` | adaptive clipping runs (median, and gamma = 0.9 with `--quantile 0.9`) |
| `run_review.py` | clipping-only runs, adaptive runs at eps = 8, eps = 4 repeat with clipping-factor logging |
| `analyze.py` | RQ1-RQ3 analysis and figures |
| `analyze_adaptive.py` | RQ4: fixed vs adaptive clipping |
| `analyze_review.py` | clipping only vs DP, clipping severity, partial correlations |
| `summary.py`, `report.py` | result tables |
| `plot_splits.py` | class composition of the clients |

## Reproducing the results

A single run:

```
python run.py --alpha 0.1 --epsilon 4 --seed 0
```

All runs used in the paper:

```
python run_grid.py
python run_adaptive.py
python run_adaptive.py --quantile 0.9
python run_review.py
```

Analysis and figures from the saved results (no training needed):

```
python analyze.py
python analyze_adaptive.py
python analyze_review.py
python summary.py
python plot_splits.py
```

Text output goes to `results/analysis*.txt` and `results/summary.txt`, figures to `figures/`.

## Settings

| Parameter | Value |
|---|---|
| Clients | 20, all in every round |
| Rounds / local epochs | 30 / 1 |
| Optimiser | SGD, learning rate 0.05 |
| Expected batch size | 64 (Poisson sampling) |
| Clipping | fixed C = 1.0, or adaptive with gamma = 0.5 / 0.9 |
| Privacy | epsilon = inf, 8, 4, 1; delta = 1e-5 (RDP accountant) |
| Heterogeneity | IID, alpha = 1.0, 0.5, 0.1 |
| Seeds | 0, 1, 2 |

## Result files

Names follow `alpha-<a>_eps-<e>_seed-<s>_r30<suffix>.json`:

| Suffix | Runs |
|---|---|
| none | main grid, fixed C = 1.0 |
| `_cliponly` | clipping at C = 1.0 without noise (not private) |
| `_sev` | eps = 4 repeat with clipping-factor logging, same accuracies as the main grid |
| `_adaptive_v2` | adaptive median clipping |
| `_adaptive-q0.9_v2` | adaptive clipping with gamma = 0.9 |
| `_adaptive`, `_adaptive-q0.9` | earlier adaptive runs with the original noise split of Andrew et al., kept for reference |

The `_v2` runs split the noise between gradients and the clipped-count estimate as sigma_grad = (sigma^-2 - sigma_b^-2)^(-1/2). With Poisson sampling the count has sensitivity 1, so the formula from Andrew et al. (Theorem 1) slightly overspends the budget. The earlier runs spent about 6 to 10% more than the stated epsilon. Only the `_v2` runs are used in the analysis.

## Main findings

- With fixed C = 1.0, most of the accuracy cost of DP comes from clipping: runs with clipping and no noise lose almost as much as DP.
- Heterogeneity barely changes the global drop (18 to 22 pp) but raises the drop of the worst 10% of clients (20 to 33 pp).
- A client's class skew does not predict how much it loses, only how much the losses vary.
- Rare classes on a client are clipped much more often, but this hardly explains the client's loss on them once class difficulty is controlled for.
- Adaptive median clipping nearly halves the cost of DP at eps = 8. Clipping less (gamma = 0.9) or stronger privacy makes training collapse.
