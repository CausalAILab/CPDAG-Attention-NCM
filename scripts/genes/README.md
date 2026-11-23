# Decision-making from images (colour-MNIST genes experiment)

Code for Sec. 5.3 ("Decision-making from images") and its appendix.

**Task.** A cell is imaged (`I_1`). Three genes `X, Y, Z` respond to the cell
and inhibit one another in an unknown order. The active genes alter the cell,
which is imaged again (`I_2`) and scored healthy or not (`R`). From
observational samples of `(I_1, X, Y, Z, I_2, R)`, decide which genes to
activate to maximise `P(R = 1)`. MNIST digits stand in for cells, so the true
effect of every intervention can be computed.

**Graph.** The input graph `dat/cg/genes_equiv.cg` has `I_1 -> {X, Y, Z} -> I_2 -> R`
and `I_1 -> I_2`, the undirected triangle `X - Y - Z`, and the edges
`X, Y, Z -> R`. The `X, Y, Z -> R` edges are allowed but absent in the truth.
The graph is compatible with six DAGs, one per gene ordering, and the true
order is `Z -> X -> Y`. The intervention graphs `genes_do{x,y,z,xy,xz,yz,xyz}`
are registered in `src/pag/graphs.py`.

**True mechanism** (Regime C):
- **Defects.** A digit `I_1` may be slanted (prob. 0.8), drawn red instead of
  green (0.5), or show a low number 0–4 (0.4).
- **Genes.** Each gene fires with prob. 0.92 when its defect is present and
  0.12 when it isn't, and each gene that already fired lowers this.
  - `X` straightens the digit. It also makes an upright digit lean back, a mild harm.
  - `Y` swaps red and green, so it turns a green digit red, a full harm.
  - `Z` replaces a low digit `d` with a new digit `d + 5`. It never harms.
- **Outcome.** Each defect left in `I_2` lowers `P(R = 1)`.

`mechanism.py` and the `make_color_dataset.py` docstring have the details.

## Files

| Stage | File | What it does |
|---|---|---|
| shared | `mechanism.py` | Gene and outcome model, the truncated factorisation per gene ordering, and the exact bounds |
| shared | `mnist_ops.py` | MNIST download, Morpho-MNIST stroke operations, slant measurement, the digit classifier |
| 0. regime selection | `select_regime.py` | Grid search that chose the Regime C parameters |
| 1. data generation | `make_color_dataset.py` | Renders the dataset and its gold-standard bounds |
| 2. image codes | `encode_images.py` | Trains the 16-bit binary autoencoder and writes the encoded dataset |
| 3. method training | `run_color_experiment.sh` | Encodes (if needed), then queues every gene set over the GPUs |
| | `run_reinforce_genes.sh` | Trains the max and min E-NCM for a list of gene sets |
| 4. evaluation | `evaluate.py` | Decision and regret table, learned vs true bounds, structure check, LaTeX tables |
| | `plot_dgp_figure.py` | The data-generating-process figure |
| | `plot_policies.py` | Ranges and example digits for each policy's choice (diagnostic) |
| | `sweep_policies.py` | Robustness study over 3,000 random mechanisms per family (appendix table) |
| | `legacy/` | Earlier versions, not used in the paper (see `legacy/README.md`) |

## Environments

- **Data generation** (`make_color_dataset.py`) needs Morpho-MNIST and scikit-image:
  `~/.venvs/genes-datagen/bin/python`, which has numpy, scipy, scikit-image,
  morphomnist and CPU torch.
- **Everything else** uses `~/NCM-Disco/.ncm/bin/python`, which has torch with
  CUDA and pytorch-lightning. Training jobs run through `/local/eb/bin/cap`
  inside `run_reinforce_genes.sh`.
- `plot_dgp_figure.py` uses the Lato font from `~/.local/share/fonts/lato`.

All commands below are run from the repository root.

## Reproducing the paper

### 0. Regime selection (no training)

```bash
~/NCM-Disco/.ncm/bin/python scripts/genes/select_regime.py
```

This searches 10,125 parameter settings using exact bounds from the mechanism
(no images). It keeps the settings where all three of these hold:
- the cautious choice truly helps;
- the optimistic choice is truly worse than the cautious one;
- the naive choice is truly worse than doing nothing.

946 settings pass. Regime C is the 4th-ranked one, `p = (0.8, 0.5, 0.4)`,
`s = (0.9, 0.9, 0.5)`, `h = 0.1`, picked by hand among the top candidates. It
makes the same choices as #1–#3, but its naive policy loses more. See
"Seeds and selection" below.

### 1. Data generation

```bash
~/.venvs/genes-datagen/bin/python scripts/genes/make_color_dataset.py --regime story --workers 24
```

This writes 100,000 rows with seed 0 to
`dat/genes_color/story/graph=genes_color-n_samples=100000-trial_index=0/`:
- `genes_color_data.npz`: the images, genes and `R`, plus `hidden_*` columns
  used only for the ground truth and the figures;
- `genes_color_ground_truth_bounds.json`: the gold-standard bounds and true
  value for every gene set, plus the naive observed rate;
- `genes_color_data_metadata.json`: the parameters, seed and firing statistics;
- `preview.png` and `gene_settings.png`: visual checks.

On first use, the script downloads MNIST to `dat/mnist_raw/` and trains the
digit classifier, which is cached as `dat/mnist_raw/digit_classifier.pt`
(98.4% test accuracy).

**Gold standard.** For every row, `I_2` is rendered and measured under all
eight gene settings. Each gene set then gets one value per gene ordering from
the truncated factorisation over the measured defects of `I_1`. The bounds are
the min and max over the six orderings. The value under the true ordering is
checked against direct simulation of the mechanism (to 1e-9).

### 2–3. Image codes and method training

```bash
REGIME=story GPUS="6 6 7 7" PYBIN=~/NCM-Disco/.ncm/bin/python \
  bash scripts/genes/run_color_experiment.sh
```

1. **Codes.** If they don't exist yet, `encode_images.py` trains the 16-bit
   autoencoder (20 epochs) and writes
   `dat/genes_color_code16/story/graph=genes-n_samples=100000-dim=16-trial_index=0/`.
   - The codes are trained to reconstruct both images and to predict
     *observed* variables only: genes from `code(I_1)`, `R` from
     `code(I_1)` plus the genes, `R` from `code(I_2)`, and genes from both codes.
   - The true defects are used only for the probe accuracies it prints and
     stores in `genes_data_metadata.json`.
2. **Training.** For each of the seven gene sets, `run_reinforce_genes.sh`
   trains a maximising and a minimising attention E-NCM with:
   - the parent-set structure policy and an autoregressive output head;
   - an NLL threshold of the running minimum plus slack;
   - freezing allowed after 60 epochs, followed by 30 epochs with the mask fixed.

   Each queue in `GPUS` runs its gene sets one after another, and an id can
   repeat to run two queues on one GPU. The results go to
   `out/color_story_code16/genes_do<set>/trial=0/0/finalvalidation_result.json`.
   They hold `max_*` and `min_*` keys: the learned bounds and the frozen masks.
   - **Checkpoint selection:** the reported checkpoint is the best one after
     freezing by validation NLL.
   - **Ground truth:** the true bounds are read only for logging.

**Provenance of the paper's runs.** Four minimise halves (`X`, `Y`, `Z`,
`X+Y`) were moved to other GPUs mid-run. They were retrained from scratch, with
the same seed and settings, into `out/color_story_code16_min`, then merged:

```bash
~/NCM-Disco/.ncm/bin/python scripts/genes/legacy/merge_directions.py out/color_story_code16 out/color_story_code16_min
```

### 4. Evaluation

```bash
D=dat/genes_color/story/graph=genes_color-n_samples=100000-trial_index=0
P=~/NCM-Disco/.ncm/bin/python

$P scripts/genes/evaluate.py $D out/color_story_code16 --latex out/genes_color_results
$P scripts/genes/plot_dgp_figure.py $D out/genes_color_results/dgp_story.pdf --no-letters
$P scripts/genes/sweep_policies.py                       # -> out/genes_sweep/summary.json
```

`evaluate.py` prints, for each training seed:
- each policy's choice, its true value and its regret against the oracle;
- learned vs true bounds for every gene set;
- the bound-error summaries;
- whether each frozen mask's gene ordering attains its end of the true bound.

With `--latex` it also writes `table_decisions.tex` (main paper) and
`table_bounds.tex` (appendix).

| Paper item | Source |
|---|---|
| Decision and regret table (main) | `evaluate.py` → `table_decisions.tex` |
| Learned vs true bounds (appendix) | `evaluate.py` → `table_bounds.tex` |
| MAE 0.034, upward bias +0.037 on sets with `X` or `Y`, 10 of 12 structures | `evaluate.py` printout |
| Probe accuracies of the codes | `genes_data_metadata.json` in the codes folder, or the encode log |
| Firing rates (92% / 73% / 38% / 12%), `P(R = 1) = 0.700` | `genes_color_data_metadata.json` (`stats`) and `mechanism.py` |
| DGP figure | `plot_dgp_figure.py` |
| Robustness table (appendix) | `sweep_policies.py` → `out/genes_sweep/summary.json` |
| Choice of Regime C | `select_regime.py` |

## Seeds and selection

| What | Seed / selection | Where it is set | Paper |
|---|---|---|---|
| Regime parameters | Grid search (deterministic), then a hand pick among the top candidates | `select_regime.py`, `REGIMES['story']` in `make_color_dataset.py` | Regime C = #4 of 946 |
| Dataset sampling | `--seed` (digits, defects, gene / `R` noise, fresh digits); trial `t` uses `seed + t` | `make_color_dataset.py` | seed 0, one trial |
| Digit classifier | `torch.manual_seed(0)`, trained once and cached | `mnist_ops.load_classifier` | `dat/mnist_raw/digit_classifier.pt` |
| Autoencoder | `torch.manual_seed(0)`; cuDNN determinism not enforced | `encode_images.py` | `dat/genes_color_code16` |
| Method training | `seed + trial × RERUN + rerun` (`--seed 0`): train/val split (90/10), initialisation, batches, structure sampling | `src/pag_main.py` (`get_run_seed`) | one seed (rerun 0) per gene set and direction |
| Robustness sweep | `RandomState(seed + k)`: colour family k = 0, general family k = 1 | `sweep_policies.py --seed 0` | 3,000 draws each |
| Gold standard | Exact (no sampling) | `mechanism.py` | — |

- **One training seed, not a best-of-N.** The paper reports one training seed
  and one dataset for Regime C, and no seeds were tried and discarded. The
  regime itself *was* chosen by search, as above. That's why the appendix adds
  the robustness sweep over random mechanisms, which uses exact bounds rather
  than training.
- **Adding seeds.** To add training seeds 1 and 2 next to the existing run:
  ```bash
  REGIME=story RERUN=3 GPUS="6 6 7 7" PYBIN=~/NCM-Disco/.ncm/bin/python bash scripts/genes/run_color_experiment.sh
  ```
  Existing runs are skipped, and the logs get a `_rerun3` suffix so the seed-0
  logs are kept. `evaluate.py` then reports every seed, plus the mean and spread
  of each policy's regret.
- **Other regimes.** Two earlier regimes, `identifiable` (A) and `ambiguous`
  (B), are still in `make_color_dataset.py`. They were trained
  (`out/color_identifiable_code16`, `out/color_ambiguous_code16`) but aren't
  reported. With the cautious policy they also have zero regret (renumber in A,
  doing nothing in B).
