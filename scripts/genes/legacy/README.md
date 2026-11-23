# Legacy genes experiments (not used in the paper)

Earlier versions of the genes experiment, kept so that old outputs can be
regenerated. The paper's experiment is the colour-MNIST pipeline one folder
up (see `../README.md`).

| File | What it was |
|---|---|
| `make_dataset.py` | Synthetic stand-in: `I_1`, `I_2` are 8/16/32-bit binary vectors (three defect bits + a codeword). Used for the width study that motivated the autoregressive output head. Writes `dat/genes/<regime>/`. |
| `make_image_dataset.py` | First MNIST version, with slant / thin / blurry defects and straighten / thicken / sharpen genes. Replaced by the colour version (slant / colour / number). Writes `dat/genes_mnist/<regime>/`. |
| `merge_directions.py` | Rebuilds a combined max/min result from a maximise run and a separately run minimise run. Only needed for the paper's Regime C runs, where four minimise halves were retrained separately (see `../README.md`, "Provenance"). |
| `summarize.py` | Generic per-run summary of a `run_reinforce_genes.sh` experiment (learned vs true intervals, committed gene orderings). Superseded by `../evaluate.py` for the colour experiment. |

`make_dataset.py` (binary) output trains with `../run_reinforce_genes.sh`
directly, using its defaults (`DATA_ROOT=dat/genes/<REGIME>`).
