"""Smoke test: verify data is identical across reruns of the same trial
after the pag_main.py seed-ordering fix."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch as T
import pytorch_lightning as pl

from src.pag_main import get_data_seed, get_run_seed, load_dataset


class _Args:
    graph = 'chain'
    synthetic_rows = 10000
    num_vars = 3
    synthetic_seed = 0
    seed = 0
    rerun = 5
    data_path = None
    query_do = 'X=1'
    query_target = 'Z=1'
    validation_depth = 3


def main():
    args = _Args()
    datasets = []
    for r in range(5):
        data_seed = get_data_seed(args, 0)
        run_seed = get_run_seed(args, 0, r)
        pl.seed_everything(data_seed)
        data, _ = load_dataset(args, 0)
        pl.seed_everything(run_seed)
        datasets.append(data)
        a = data.numpy()
        print("rerun={} data_seed={} run_seed={}  P(X=1)={:.4f}  P(Z=1)={:.4f}  hash={}".format(
            r, data_seed, run_seed, (a[:, 0] == 1).mean(), (a[:, 2] == 1).mean(), hash(a.tobytes())
        ))
    identical = all(T.equal(datasets[0], d) for d in datasets[1:])
    print("all 5 reruns produce identical data tensor:", identical)

    # Sanity check: back-to-back identical calls.
    print()
    print("--- back-to-back calls with seed_everything(0) only ---")
    pl.seed_everything(0)
    d1, _ = load_dataset(args, 0)
    pl.seed_everything(0)
    d2, _ = load_dataset(args, 0)
    print("back-to-back identical:", T.equal(d1, d2))


if __name__ == '__main__':
    main()
