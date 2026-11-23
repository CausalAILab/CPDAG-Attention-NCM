#!/usr/bin/env python
"""Generate the synthetic 'genes' datasets (dummy stand-in for the MNIST repair task).

Story
-----
I_1 is a digit with up to three defects (rotated, thin, blurry). Three
genes each track one defect type and repair it:
    X = straighten (rotated),  Y = thicken (thin),  Z = sharpen (blurry).
I_2 is the repaired digit and R says whether it is good (1) or bad (0).
The genes also regulate each other along a hidden ordering, which is the
only thing the X -- Y -- Z edges in dat/cg/genes_equiv.cg leave open.

Layout (binary; I_1 and I_2 are 8-dim, everything else scalar)
    I_1 = [d_rot, d_thin, d_blur, c_0..c_4]   defects + digit-class codeword
    I_2 = [e_rot, e_thin, e_blur, c_0..c_4]   remaining defects + same codeword
The codeword is one of four fixed 5-bit patterns: it makes the 8 bits
dependent (like an image) and is carried from I_1 to I_2 unchanged. It
is independent of the defects, the genes and R.

Mechanism (true ordering Z -> X -> Y, Z -> Y)
    d_k ~ Bern(prev_k)
    Z ~ Bern(sig(base + track * d_blur))
    X ~ Bern(sig(base + track * d_rot  + reg_zx * Z))
    Y ~ Bern(sig(base + track * d_thin + reg_zy * Z + reg_xy * X))
    e_k ~ Bern(1 - eff_k * gene_k) if d_k else Bern(new)
    R ~ Bern(noise + (1 - 2 * noise) * prod_k (1 - sev_k)^{e_k})
R depends on the genes only through I_2. (The model is NOT told this:
genes_equiv.cg also allows X -> R, Y -> R, Z -> R.)

Ground truth
------------
For each gene g the candidate values of P(R=1 | do(g=v)) are the parent
adjustments  sum_{i1, s} P(R=1 | g=v, i1, s) P(i1, s),  one per subset s
of the other two genes (the four valid parent sets of g). They are
computed exactly from the mechanism (no sampling); lower / upper are
the min / max. Adjusting for I_1 equals adjusting for its three defect
bits because the codeword is independent of everything else.

Output: one folder per trial under <out-root>/<regime>/ in the
paper-bound layout read by --load-paper-bound-dataset
    graph=genes-n_samples=<N>-dim=8-trial_index=<i>/
        genes_dat.th  genes_ground_truth_bounds.json  genes_data_metadata.json
Trials share the mechanism and differ only in the sample seed.
"""
import argparse
import itertools
import json
import os

import numpy as np

GENES = ('X', 'Y', 'Z')
DEFECTS = ('rot', 'thin', 'blur')   # defect k is repaired by GENES[k]
TRUE_ORDER = ('Z', 'X', 'Y')
CODEWORDS = np.array([
    [0, 0, 0, 0, 0],
    [1, 1, 1, 0, 0],
    [0, 0, 1, 1, 1],
    [1, 1, 0, 1, 1],
], dtype=np.uint8)
DIM = 3 + CODEWORDS.shape[1]


def codewords(dim):
    """Digit-class codewords for I_1 / I_2 of width ``dim`` (3 defect bits + codeword).

    dim=8 uses the fixed 4-word table above. Wider layouts carry more
    classes -- 16 at dim=16, 64 at dim=32 -- drawn once from a fixed seed.
    """
    if dim == DIM:
        return CODEWORDS
    if dim < DIM:
        raise ValueError("dim must be at least {}.".format(DIM))
    n_classes = 4 ** max(1, int(np.log2(dim)) - 2)
    rng = np.random.RandomState(1000 + dim)
    while True:
        table = rng.randint(0, 2, size=(n_classes, dim - 3)).astype(np.uint8)
        if len(np.unique(table, axis=0)) == n_classes:
            return table

_COMMON = dict(base=-0.5, track=1.5, eff=(0.9, 0.9, 0.9), new=0.02, noise=0.03,
               reg_zx=-2.0, reg_zy=2.0, reg_xy=-2.0)
REGIMES = {
    # Rotation is common and severe: straightening wins under every ordering.
    'identifiable': dict(prev=(0.6, 0.25, 0.25), sev=(0.9, 0.3, 0.3), **_COMMON),
    # Three comparable defects: the best gene depends on the ordering.
    'ambiguous': dict(prev=(0.4, 0.4, 0.4), sev=(0.7, 0.7, 0.7), **_COMMON),
}


def _sig(t):
    return 1.0 / (1.0 + np.exp(-t))


def _gene_probs(p, d, x, z):
    pz = _sig(p['base'] + p['track'] * d[2])
    px = _sig(p['base'] + p['track'] * d[0] + p['reg_zx'] * z)
    py = _sig(p['base'] + p['track'] * d[1] + p['reg_zy'] * z + p['reg_xy'] * x)
    return px, py, pz


def exact_joint(p, do=None):
    """Joint over (d_rot, d_thin, d_blur, X, Y, Z, e_rot, e_thin, e_blur, R).

    ``do`` maps a gene name to a clamped value (mutilated mechanism).
    The codeword is left out: it is independent of all ten coordinates.
    """
    do = do or {}
    J = np.zeros([2] * 10)
    for d in itertools.product([0, 1], repeat=3):
        pd = np.prod([p['prev'][k] if d[k] else 1 - p['prev'][k] for k in range(3)])
        for x, y, z in itertools.product([0, 1], repeat=3):
            px, py, pz = _gene_probs(p, d, x, z)
            pg = 1.0
            for name, val, prob in (('X', x, px), ('Y', y, py), ('Z', z, pz)):
                if name in do:
                    pg *= 1.0 if val == do[name] else 0.0
                else:
                    pg *= prob if val else 1 - prob
            g = (x, y, z)
            for e in itertools.product([0, 1], repeat=3):
                pe = 1.0
                for k in range(3):
                    p1 = (1 - p['eff'][k] * g[k]) if d[k] else p['new']
                    pe *= p1 if e[k] else 1 - p1
                good = np.prod([(1 - p['sev'][k]) if e[k] else 1.0 for k in range(3)])
                pr = p['noise'] + (1 - 2 * p['noise']) * good
                J[d + g + e + (1,)] = pd * pg * pe * pr
                J[d + g + e + (0,)] = pd * pg * pe * (1 - pr)
    return J


_AX = {'X': 3, 'Y': 4, 'Z': 5}


def parent_adjusted(J, gene, val, others):
    """sum_{d, s} P(R=1 | gene=val, d, s) P(d, s) with s = ``others``.

    Returns (estimate, smallest P(gene=val, d, s) stratum).
    """
    keep = sorted([0, 1, 2] + [_AX[o] for o in others] + [_AX[gene], 9])
    M = J.sum(axis=tuple(a for a in range(10) if a not in keep))
    M = np.moveaxis(M, keep.index(_AX[gene]), -2)   # (..., gene, R)
    p_ds = M.sum(axis=(-1, -2))
    stratum = M[..., int(val), :].sum(-1)
    cond = M[..., int(val), 1] / stratum
    return float((cond * p_ds).sum()), float(stratum.min())


def adjustment_key(others):
    # Matches GraphConfig.adjustment_entry_key: names joined by '_'.
    return "_".join(('I_1',) + tuple(others))


def bounds_from_joint(joint):
    """Parent-adjustment bounds for every gene from a joint builder.

    ``joint(do=None)`` returns the 10-axis table of ``exact_joint``;
    ``joint(do={gene: val})`` the same under that intervention.
    """
    J = joint()
    metrics = {'true_P(R=1)': float(J[..., 1].sum())}
    events = {}
    candidates = {}
    min_stratum = 1.0
    for gene in GENES:
        others_all = [o for o in GENES if o != gene]
        true_pa = TRUE_ORDER[:TRUE_ORDER.index(gene)]
        for val in (0, 1):
            suffix = "P(R=1 | do({}={}))".format(gene, val)
            marg = J.sum(axis=tuple(a for a in range(10) if a not in (_AX[gene], 9)))
            metrics["true_P(R=1 | {}={})".format(gene, val)] = float(marg[val, 1] / marg[val].sum())
            vals = {}
            for r in range(len(others_all) + 1):
                for others in itertools.combinations(others_all, r):
                    est, stratum = parent_adjusted(J, gene, val, others)
                    vals[others] = est
                    min_stratum = min(min_stratum, stratum)
                    metrics["true_adjusted_{}_{}".format(adjustment_key(others), suffix)] = est
            truth = float(joint(do={gene: val})[..., 1].sum())
            true_key = tuple(o for o in others_all if o in true_pa)
            if abs(truth - vals[true_key]) > 1e-9:
                raise AssertionError(
                    "do-truth {} != true-parent adjustment {} for {}".format(
                        truth, vals[true_key], suffix))
            metrics["true_do_{}".format(suffix)] = truth
            lo = min(vals, key=vals.get)
            hi = max(vals, key=vals.get)
            events[json.dumps({gene: val}, separators=(',', ':'))] = {
                'query': suffix,
                'lower': vals[lo], 'upper': vals[hi], 'gap': vals[hi] - vals[lo],
                'lower_key': "true_adjusted_{}_{}".format(adjustment_key(lo), suffix),
                'upper_key': "true_adjusted_{}_{}".format(adjustment_key(hi), suffix),
                'truth': truth,
            }
            candidates[(gene, val)] = vals

    # Which gene is best (do(g=1)) under each of the six orderings.
    best_by_order = {}
    for order in itertools.permutations(GENES):
        trip = {}
        for gene in GENES:
            pa = set(order[:order.index(gene)])
            key = tuple(o for o in GENES if o != gene and o in pa)
            trip[gene] = candidates[(gene, 1)][key]
        best_by_order["".join(order)] = max(trip, key=trip.get)

    return {
        'bounds_by_treatment_event': events,
        'metrics': metrics,
        'best_gene_by_ordering': best_by_order,
        'true_ordering': "".join(TRUE_ORDER),
        'min_adjustment_stratum_prob': min_stratum,
    }


def ground_truth(p, n_classes=len(CODEWORDS)):
    gt = bounds_from_joint(lambda do=None: exact_joint(p, do))
    # Exact entropy (nats): the ten mechanism coordinates + the codeword.
    J = exact_joint(p)
    nz = J[J > 0]
    gt['exact_entropy_nats'] = float(-(nz * np.log(nz)).sum() + np.log(n_classes))
    return gt


def sample(p, n, seed, code_table=CODEWORDS):
    import torch as T
    rng = np.random.RandomState(seed)
    d = (rng.rand(n, 3) < np.asarray(p['prev'])).astype(np.float64)
    z = (rng.rand(n) < _sig(p['base'] + p['track'] * d[:, 2])).astype(np.float64)
    x = (rng.rand(n) < _sig(p['base'] + p['track'] * d[:, 0] + p['reg_zx'] * z)).astype(np.float64)
    y = (rng.rand(n) < _sig(p['base'] + p['track'] * d[:, 1] + p['reg_zy'] * z
                           + p['reg_xy'] * x)).astype(np.float64)
    g = np.stack([x, y, z], axis=1)
    p_rem = np.where(d > 0, 1 - np.asarray(p['eff']) * g, p['new'])
    e = (rng.rand(n, 3) < p_rem).astype(np.float64)
    good = np.prod(np.where(e > 0, 1 - np.asarray(p['sev']), 1.0), axis=1)
    r = rng.rand(n) < p['noise'] + (1 - 2 * p['noise']) * good
    code = code_table[rng.randint(len(code_table), size=n)]

    def col(a):
        return T.from_numpy(np.asarray(a, dtype=np.uint8).reshape(n, -1))

    return {
        'I_1': col(np.concatenate([d, code], axis=1)),
        'X': col(x), 'Y': col(y), 'Z': col(z),
        'I_2': col(np.concatenate([e, code], axis=1)),
        'R': col(r),
    }


def _empirical_entropy(dat):
    import torch as T
    rows = T.cat([dat[k] for k in ('I_1', 'X', 'Y', 'Z', 'I_2', 'R')], dim=1).numpy()
    counts = np.unique(rows, axis=0, return_counts=True)[1].astype(np.float64)
    q = counts / counts.sum()
    return float(-(q * np.log(q)).sum()), int(len(counts))


def _empirical_candidate_error(dat, gt):
    """Max |plug-in - exact| over the do(g=1) candidates, as a sample check."""
    cols = {'X': dat['X'][:, 0].numpy(), 'Y': dat['Y'][:, 0].numpy(), 'Z': dat['Z'][:, 0].numpy()}
    d = dat['I_1'][:, :3].numpy().astype(np.int64)
    r = dat['R'][:, 0].numpy().astype(np.float64)
    d_id = d[:, 0] * 4 + d[:, 1] * 2 + d[:, 2]
    worst = 0.0
    for gene in GENES:
        others_all = [o for o in GENES if o != gene]
        for k in range(len(others_all) + 1):
            for others in itertools.combinations(others_all, k):
                sid = d_id.copy()
                for o in others:
                    sid = sid * 2 + cols[o]
                est = 0.0
                for s in np.unique(sid):
                    in_s = sid == s
                    hit = in_s & (cols[gene] == 1)
                    if hit.any():
                        est += r[hit].mean() * in_s.mean()
                exact = gt['metrics']["true_adjusted_{}_P(R=1 | do({}=1))".format(
                    adjustment_key(others), gene)]
                worst = max(worst, abs(est - exact))
    return worst


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--regime', default='all', choices=['all'] + sorted(REGIMES))
    parser.add_argument('--n-samples', type=int, default=100000)
    parser.add_argument('--trials', type=int, default=3,
                        help="number of trials (sample seeds) per regime")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dim', type=int, default=DIM,
                        help="width of I_1 and I_2 (3 defect bits + class codeword)")
    parser.add_argument('--out-root', default=os.path.join(repo_root, 'dat', 'genes'))
    args = parser.parse_args()
    code_table = codewords(args.dim)

    import torch as T
    regimes = sorted(REGIMES) if args.regime == 'all' else [args.regime]
    for regime in regimes:
        p = REGIMES[regime]
        gt = ground_truth(p, n_classes=len(code_table))
        print("== regime '{}' dim {} ({} classes)".format(regime, args.dim, len(code_table)))
        for gene in GENES:
            ev = gt['bounds_by_treatment_event'][json.dumps({gene: 1}, separators=(',', ':'))]
            print("  {}: [{:.4f}, {:.4f}]  width {:.4f}  truth {:.4f}".format(
                ev['query'], ev['lower'], ev['upper'], ev['gap'], ev['truth']))
        print("  best gene by ordering: {}".format(gt['best_gene_by_ordering']))
        print("  thinnest adjustment stratum: {:.5f}   exact entropy: {:.4f} nats".format(
            gt['min_adjustment_stratum_prob'], gt['exact_entropy_nats']))
        for trial in range(args.trials):
            seed = args.seed + trial
            dat = sample(p, args.n_samples, seed, code_table)
            out_dir = os.path.join(
                args.out_root, regime,
                "graph=genes-n_samples={}-dim={}-trial_index={}".format(args.n_samples, args.dim, trial))
            os.makedirs(out_dir, exist_ok=True)
            T.save(dat, os.path.join(out_dir, 'genes_dat.th'))
            with open(os.path.join(out_dir, 'genes_ground_truth_bounds.json'), 'w') as fp:
                json.dump(gt, fp, indent=2, sort_keys=True)
            h_emp, n_states = _empirical_entropy(dat)
            metadata = {
                'graph': 'genes', 'generator': 'scripts/genes/make_dataset.py',
                'regime': regime, 'params': p, 'n_samples': args.n_samples, 'dim': args.dim,
                'trial_index': trial, 'sample_seed': seed,
                'v_sizes': {k: int(v.shape[1]) for k, v in dat.items()},
                'empirical_entropy_nats': h_emp, 'occupied_states': n_states,
            }
            with open(os.path.join(out_dir, 'genes_data_metadata.json'), 'w') as fp:
                json.dump(metadata, fp, indent=2, sort_keys=True)
            print("  trial {}: {} rows, {} occupied states, empirical entropy {:.4f},"
                  " max plug-in candidate error {:.4f} -> {}".format(
                      trial, args.n_samples, n_states, h_emp,
                      _empirical_candidate_error(dat, gt), out_dir))


if __name__ == '__main__':
    main()
