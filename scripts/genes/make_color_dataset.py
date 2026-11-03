#!/usr/bin/env python
"""Generate the colour MNIST 'genes' datasets: slant, colour and digit number.

Same graph and gene mechanism as make_image_dataset.py, with different
features. I_1 and I_2 are 28x28 RGB digits:

    I_1 -> {X, Y, Z} -> I_2 -> R,   X -- Y -- Z unoriented

    I_1   an MNIST digit, standardised (upright, fixed stroke thickness),
          possibly slanted, drawn in red or green.
    c(I)  indicators MEASURED from an image:
              slanted, red, low number (0-4)     (the bad states)
              leans back                         (over-straightened)
          The number is read by a small CNN trained on MNIST.
    genes X = straighten, Y = recolour, Z = renumber. Each tracks its own
          bad state in I_1 and is suppressed by earlier active genes
          (true ordering Z -> X -> Y, Z -> Y), exactly as in
          make_image_dataset.py.
    I_2   I_1 after the active genes act:
              X applies a fixed counter-lean   (slanted -> upright,
                                                upright -> leans back)
              Y swaps the colour               (red -> green, green -> red)
              Z turns a low digit d into d + 5 (a freshly drawn handwritten
                                                digit, same slant and colour);
                                                high digits are left alone
          So X mildly harms a digit that did not need it, Y fully harms one
          (a green digit turned red is simply red), and Z never harms.
    R     Bern(noise + (1 - 2 * noise) * good(c(I_2))): (1 - sev) per bad
          state, (1 - harm) for leaning back.

The fresh digit drawn by Z is I_2's own randomness: it is independent of
everything else, so there is no hidden common cause.

Ground truth is computed exactly as in make_image_dataset.py: c(I_2) is
measured under all eight gene settings for every row, and each
intervention set gets one candidate value per gene ordering.

Requires numpy, scipy, scikit-image, Morpho-MNIST and torch (CPU is fine).
"""
import argparse
import gzip
import itertools
import json
import os
import urllib.request
import warnings
from multiprocessing import Pool

import numpy as np

import make_dataset as genes
import make_image_dataset as img

warnings.filterwarnings('ignore')
from morphomnist import morpho  # noqa: E402

STANDARD_THICKNESS = 3.2   # px, every base digit
SLANT = img.SLANT          # rad; X applies the opposite lean
TAU_SLANT = img.TAU_SLANT
COLOR_ORDER = ('red', 'green')
COLOR_RGB = {'red': (255, 60, 60), 'green': (60, 220, 60)}
# Same layout as make_image_dataset's code so its ground truth / p_good apply;
# the fifth slot (a second over-correction) is unused here and always 0.
CODE_NAMES = ('slanted', 'red', 'low_number', 'leans_back', 'unused')

_COMMON = dict(base=-2.0, track=4.5, noise=0.03, reg_zx=-1.5, reg_zy=-1.5, reg_xy=-1.5)
REGIMES = {
    # Low numbers are common and very costly: forcing renumber is best under
    # every ordering (naive still picks all three).
    'identifiable': dict(prev=(0.5, 0.5, 0.8), sev=(0.5, 0.5, 0.9), harm=0.3, **_COMMON),
    # Comparable features: anything with recolour is certainly worse than doing
    # nothing; straighten, renumber and both straddle it.
    'ambiguous': dict(prev=(0.6, 0.6, 0.6), sev=(0.7, 0.7, 0.7), harm=0.2, **_COMMON),
    # Slant common and costly, low numbers mild: the cautious choice (best
    # lower bound: straighten) truly helps, the optimistic one (best upper
    # bound: straighten + renumber) does slightly worse than doing nothing,
    # and naive (all three) loses badly while believing it gains.
    'story': dict(prev=(0.8, 0.5, 0.4), sev=(0.9, 0.9, 0.5), harm=0.1, **_COMMON),
}
GENE_COMBOS = img.GENE_COMBOS
FLIP = {'red': 'green', 'green': 'red'}

_MNIST = 'https://ossci-datasets.s3.amazonaws.com/mnist/{}'


def load_mnist(directory, split='train'):
    os.makedirs(directory, exist_ok=True)
    prefix = 'train' if split == 'train' else 't10k'
    out = []
    for kind, offset in (('images-idx3-ubyte.gz', 16), ('labels-idx1-ubyte.gz', 8)):
        path = os.path.join(directory, '{}-{}'.format(prefix, kind))
        if not os.path.isfile(path):
            urllib.request.urlretrieve(_MNIST.format(os.path.basename(path)), path)
        with gzip.open(path, 'rb') as fh:
            out.append(np.frombuffer(fh.read(), np.uint8, offset=offset))
    return out[0].reshape(-1, 28, 28), out[1]


# --------------------------------------------------------------------------
# Digit classifier (measures the number from the pixels)
# --------------------------------------------------------------------------

def _digit_net():
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 32, 3), nn.ReLU(), nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Dropout(0.25), nn.Flatten(), nn.Linear(64 * 12 * 12, 128), nn.ReLU(),
        nn.Dropout(0.5), nn.Linear(128, 10))


def _augment(x, torch):
    """Random slant (either way) and stroke width, so the classifier sees what we render."""
    import torch.nn.functional as F
    n = x.shape[0]
    shear = (torch.rand(n) * 1.4 - 0.7)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 1] = torch.tan(shear)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    thicker = torch.rand(n) < 0.5
    x[thicker] = F.max_pool2d(x[thicker], 3, 1, 1)
    return x


def load_classifier(path, mnist_dir):
    import torch
    net = _digit_net()
    if os.path.isfile(path):
        net.load_state_dict(torch.load(path, map_location='cpu'))
        return net.eval()
    print("  training digit classifier -> {}".format(path), flush=True)
    xs, ys = load_mnist(mnist_dir, 'train')
    x = torch.from_numpy(xs).float().unsqueeze(1) / 255.0
    y = torch.from_numpy(ys.astype(np.int64))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    torch.manual_seed(0)
    for epoch in range(4):
        net.train()
        for idx in torch.randperm(len(x)).split(256):
            loss = torch.nn.functional.cross_entropy(net(_augment(x[idx], torch)), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    xt, yt = load_mnist(mnist_dir, 'test')
    pred = classify(net, xt)
    print("  classifier test accuracy {:.4f}".format((pred == yt).mean()), flush=True)
    torch.save(net.state_dict(), path)
    return net


def classify(net, gray):
    import torch
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(gray)).float().unsqueeze(1) / 255.0
        return np.concatenate([net(b).argmax(1).numpy() for b in x.split(4096)])


# --------------------------------------------------------------------------
# Rendering and measurement
# --------------------------------------------------------------------------

def colorize(stroke, color):
    rgb = np.asarray(COLOR_RGB[color], dtype=float) / 255.0
    return np.clip(stroke[..., None].astype(float) * rgb, 0, 255).astype(np.uint8)


def gray(image):
    return image.max(axis=-1)


def measure_color(image):
    sums = image.reshape(-1, 3).astype(float).sum(0)
    weights = np.array([COLOR_RGB[c] for c in COLOR_ORDER], dtype=float)
    weights /= np.linalg.norm(weights, axis=1, keepdims=True)
    return COLOR_ORDER[int(np.argmax(weights @ sums))]


def measure_slant(stroke):
    m = img.sharp_morph(stroke)
    return float(np.arctan(-morpho.ImageMoments(m.binary_image).horizontal_shear))


def code(slant, color, number):
    return (int(slant > TAU_SLANT), int(color == 'red'), int(number <= 4),
            int(slant < -TAU_SLANT), 0)


def standardise(digit):
    return img._apply(digit, [img.perturb.SetSlant(0.0), img.SetThickness(STANDARD_THICKNESS),
                              img.SetThickness(STANDARD_THICKNESS)])


def _render_i1(args):
    digit, slanted = args
    stroke = standardise(digit)
    if slanted:
        stroke = img._apply(stroke, [img.Lean(SLANT)])
    return stroke, measure_slant(stroke)


def _render_strokes(args):
    """I_2 strokes for every (straighten, renumber) setting that changes this digit."""
    stroke1, slanted1, renumber_possible, fresh_digit = args
    fresh = None
    if renumber_possible:
        fresh = standardise(fresh_digit)
        if slanted1:   # same slant as I_1
            fresh = img._apply(fresh, [img.Lean(SLANT)])
    out = {}
    for x, z in itertools.product((0, 1), (0, 1) if renumber_possible else (0,)):
        s = fresh if z else stroke1
        if x:
            s = img._apply(s, [img.Lean(-SLANT)])
        out[(x, z)] = (s, measure_slant(s))
    return out


def generate(p, digits, labels, net, n, seed, pool, keep_variants=2000):
    rng = np.random.RandomState(seed)
    by_class = [np.where(labels == k)[0] for k in range(10)]
    low = rng.rand(n) < p['prev'][2]
    cls = np.where(low, rng.randint(0, 5, n), rng.randint(5, 10, n))
    base_idx = np.array([by_class[c][rng.randint(len(by_class[c]))] for c in cls])
    slanted = rng.rand(n) < p['prev'][0]
    red = rng.rand(n) < p['prev'][1]
    u_genes, u_r, u_fresh = rng.rand(n, 3), rng.rand(n), rng.rand(n)

    # I_1
    res = pool.map(_render_i1, [(digits[base_idx[i]], bool(slanted[i])) for i in range(n)], chunksize=64)
    stroke1 = np.stack([r[0] for r in res])
    slant1 = np.array([r[1] for r in res])
    color1 = ['red' if red[i] else 'green' for i in range(n)]
    i1 = np.stack([colorize(stroke1[i], color1[i]) for i in range(n)])
    number1 = classify(net, gray(i1))
    c1 = np.array([code(slant1[i], measure_color(i1[i]), number1[i]) for i in range(n)], np.uint8)

    # I_2 strokes under every setting of (straighten, renumber)
    fresh_cls = number1 + 5
    fresh_idx = np.array([by_class[c][int(u_fresh[i] * len(by_class[c]))] if c1[i, 2] else -1
                          for i, c in enumerate(np.minimum(fresh_cls, 9))])
    jobs = [(stroke1[i], bool(c1[i, 0]), bool(c1[i, 2]), digits[fresh_idx[i]] if fresh_idx[i] >= 0 else None)
            for i in range(n)]
    variants = pool.map(_render_strokes, jobs, chunksize=64)
    keys = [(i, k) for i in range(n) for k in variants[i]]
    numbers = classify(net, np.stack([variants[i][k][0] for i, k in keys]))
    number_of = {key: numbers[j] for j, key in enumerate(keys)}

    def i2_for(i, combo):
        x, y, z = combo
        k = (x, z and c1[i, 2])
        return k, (FLIP[color1[i]] if y else color1[i])

    c2_all = np.zeros((n, len(GENE_COMBOS), 5), np.uint8)
    for i in range(n):
        for gi, combo in enumerate(GENE_COMBOS):
            k, color = i2_for(i, combo)
            c2_all[i, gi] = code(variants[i][k][1], color, number_of[(i, k)])

    # genes in the true order Z -> X -> Y, then I_2 and R
    g = np.zeros((n, 3), np.uint8)
    i2 = np.zeros_like(i1)
    for i in range(n):
        z = int(u_genes[i, 2] < genes._gene_probs(p, c1[i], 0, 0)[2])
        x = int(u_genes[i, 0] < genes._gene_probs(p, c1[i], 0, z)[0])
        y = int(u_genes[i, 1] < genes._gene_probs(p, c1[i], x, z)[1])
        g[i] = (x, y, z)
        k, color = i2_for(i, (x, y, z))
        i2[i] = colorize(variants[i][k][0], color)
    p_good_all = np.array([[img.p_good(p, c2_all[i, gi]) for gi in range(len(GENE_COMBOS))] for i in range(n)])
    realised = g[:, 0] * 4 + g[:, 1] * 2 + g[:, 2]
    r = (u_r < p_good_all[np.arange(n), realised]).astype(np.uint8)

    dat = {
        'I_1': i1, 'I_2': i2, 'X': g[:, 0], 'Y': g[:, 1], 'Z': g[:, 2], 'R': r,
        'hidden_mnist_index': base_idx.astype(np.int32), 'hidden_true_number': cls.astype(np.uint8),
        'hidden_applied': np.stack([slanted, red, low], 1).astype(np.uint8),
        'hidden_fresh_mnist_index': fresh_idx.astype(np.int32),
        'hidden_code_I_1': c1, 'hidden_code_I_2': c2_all[np.arange(n), realised],
        'hidden_code_I_2_by_gene_setting': c2_all,
        'hidden_p_good_by_gene_setting': p_good_all.astype(np.float32),
        'hidden_u_genes': u_genes.astype(np.float32),
    }
    head = min(n, 64)
    dat['hidden_I_2_by_gene_setting_head'] = np.stack(
        [[colorize(variants[i][i2_for(i, combo)[0]][0], i2_for(i, combo)[1]) for combo in GENE_COMBOS]
         for i in range(head)])
    sheet = {i: {combo: colorize(variants[i][i2_for(i, combo)[0]][0], i2_for(i, combo)[1])
                 for combo in GENE_COMBOS} for i in range(min(n, keep_variants))}
    return dat, sheet


# --------------------------------------------------------------------------
# Previews
# --------------------------------------------------------------------------

def _preview(dat, path, rows=6, cols=8):
    plt = img._plt()
    if plt is None:
        return
    fig, axes = plt.subplots(rows, 2 * cols, figsize=(2 * cols * 0.95, rows * 1.25))
    for k in range(rows * cols):
        a, b = axes[k // cols, 2 * (k % cols)], axes[k // cols, 2 * (k % cols) + 1]
        a.imshow(dat['I_1'][k]); b.imshow(dat['I_2'][k])
        a.set_title("X{} Y{} Z{}".format(dat['X'][k], dat['Y'][k], dat['Z'][k]), fontsize=7)
        b.set_title("R={}".format(dat['R'][k]), fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("First {} rows: I_1 (gene activations above) and I_2 (label above)".format(rows * cols), fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def _gene_settings_sheet(dat, sheet, p, path, per_state=2):
    plt = img._plt()
    if plt is None:
        return
    c1 = dat['hidden_code_I_1']
    states = [((0, 0, 0), 'healthy'), ((1, 0, 0), 'slanted'), ((0, 1, 0), 'red'), ((0, 0, 1), 'low number'),
              ((1, 1, 0), 'slanted+red'), ((1, 1, 1), 'all three')]
    picks = []
    for d, label in states:
        idx = [i for i in sheet if tuple(c1[i, :3]) == d][:per_state]
        picks += [(i, label) for i in idx]
    order = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
    titles = ['nothing', 'straighten', 'recolour', 'renumber', 'straighten\n+recolour',
              'straighten\n+renumber', 'recolour\n+renumber', 'all three']
    short = {'slanted': 'slanted', 'red': 'red', 'low_number': 'low', 'leans_back': 'leans back', 'unused': ''}
    fig, axes = plt.subplots(len(picks), 9, figsize=(10.5, 1.45 * len(picks) + 0.9), squeeze=False)
    for r, (i, label) in enumerate(picks):
        axes[r, 0].imshow(dat['I_1'][i])
        axes[r, 0].set_ylabel(label, rotation=0, ha='right', va='center', fontsize=8)
        for k, combo in enumerate(order):
            ax = axes[r, k + 1]
            ax.imshow(sheet[i][combo])
            c2 = dat['hidden_code_I_2_by_gene_setting'][i, GENE_COMBOS.index(combo)]
            flags = [short[nm] for nm, b in zip(CODE_NAMES, c2) if b]
            ax.set_xlabel("{}\ngood {:.0%}".format(" + ".join(flags) or "clean", img.p_good(p, c2)), fontsize=5.5, labelpad=1)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_title('I_1', fontsize=8)
    for k, t in enumerate(titles):
        axes[0, k + 1].set_title(t, fontsize=7)
    fig.suptitle("I_2 for each gene setting forced on (below each: measured state, chance R is good)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--regime', default='all', choices=['all'] + sorted(REGIMES))
    parser.add_argument('--n-samples', type=int, default=100000)
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--mnist-dir', default=os.path.join(repo_root, 'dat', 'mnist_raw'))
    parser.add_argument('--out-root', default=os.path.join(repo_root, 'dat', 'genes_color'))
    args = parser.parse_args()

    digits, labels = load_mnist(args.mnist_dir, 'train')
    net = load_classifier(os.path.join(args.mnist_dir, 'digit_classifier.pt'), args.mnist_dir)
    pool = Pool(args.workers)
    for regime in (sorted(REGIMES) if args.regime == 'all' else [args.regime]):
        p = REGIMES[regime]
        for trial in range(args.trials):
            seed = args.seed + trial
            print("== regime '{}' trial {}".format(regime, trial), flush=True)
            dat, sheet = generate(p, digits, labels, net, args.n_samples, seed, pool)
            c1, c2 = dat['hidden_code_I_1'], dat['hidden_code_I_2']
            gt = img.ground_truth(p, c1, dat['hidden_p_good_by_gene_setting'].astype(float))
            for ev in gt['bounds_by_treatment_event'].values():
                print("  force {:<6} [{:.3f}, {:.3f}]  width {:.3f}  truth {:.3f}  naive {:.3f}".format(
                    ev['intervention'], ev['lower'], ev['upper'], ev['gap'], ev['truth'], ev['naive']))
            print("  best option by ordering: {}".format(gt['best_option_by_ordering']))
            gene_cols = {'X': dat['X'], 'Y': dat['Y'], 'Z': dat['Z']}
            stats = {'P(R=1)': float(dat['R'].mean()),
                     'number_read_correctly_I_1': float(((c1[:, 2] == 1) == (dat['hidden_true_number'] <= 4)).mean())}
            for k, (gene, name) in enumerate(zip(genes.GENES, ('slanted', 'red', 'low number'))):
                present, on = c1[:, k] == 1, gene_cols[gene] == 1
                stats[name] = {
                    'measured_in_I_1': float(present.mean()),
                    'matches_applied': float((c1[:, k] == dat['hidden_applied'][:, k]).mean()),
                    'fires_on_it': float(on[present].mean()), 'fires_otherwise': float(on[~present].mean()),
                    'cleared_when_on': float((c2[present & on, k] == 0).mean()),
                }
                print("  {:<10} in I_1 {:.3f} (matches applied {:.3f}) | {} fires on {:.2f} of them, {:.2f} of others | cleared when on {:.3f}".format(
                    name, stats[name]['measured_in_I_1'], stats[name]['matches_applied'], gene,
                    stats[name]['fires_on_it'], stats[name]['fires_otherwise'], stats[name]['cleared_when_on']))
            for gene, k, col, name in (('X', 0, 3, 'leans back'), ('Y', 1, 1, 'red')):
                hit = (c1[:, k] == 0) & (gene_cols[gene] == 1)
                print("  {} on a digit without its bad state -> {} {:.3f}".format(gene, name, (c2[hit, col] == 1).mean()))
            print("  P(R=1) = {:.3f}".format(stats['P(R=1)']))

            out_dir = os.path.join(args.out_root, regime, "graph=genes_color-n_samples={}-trial_index={}".format(
                args.n_samples, trial))
            os.makedirs(out_dir, exist_ok=True)
            np.savez_compressed(os.path.join(out_dir, 'genes_color_data.npz'), **dat)
            with open(os.path.join(out_dir, 'genes_color_ground_truth_bounds.json'), 'w') as fp:
                json.dump(gt, fp, indent=2, sort_keys=True)
            with open(os.path.join(out_dir, 'genes_color_data_metadata.json'), 'w') as fp:
                json.dump({'graph': 'genes_color', 'generator': 'scripts/genes/make_color_dataset.py',
                           'regime': regime, 'params': p, 'n_samples': args.n_samples, 'trial_index': trial,
                           'sample_seed': seed, 'code_names': CODE_NAMES, 'stats': stats}, fp, indent=2, sort_keys=True)
            _preview(dat, os.path.join(out_dir, 'preview.png'))
            _gene_settings_sheet(dat, sheet, p, os.path.join(out_dir, 'gene_settings.png'))
            print("  -> {}".format(out_dir), flush=True)


if __name__ == '__main__':
    main()
