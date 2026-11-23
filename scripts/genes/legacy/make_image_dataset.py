#!/usr/bin/env python
"""Generate the MNIST 'genes' image datasets.

Same graph as scripts/genes/make_dataset.py, with I_1 and I_2 as 28x28
grayscale digits:

    I_1 -> {X, Y, Z} -> I_2 -> R,   X -- Y -- Z unoriented

Everything downstream of I_1 is a function of the I_1 PIXELS plus
independent noise, so there is no hidden common cause:

    I_1   an MNIST digit, standardised (upright, fixed stroke thickness),
          with random defects applied: thin, then slant, then blur. All
          slanted digits lean the same way.
    c(I)  five indicators MEASURED from an image:
              slanted, thin, blurry            (the defects)
              over-straightened, too thick     (over-corrections)
    genes X = straighten, Y = thicken, Z = sharpen. Each tracks its own
          measured defect in I_1 and is suppressed by earlier active genes
          (true ordering Z -> X -> Y, Z -> Y):
              Z ~ Bern(sig(base + track * blurry(I_1)))
              X ~ Bern(sig(base + track * slanted(I_1) + reg_zx * Z))
              Y ~ Bern(sig(base + track * thin(I_1)    + reg_zy * Z + reg_xy * X))
    I_2   I_1 after the active genes act on its pixels:
              X applies a fixed counter-lean  (slanted -> upright,
                                               upright -> leans the other way)
              Y adds a fixed stroke thickness (thin -> normal,
                                               normal -> too thick)
              Z sharpens                      (no effect on a sharp digit)
          So X and Y HARM a digit that did not need them.
    R     Bern(noise + (1 - 2 * noise) * good(c(I_2))), where good
          multiplies (1 - sev_k) per remaining defect and (1 - harm) per
          over-correction.

Ground truth
------------
The genes see I_1 only through its three defect indicators, so adjusting
for those bits equals adjusting for the whole image. For each row the
script measures c(I_2) under all eight gene settings, which gives
P(R=1 | c(I_1), genes) with no gene / R sampling noise. For every
intervention set (each gene, each pair, all three) the candidate values
of P(R=1 | do(set = 1)) are computed under each of the six gene
orderings; lower / upper are their min / max.

Requires numpy, scipy, scikit-image and Morpho-MNIST (not torch):
    pip install scikit-image "git+https://github.com/dccastro/Morpho-MNIST"

Output, one folder per trial under <out-root>/<regime>/:
    graph=genes_mnist-n_samples=<N>-trial_index=<i>/
        genes_mnist_data.npz                 I_1, I_2 (N, 28, 28) uint8; X, Y, Z, R (N,) uint8;
                                             hidden diagnostics prefixed 'hidden_'
        genes_mnist_ground_truth_bounds.json
        genes_mnist_data_metadata.json
        preview.png, gene_settings.png       (if matplotlib is installed)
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
from scipy import ndimage

import make_dataset as genes

warnings.filterwarnings('ignore')
from morphomnist import morpho, perturb  # noqa: E402
from skimage import morphology, transform  # noqa: E402

SCALE = 4                  # sub-pixel factor for the morphology
THIN_THICKNESS = 2.0       # px, thin defect
STANDARD_THICKNESS = 3.6   # px, every base digit
THICKEN_BY = STANDARD_THICKNESS - THIN_THICKNESS   # px added by Y (normal -> 5.2, too thick)
SLANT = 0.50               # rad, slant defect; X applies the opposite lean
BLUR_SIGMA = 0.8           # px, blur defect
TAU_SLANT = 0.30           # slant above -> slanted; below -TAU_SLANT -> over-straightened
TAU_THIN = 2.9             # thickness below -> thin
TAU_THICK = 4.6            # thickness above -> too thick
TAU_SHARP = 0.65           # edge sharpness below -> blurry

CODE_NAMES = ('slanted', 'thin', 'blurry', 'over_straightened', 'too_thick')

# Gene activation: sig(base) = 12% without its defect, sig(base + track) =
# 92% with it; each earlier active gene shifts the logit by reg (92% -> 73%
# -> 38% with one / two earlier genes active).
_COMMON = dict(base=-2.0, track=4.5, noise=0.03, sev=(0.7, 0.7, 0.7),
               reg_zx=-1.5, reg_zy=-1.5, reg_xy=-1.5)
REGIMES = {
    # Many defects, mild harm: forcing all three genes on is best under every ordering.
    'identifiable': dict(prev=(0.6, 0.6, 0.6), harm=0.10, **_COMMON),
    # Fewer defects, more harm: several interventions straddle 'do nothing'
    # and the best option depends on the ordering.
    'ambiguous': dict(prev=(0.5, 0.5, 0.5), harm=0.20, **_COMMON),
}
GENES = genes.GENES
GENE_COMBOS = list(itertools.product([0, 1], repeat=3))   # (X, Y, Z)
INTERVENTIONS = [s for r in range(4) for s in itertools.combinations(GENES, r)]
TRUE_ORDER = genes.TRUE_ORDER

_MNIST_URL = 'https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz'


def load_mnist(directory):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, os.path.basename(_MNIST_URL))
    if not os.path.isfile(path):
        urllib.request.urlretrieve(_MNIST_URL, path)
    with gzip.open(path, 'rb') as fh:
        return np.frombuffer(fh.read(), np.uint8, offset=16).reshape(-1, 28, 28)


# --------------------------------------------------------------------------
# Image operations and measurements
# --------------------------------------------------------------------------

def _mass_threshold_mask(up):
    """Keep as many hi-res pixels as there is intensity mass.

    Blur spreads intensity but keeps its total, so this recovers the stroke
    width whether or not the image is blurred.
    """
    k = int(np.clip(round(up.sum()), 1, up.size - 1))
    return up >= np.sort(up.ravel())[::-1][k - 1]


def sharp_morph(img):
    up = transform.pyramid_expand(img, upscale=SCALE, order=3, channel_axis=None)
    lo, hi = up.min(), up.max()
    v = np.sort(up.ravel())[::-1][int(np.clip(round(up.sum()), 1, up.size - 1)) - 1]
    t = float(np.clip((v - lo) / max(hi - lo, 1e-9), 0.05, 0.95))
    return morpho.ImageMorphology(img, t, SCALE)


def measure(img):
    """(signed slant in rad, stroke thickness in px, edge sharpness in [0, 1]) of an image."""
    m = sharp_morph(img)
    slant = float(np.arctan(-morpho.ImageMoments(m.binary_image).horizontal_shear))
    # Thickness on the DESKEWED strokes (so slant does not read as thin):
    # deskew the smooth grayscale image, binarise, take the median along
    # the skeleton (robust to filled loops).
    up = transform.pyramid_expand(img, upscale=SCALE, order=3, channel_axis=None)
    mom = morpho.ImageMoments(up)
    c, mat = np.array(mom.centroid), np.array([[1.0, mom.horizontal_shear], [0.0, 1.0]])
    up = transform.warp(up, lambda xy: (xy - c) @ mat.T + c, order=1)
    skel, dist = morphology.medial_axis(_mass_threshold_mask(up), return_distance=True, rng=42)
    thick = float(2.0 * np.median(dist[skel]) / SCALE) if skel.any() else 0.0
    f = img.astype(float) / max(float(img.max()), 1.0)
    d = np.concatenate([np.abs(np.diff(f, axis=0)).ravel(), np.abs(np.diff(f, axis=1)).ravel()])
    sharp = float(np.sort(d)[-10:].mean())   # steepest edges, relative to the peak
    return slant, thick, sharp


def code(meas):
    """Measured indicators, in CODE_NAMES order. Defect k (k < 3) is repaired by GENES[k]."""
    slant, thick, sharp = meas
    return (int(slant > TAU_SLANT), int(thick < TAU_THIN), int(sharp < TAU_SHARP),
            int(slant < -TAU_SLANT), int(thick > TAU_THICK))


class SetThickness:
    """Set the stroke thickness by an exact-radius dilation / erosion.

    (morphomnist.perturb.SetThickness rounds the radius down to a whole
    hi-res pixel, which leaves the result up to 0.5 px off target.)
    """

    def __init__(self, target):
        self.target = target

    def __call__(self, m):
        r = m.scale * (self.target - m.median_thickness) / 2.0
        if r >= 0:
            return ndimage.distance_transform_edt(~m.binary_image) <= r
        return m.distance_map > -r


class AddThickness:
    """Thicken the strokes by a fixed amount, whatever their current width."""

    def __init__(self, amount):
        self.amount = amount

    def __call__(self, m):
        return ndimage.distance_transform_edt(~m.binary_image) <= m.scale * self.amount / 2.0


class Lean(perturb.LinearDeformation):
    """Shear by a fixed angle, whatever the current slant (+ leans like the slant defect)."""

    def __init__(self, slant_rad):
        self.delta = -np.tan(slant_rad)

    def _get_matrix(self, moments, morph):
        return np.array([[1.0, -self.delta], [0.0, 1.0]])


def _apply(img, ops):
    m = sharp_morph(img)
    out = None
    for op in ops:
        out = m.downscale(np.asarray(op(m), dtype=float))
        m = morpho.ImageMorphology(out, 0.5, SCALE)
    if out is None:
        out = m.downscale(m.binary_image.astype(float))
    return out


def blur(img):
    return np.clip(ndimage.gaussian_filter(img.astype(float), BLUR_SIGMA), 0, 255).astype(np.uint8)


def standardise(digit):
    return _apply(digit, [perturb.SetSlant(0.0), SetThickness(STANDARD_THICKNESS),
                          SetThickness(STANDARD_THICKNESS)])


def render_i1(base, defects):
    """Apply (slant, thin, blur) flags to a standardised digit."""
    ops = []
    if defects[1]:
        ops.append(SetThickness(THIN_THICKNESS))
    if defects[0]:
        ops.append(Lean(SLANT))
    img = _apply(base, ops)
    return blur(img) if defects[2] else img


def repair(i1, blurry, active):
    """I_2 from the I_1 pixels. ``active`` = (straighten, thicken, sharpen) to apply.

    Straighten and thicken act on any digit; sharpen only matters on a
    blurry one (callers pass ``sharpen = Z and blurry``).
    """
    do_slant, do_thick, do_blur = active
    if not (do_slant or do_thick or do_blur):
        return i1
    ops = []
    if do_slant:
        ops.append(Lean(-SLANT))
    if do_thick:
        ops.append(AddThickness(THICKEN_BY))
    img = _apply(i1, ops)   # works on the sharpened strokes ...
    return blur(img) if (blurry and not do_blur) else img   # ... blur goes back unless Z repaired it


def effective(combo, c1):
    """Gene setting -> the operations that actually change this digit."""
    return (int(combo[0]), int(combo[1]), int(combo[2] and c1[2]))


def _render_row(args):
    digit, defects = args
    i1 = render_i1(standardise(digit), defects)
    m1 = measure(i1)
    c1 = code(m1)
    variants = {}
    for combo in GENE_COMBOS:
        active = effective(combo, c1)
        if active not in variants:
            i2 = repair(i1, c1[2], active)
            variants[active] = (i2, code(measure(i2)))
    return i1, m1, c1, variants


# --------------------------------------------------------------------------
# Mechanism and ground truth
# --------------------------------------------------------------------------

def p_good(p, c):
    good = np.prod([(1 - p['sev'][k]) if c[k] else 1.0 for k in range(3)])
    good *= (1 - p['harm']) ** (int(c[3]) + int(c[4]))
    return p['noise'] + (1 - 2 * p['noise']) * good


def outcome_table(p, c1_rows, p_good_all):
    """Table over (defects of I_1 (3), X, Y, Z, R).

    P(defects) and E[P(R=1) | defects, genes] are averages over the rendered
    rows; the gene mechanism is exact.
    """
    table = np.zeros([2] * 7)
    for d in itertools.product([0, 1], repeat=3):
        rows = np.all(c1_rows[:, :3] == np.array(d), axis=1)
        if not rows.any():
            continue
        pd = rows.mean()
        for gi, (x, y, z) in enumerate(GENE_COMBOS):
            px, py, pz = genes._gene_probs(p, d, x, z)
            pg = (px if x else 1 - px) * (py if y else 1 - py) * (pz if z else 1 - pz)
            q = p_good_all[rows, gi].mean()
            table[d + (x, y, z) + (1,)] = pd * pg * q
            table[d + (x, y, z) + (0,)] = pd * pg * (1 - q)
    return table


def do_value(table, order, forced):
    """P(R=1 | do(forced genes = 1)) if the gene ordering were ``order``.

    Truncated factorisation: each free gene keeps its conditional given the
    defects and the genes before it in ``order``, read off ``table``.
    """
    n_dg = table.sum(-1)
    p_r = np.divide(table[..., 1], n_dg, out=np.zeros_like(n_dg), where=n_dg > 0)
    p_d = n_dg.sum(axis=(3, 4, 5))
    total = 0.0
    for d in itertools.product([0, 1], repeat=3):
        if p_d[d] == 0:
            continue
        for a in GENE_COMBOS:
            if any(a[GENES.index(g)] != 1 for g in forced):
                continue
            w = 1.0
            for g in GENES:
                if g in forced:
                    continue
                keep = sorted([GENES.index(q) for q in order[:order.index(g)]] + [GENES.index(g)])
                sub = n_dg[d].sum(axis=tuple(i for i in range(3) if i not in keep))
                num = sub[tuple(a[i] for i in keep)]
                den = sub[tuple(slice(None) if i == GENES.index(g) else a[i] for i in keep)].sum()
                w *= num / den if den > 0 else 0.0
            total += p_d[d] * w * p_r[d + a]
    return float(total)


def _direct_do(p, c1_rows, p_good_all, forced):
    """P(R=1 | do(forced = 1)) straight from the mechanism (check on do_value)."""
    total = 0.0
    for d in itertools.product([0, 1], repeat=3):
        rows = np.all(c1_rows[:, :3] == np.array(d), axis=1)
        if not rows.any():
            continue
        for gi, (x, y, z) in enumerate(GENE_COMBOS):
            px, py, pz = genes._gene_probs(p, d, x, z)
            pg = 1.0
            for name, val, prob in (('X', x, px), ('Y', y, py), ('Z', z, pz)):
                if name in forced:
                    pg *= 1.0 if val == 1 else 0.0
                else:
                    pg *= prob if val else 1 - prob
            total += rows.mean() * pg * p_good_all[rows, gi].mean()
    return float(total)


def set_name(s):
    return "+".join(s) if s else "none"


def ground_truth(p, c1_rows, p_good_all):
    table = outcome_table(p, c1_rows, p_good_all)
    orders = list(itertools.permutations(GENES))
    events, by_order = {}, {"".join(o): {} for o in orders}
    for s in INTERVENTIONS:
        vals = {"".join(o): do_value(table, o, s) for o in orders}
        truth = vals["".join(TRUE_ORDER)]
        direct = _direct_do(p, c1_rows, p_good_all, s)
        if abs(truth - direct) > 1e-9:
            raise AssertionError("do_value {} != mechanism {} for {}".format(truth, direct, s))
        sel = table[(slice(None),) * 3 + tuple(1 if g in s else slice(None) for g in GENES)]
        for o, v in vals.items():
            by_order[o][set_name(s)] = v
        do_str = ", ".join("{}=1".format(g) for g in s)
        events[json.dumps({g: 1 for g in s}, separators=(',', ':'), sort_keys=True)] = {
            'intervention': set_name(s),
            'query': "P(R=1 | do({}))".format(do_str) if s else "P(R=1)",
            'lower': min(vals.values()), 'upper': max(vals.values()),
            'gap': max(vals.values()) - min(vals.values()),
            'lower_key': min(vals, key=vals.get), 'upper_key': max(vals, key=vals.get),
            'truth': truth,
            'naive': float(sel[..., 1].sum() / sel.sum()),
            'by_ordering': vals,
        }
    return {
        'bounds_by_treatment_event': events,
        'best_option_by_ordering': {o: max(v, key=v.get) for o, v in by_order.items()},
        'true_ordering': "".join(TRUE_ORDER),
    }


def generate(p, digits, n, seed, pool):
    rng = np.random.RandomState(seed)
    base_idx = rng.randint(len(digits), size=n)
    defects = (rng.rand(n, 3) < np.asarray(p['prev'])).astype(np.uint8)
    u_genes, u_r = rng.rand(n, 3), rng.rand(n)

    jobs = ((digits[base_idx[i]], tuple(int(v) for v in defects[i])) for i in range(n))
    i1 = np.zeros((n, 28, 28), np.uint8)
    i2 = np.zeros((n, 28, 28), np.uint8)
    m1 = np.zeros((n, 3))
    c1 = np.zeros((n, 5), np.uint8)
    c2_all = np.zeros((n, len(GENE_COMBOS), 5), np.uint8)
    g = np.zeros((n, 3), np.uint8)
    for i, (img, meas, c, variants) in enumerate(pool.imap(_render_row, jobs, chunksize=64)):
        i1[i], m1[i], c1[i] = img, meas, c
        for gi, combo in enumerate(GENE_COMBOS):
            c2_all[i, gi] = variants[effective(combo, c)][1]
        # Sample the genes in the true order Z -> X -> Y.
        z = int(u_genes[i, 2] < genes._gene_probs(p, c, 0, 0)[2])
        x = int(u_genes[i, 0] < genes._gene_probs(p, c, 0, z)[0])
        y = int(u_genes[i, 1] < genes._gene_probs(p, c, x, z)[1])
        g[i] = (x, y, z)
        i2[i] = variants[effective((x, y, z), c)][0]
        if (i + 1) % 10000 == 0:
            print("    rendered {}/{}".format(i + 1, n), flush=True)

    p_good_all = np.array([[p_good(p, c2_all[i, gi]) for gi in range(len(GENE_COMBOS))] for i in range(n)])
    realised = g[:, 0] * 4 + g[:, 1] * 2 + g[:, 2]
    r = (u_r < p_good_all[np.arange(n), realised]).astype(np.uint8)
    return {
        'I_1': i1, 'I_2': i2, 'X': g[:, 0], 'Y': g[:, 1], 'Z': g[:, 2], 'R': r,
        'hidden_mnist_index': base_idx.astype(np.int32),
        'hidden_applied_defects': defects,
        'hidden_measurements_I_1': m1.astype(np.float32),
        'hidden_code_I_1': c1, 'hidden_code_I_2': c2_all[np.arange(n), realised],
        'hidden_code_I_2_by_gene_setting': c2_all,
        'hidden_p_good_by_gene_setting': p_good_all.astype(np.float32),
    }


def _plt():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def _preview(dat, path, rows=6, cols=8):
    plt = _plt()
    if plt is None:
        return
    fig, axes = plt.subplots(rows, 2 * cols, figsize=(2 * cols * 0.95, rows * 1.25))
    for k in range(rows * cols):
        a, b = axes[k // cols, 2 * (k % cols)], axes[k // cols, 2 * (k % cols) + 1]
        a.imshow(dat['I_1'][k], cmap='gray', vmin=0, vmax=255)
        b.imshow(dat['I_2'][k], cmap='gray', vmin=0, vmax=255)
        a.set_title("X{} Y{} Z{}".format(dat['X'][k], dat['Y'][k], dat['Z'][k]), fontsize=7)
        b.set_title("R={}".format(dat['R'][k]), fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("First {} rows: I_1 (gene activations above) and I_2 (label above)".format(rows * cols), fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def _gene_settings_sheet(dat, p, path, per_state=2):
    """A few I_1 per defect state, with I_2 under each of the eight gene settings."""
    plt = _plt()
    if plt is None:
        return
    c1 = dat['hidden_code_I_1']
    states = [((0, 0, 0), 'healthy'), ((1, 0, 0), 'slanted'), ((0, 1, 0), 'thin'), ((0, 0, 1), 'blurry'),
              ((1, 1, 0), 'slanted+thin'), ((1, 1, 1), 'all three')]
    picks = []
    for d, label in states:
        idx = np.where(np.all(c1[:, :3] == np.array(d), axis=1))[0][:per_state]
        picks += [(i, label) for i in idx]
    order = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
    titles = ['nothing', 'straighten', 'thicken', 'sharpen', 'straighten\n+thicken',
              'straighten\n+sharpen', 'thicken\n+sharpen', 'all three']
    short = {'slanted': 'slanted', 'thin': 'thin', 'blurry': 'blurry',
             'over_straightened': 'leans back', 'too_thick': 'too thick'}
    fig, axes = plt.subplots(len(picks), 9, figsize=(10.5, 1.45 * len(picks) + 0.9), squeeze=False)
    for r, (i, label) in enumerate(picks):
        axes[r, 0].imshow(dat['I_1'][i], cmap='gray', vmin=0, vmax=255)
        axes[r, 0].set_ylabel(label, rotation=0, ha='right', va='center', fontsize=8)
        for k, combo in enumerate(order):
            img = repair(dat['I_1'][i], c1[i][2], effective(combo, c1[i]))
            ax = axes[r, k + 1]
            ax.imshow(img, cmap='gray', vmin=0, vmax=255)
            c2 = dat['hidden_code_I_2_by_gene_setting'][i, GENE_COMBOS.index(combo)]
            flags = [short[n] for n, b in zip(CODE_NAMES, c2) if b]
            ax.set_xlabel("{}\ngood {:.0%}".format(" + ".join(flags) or "clean", p_good(p, c2)), fontsize=5.5, labelpad=1)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_title('I_1', fontsize=8)
    for k, t in enumerate(titles):
        axes[0, k + 1].set_title(t, fontsize=7)
    fig.suptitle("I_2 for each gene setting forced on (below each: measured state, chance R is good)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--regime', default='all', choices=['all'] + sorted(REGIMES))
    parser.add_argument('--n-samples', type=int, default=100000)
    parser.add_argument('--trials', type=int, default=1,
                        help="number of trials (sample seeds) per regime")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--mnist-dir', default=os.path.join(repo_root, 'dat', 'mnist_raw'))
    parser.add_argument('--out-root', default=os.path.join(repo_root, 'dat', 'genes_mnist'))
    args = parser.parse_args()

    digits = load_mnist(args.mnist_dir)
    pool = Pool(args.workers)
    for regime in (sorted(REGIMES) if args.regime == 'all' else [args.regime]):
        p = REGIMES[regime]
        for trial in range(args.trials):
            seed = args.seed + trial
            print("== regime '{}' trial {}".format(regime, trial), flush=True)
            dat = generate(p, digits, args.n_samples, seed, pool)
            c1, c2 = dat['hidden_code_I_1'], dat['hidden_code_I_2']
            gt = ground_truth(p, c1, dat['hidden_p_good_by_gene_setting'].astype(float))
            for ev in gt['bounds_by_treatment_event'].values():
                print("  force {:<6} [{:.3f}, {:.3f}]  width {:.3f}  truth {:.3f}  naive {:.3f}".format(
                    ev['intervention'], ev['lower'], ev['upper'], ev['gap'], ev['truth'], ev['naive']))
            print("  best option by ordering: {}".format(gt['best_option_by_ordering']))

            gene_cols = {'X': dat['X'], 'Y': dat['Y'], 'Z': dat['Z']}
            stats = {'P(R=1)': float(dat['R'].mean()), 'I_2_clean': float((c2.sum(axis=1) == 0).mean())}
            for k, gene in enumerate(GENES):
                name = CODE_NAMES[k]
                present, on = c1[:, k] == 1, gene_cols[gene] == 1
                s = {
                    'measured_in_I_1': float(present.mean()),
                    'measured_matches_applied': float((c1[:, k] == dat['hidden_applied_defects'][:, k]).mean()),
                    'fires_on_defect': float(on[present].mean()),
                    'fires_without_defect': float(on[~present].mean()),
                    'cleared_when_gene_on': float((c2[present & on, k] == 0).mean()),
                }
                line = "  {:<8} in I_1 {:.3f} (matches applied {:.3f}) | {} fires on {:.2f} of them, {:.2f} of others | cleared when on {:.3f}".format(
                    name, s['measured_in_I_1'], s['measured_matches_applied'], gene,
                    s['fires_on_defect'], s['fires_without_defect'], s['cleared_when_gene_on'])
                if k < 2:   # X and Y over-correct a digit without their defect
                    s['over_corrected_when_on_without_defect'] = float((c2[~present & on, 3 + k] == 1).mean())
                    line += " | over-corrects when on without it {:.3f}".format(s['over_corrected_when_on_without_defect'])
                stats[name] = s
                print(line)
            print("  spurious indicators in I_1: over-straightened {:.3f}, too thick {:.3f}".format(
                c1[:, 3].mean(), c1[:, 4].mean()))
            print("  P(R=1) = {:.3f}   I_2 fully clean = {:.3f}".format(stats['P(R=1)'], stats['I_2_clean']))

            out_dir = os.path.join(args.out_root, regime, "graph=genes_mnist-n_samples={}-trial_index={}".format(
                args.n_samples, trial))
            os.makedirs(out_dir, exist_ok=True)
            np.savez_compressed(os.path.join(out_dir, 'genes_mnist_data.npz'), **dat)
            with open(os.path.join(out_dir, 'genes_mnist_ground_truth_bounds.json'), 'w') as fp:
                json.dump(gt, fp, indent=2, sort_keys=True)
            metadata = {
                'graph': 'genes_mnist', 'generator': 'scripts/genes/make_image_dataset.py',
                'regime': regime, 'params': p, 'n_samples': args.n_samples,
                'trial_index': trial, 'sample_seed': seed, 'code_names': CODE_NAMES,
                'image': {'thin_thickness': THIN_THICKNESS, 'standard_thickness': STANDARD_THICKNESS,
                          'thicken_by': THICKEN_BY, 'slant_rad': SLANT, 'blur_sigma': BLUR_SIGMA,
                          'tau_slant': TAU_SLANT, 'tau_thin': TAU_THIN, 'tau_thick': TAU_THICK,
                          'tau_sharp': TAU_SHARP},
                'stats': stats,
            }
            with open(os.path.join(out_dir, 'genes_mnist_data_metadata.json'), 'w') as fp:
                json.dump(metadata, fp, indent=2, sort_keys=True)
            _preview(dat, os.path.join(out_dir, 'preview.png'))
            _gene_settings_sheet(dat, p, os.path.join(out_dir, 'gene_settings.png'))
            print("  -> {}".format(out_dir), flush=True)


if __name__ == '__main__':
    main()
