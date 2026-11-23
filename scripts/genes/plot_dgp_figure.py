#!/usr/bin/env python
"""Explanatory figure of the colour-MNIST data-generating process.

(a) One unit followed through the true mechanism: the genes are decided in
    the order Z -> X -> Y, each reads the defects of I_1 and is suppressed by
    the genes that fired before it; the label R is drawn from I_2.
(b) What each gene does to a digit that has its defect and to one that does
    not.

All digits are real rows of a make_color_dataset.py dataset (the preview rows
rendered under all eight gene settings). Probabilities are computed from the
dataset's parameters.

Usage: python scripts/genes/plot_dgp_figure.py <dataset_dir> <out.pdf|png>
       [--walk 47] [--fix 0 18 63] [--clean 4]
"""
import argparse
import json
import os

import numpy as np

SURFACE, INK, INK_2, RULE = '#ffffff', '#0b0b0b', '#52514e', '#b9b8b3'
C_GOOD, C_HARM, C_INHIB = '#1baf7a', '#d03b3b', '#eb6834'
GENES = ('X', 'Y', 'Z')
WORDS = {'X': 'straighten', 'Y': 'recolour', 'Z': 'renumber'}


def combo_index(x, y, z):
    return 4 * x + 2 * y + z      # GENE_COMBOS order in make_image_dataset.py


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def main(dataset_dir, out_path, walk, fix, clean, letters=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    dat = np.load(os.path.join(dataset_dir, 'genes_color_data.npz'))
    meta = json.load(open(os.path.join(dataset_dir, 'genes_color_data_metadata.json')))
    p = meta['params']
    head, pg = dat['hidden_I_2_by_gene_setting_head'], dat['hidden_p_good_by_gene_setting']
    c1, u = dat['hidden_code_I_1'], dat['hidden_u_genes']

    import glob as _glob
    from matplotlib import font_manager
    for ttf in _glob.glob(os.path.expanduser('~/.local/share/fonts/lato/*.ttf')):
        font_manager.fontManager.addfont(ttf)
    plt.rcParams.update({'font.family': 'Lato', 'font.size': 8, 'text.color': INK,
                         'mathtext.fontset': 'cm', 'pdf.fonttype': 42})   # variables in LaTeX's Computer Modern
    W, H, OFF = 7.0, 4.32, 0.1     # OFF lifts everything to leave room for the panel frames
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)

    def img(x, y, s, im, frame=None):
        """Image with its lower-left corner at (x, y) inches, side s inches."""
        a = fig.add_axes([x / W, (y + OFF) / H, s / W, s / H])
        a.imshow(im, interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(frame is not None)
            if frame is not None:
                sp.set_color(frame); sp.set_linewidth(1.6)
        return a

    def text(x, y, s, **kw):
        kw.setdefault('ha', 'center'); kw.setdefault('va', 'center')
        fig.text(x / W, (y + OFF) / H, s, **kw)

    def arrow(x0, y0, x1, y1, color=INK_2, style='-|>', rad=0.0, lw=1.0):
        fig.add_artist(FancyArrowPatch((x0 / W, (y0 + OFF) / H), (x1 / W, (y1 + OFF) / H), transform=fig.transFigure,
                                       arrowstyle=style, mutation_scale=9, color=color, lw=lw,
                                       connectionstyle='arc3,rad={}'.format(rad), shrinkA=0, shrinkB=0))

    def frame(x0, y0, x1, y1):
        """Light gray dashed rounded box around a panel, corners in inches."""
        fig.add_artist(FancyBboxPatch((x0 / W, (y0 + OFF) / H), (x1 - x0) / W, (y1 - y0) / H,
                                      boxstyle='round,pad=0,rounding_size=0.012', transform=fig.transFigure,
                                      fc='none', ec='#c9c8c3', lw=0.9, ls=(0, (4, 3)), zorder=0))


    # ---------------- (a) one unit, step by step ----------------------------
    text(0.14, 3.99, ('(a)  ' if letters else '') + 'One sample from the generative process', ha='left', fontsize=9.5, fontweight='bold')
    text(0.14, 3.84, 'Genes activate in the order $Z \\to X \\to Y$. Each responds to $I_1$ and is inhibited by '
         'the genes before it.\nEach defect left in $I_2$ lowers the chance that $R = 1$.',
         ha='left', va='top', fontsize=7.5, color=INK_2, linespacing=1.5)
    s, ya = 0.62, 2.58                       # image side, image bottom
    xs = [0.45, 1.95, 3.45, 4.95]            # I_1, after Z, after X, after Y = I_2
    state = c1[walk]
    on, probs = {}, {}
    for g in ('Z', 'X', 'Y'):               # realised genes, in the true order
        k = GENES.index(g)
        if g == 'Z':
            reg = 0.0
        elif g == 'X':
            reg = p['reg_zx'] * on['Z']
        else:
            reg = p['reg_zy'] * on['Z'] + p['reg_xy'] * on['X']
        probs[g] = sigmoid(p['base'] + p['track'] * state[k] + reg)
        on[g] = int(u[walk, k] < probs[g])
    steps = [combo_index(0, 0, 0), combo_index(0, 0, on['Z']),
             combo_index(on['X'], 0, on['Z']), combo_index(on['X'], on['Y'], on['Z'])]
    labels = ['$I_1$', 'after $Z$', 'after $Z$, $X$', '$I_2$']
    for x, ci, lab in zip(xs, steps, labels):
        img(x, ya, s, head[walk, ci])
        text(x + s / 2, ya - 0.12, lab, fontsize=9 if '$I' in lab else 8, color=INK if '$I' in lab else INK_2)
    defects = ' + '.join(w for w, b in zip(('slanted', 'red', 'low'), state[:3]) if b) or 'no defect'
    text(xs[0] + s / 2, ya - 0.27, defects, fontsize=7, color=INK_2)

    n_before = {'Z': 0, 'X': on['Z'], 'Y': on['Z'] + on['X']}
    earlier = {0: 'first gene', 1: '$Z$ on', 2: '$Z$, $X$ on'}
    for (g, x0, x1) in (('Z', xs[0], xs[1]), ('X', xs[1], xs[2]), ('Y', xs[2], xs[3])):
        mid, ym = (x0 + s + x1) / 2, ya + s / 2
        arrow(x0 + s + 0.08, ym, x1 - 0.08, ym, color=INK if on[g] else RULE, lw=1.2)
        text(mid, ym + 0.36, '${}$: {}'.format(g, WORDS[g]), fontsize=8.5, fontweight='bold')
        text(mid, ym + 0.14, 'activates' if on[g] else 'does not activate', fontsize=7.5,
             color=C_GOOD if on[g] else C_HARM)
        text(mid, ym - 0.16, earlier[n_before[g]], fontsize=7.5, color=INK_2)

    pr = pg[walk, steps[-1]]
    xr = xs[3] + s + 0.45
    arrow(xs[3] + s + 0.08, ya + s / 2, xr - 0.04, ya + s / 2, lw=1.2)
    fig.add_artist(FancyBboxPatch((xr / W, (ya + s / 2 - 0.17 + OFF) / H), 0.34 / W, 0.34 / H,
                                  boxstyle='round,pad=0.005', transform=fig.transFigure,
                                  fc='none', ec=INK_2, lw=1.0))
    text(xr + 0.17, ya + s / 2, '$R$', fontsize=12)
    text(xr + 0.17, ya - 0.12, '$P(R = 1) = {:.2f}$'.format(pr), fontsize=8.5)
    if state[1] and not on['Y']:
        text(xr + 0.17, ya - 0.27, '(still red)', fontsize=7, color=INK_2)

    # ---------------- (b) what each gene does --------------------------------
    text(0.14, 1.88, ('(b)  ' if letters else '') + 'What happens when a gene activates', ha='left', fontsize=9.5, fontweight='bold')
    s2, row_h, gap = 0.4, 0.52, 0.34
    col_with, col_without = 1.55, 4.15          # left edge of each before/after pair
    text(col_with + s2 + gap / 2, 1.68, 'on a digit with the defect', fontsize=7.5, color=INK_2)
    text(col_without + s2 + gap / 2, 1.68, 'on a digit without it', fontsize=7.5, color=INK_2)
    verdict = {'X': ('slanted: mildly harmed', C_HARM),
               'Y': ('red: harmed', C_HARM),
               'Z': ('unchanged', INK_2)}
    how = {'X': 'slants the digit back', 'Y': 'swaps red and green', 'Z': 'low $d$ \u2192 a new $d + 5$'}
    for r, (g, row) in enumerate(zip(GENES, fix)):
        y = 1.1 - r * row_h
        on_g = combo_index(*(int(g == h) for h in GENES))
        text(0.14, y + s2 / 2 + 0.08, '${}$: {}'.format(g, WORDS[g]), ha='left', fontsize=8.5, fontweight='bold')
        text(0.14, y + s2 / 2 - 0.08, how[g], ha='left', fontsize=7, color=INK_2)
        for x0, i, (word, color) in ((col_with, row, ('repaired', C_GOOD)), (col_without, clean, verdict[g])):
            img(x0, y, s2, head[i, 0])
            img(x0 + s2 + gap, y, s2, head[i, on_g])
            arrow(x0 + s2 + 0.05, y + s2 / 2, x0 + s2 + gap - 0.05, y + s2 / 2, lw=1.0)
            tx = x0 + 2 * s2 + gap + 0.1
            text(tx, y + s2 / 2, word, ha='left', fontsize=8, color=color)

    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    print('wrote', out_path, '| walk-through genes on:', on, {g: round(float(v), 3) for g, v in probs.items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset_dir')
    ap.add_argument('out_path')
    ap.add_argument('--walk', type=int, default=47, help='preview row followed in panel (a)')
    ap.add_argument('--fix', type=int, nargs=3, default=[0, 18, 63],
                    help='preview rows with only the X / Y / Z defect')
    ap.add_argument('--clean', type=int, default=4, help='preview row with no defect')
    ap.add_argument('--no-letters', action='store_true', help='omit the (a)/(b) panel letters')
    a = ap.parse_args()
    main(a.dataset_dir, a.out_path, a.walk, a.fix, a.clean, not a.no_letters)
