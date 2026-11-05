#!/usr/bin/env python
"""Figure comparing intervention policies on a make_color_dataset.py dataset.

Policies (each picks one of the eight options: force nothing, one gene, a
pair, or all three):
    original    force nothing (genes behave naturally)
    optimistic  our method, the option with the best UPPER bound
    robust      our method, the option with the best LOWER bound
    naive       the option whose observed good rate (among rows where those
                genes happened to be on) is highest

Top panel: for each policy, the range our method reports for its option,
its true value and (for naive) the value naive believes.
Bottom panel: example digits, I_1 and the I_2 each policy produces
(genes not forced keep their natural behaviour under the true ordering).

By default the ranges are the generator's ground truth, i.e. what a perfect
fit of the method would report. With --estimates <experiment dir> (output
of run_reinforce_genes.sh, one genes_do<set> folder per option) the rules
pick from the ranges the trained model estimated, and the true ranges are
drawn alongside in gray.

Usage: python scripts/genes/plot_policies.py <dataset_dir> <out.png> [--estimates out/<exp>]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import make_dataset as genes  # noqa: E402

GENE_COMBOS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
GENE_WORDS = {'X': 'straighten', 'Y': 'recolour', 'Z': 'renumber'}
STATE_WORDS = ('slanted', 'red', 'low')

# Reference palette (dataviz skill), validated light-mode: blue, orange, aqua.
SURFACE, INK, INK_2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e6e5e0'
C_RANGE, C_TRUTH, C_NAIVE = '#2a78d6', '#eb6834', '#1baf7a'


def option_words(name):
    if name == 'none':
        return 'force nothing'
    return 'force ' + ' + '.join(GENE_WORDS[g] for g in name.split('+'))


def load_estimates(exp_dir, p_good_observed):
    """Estimated [lower, upper] per option from each genes_do<set> run's final results."""
    est = {'none': (p_good_observed, p_good_observed)}
    for path in glob.glob(os.path.join(exp_dir, 'genes_do*', 'trial=*', '*', 'finalvalidation_result.json')):
        res = json.load(open(path))
        letters = path.split(os.sep + 'genes_do')[1].split(os.sep)[0].upper()
        lo, hi = res.get('min_val_sampled_query_prob'), res.get('max_val_sampled_query_prob')
        if lo is not None and hi is not None:
            est['+'.join(letters)] = (min(lo, hi), max(lo, hi))
    return est


def policies(gt, estimates=None):
    ev = {e['intervention']: e for e in gt['bounds_by_treatment_event'].values()}
    if estimates is not None:   # choose from what the model estimated; keep the truth for scoring
        for k, e in ev.items():
            e['true_lower'], e['true_upper'] = e['lower'], e['upper']
            if k in estimates:
                e['lower'], e['upper'] = estimates[k]
        ev = {k: e for k, e in ev.items() if k in estimates}
    pick = lambda key: max(ev, key=lambda k: ev[k][key])
    return ev, [
        ('No intervention', 'none'),
        ('Our method, best upper bound', pick('upper')),
        ('Our method, best lower bound', pick('lower')),
        ('Naive', pick('naive')),
    ]


def realised_combo(forced, c1, u, p):
    """Gene setting when `forced` genes are on and the rest act naturally (true order Z -> X -> Y)."""
    z = 1 if 'Z' in forced else int(u[2] < genes._gene_probs(p, c1, 0, 0)[2])
    x = 1 if 'X' in forced else int(u[0] < genes._gene_probs(p, c1, 0, z)[0])
    y = 1 if 'Y' in forced else int(u[1] < genes._gene_probs(p, c1, x, z)[1])
    return (x, y, z)


def main(dataset_dir, out_path, estimates_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    name = os.path.basename(os.path.normpath(dataset_dir)).split('-')[0].replace('graph=', '')
    gt = json.load(open(os.path.join(dataset_dir, '{}_ground_truth_bounds.json'.format(name))))
    meta = json.load(open(os.path.join(dataset_dir, '{}_data_metadata.json'.format(name))))
    dat = np.load(os.path.join(dataset_dir, '{}_data.npz'.format(name)))
    p = meta['params']
    estimates = load_estimates(estimates_dir, float(dat['R'].mean())) if estimates_dir else None
    ev, rows = policies(gt, estimates)

    # One example digit per I_1 state (8 combinations of slanted / red / low).
    head = dat['hidden_I_2_by_gene_setting_head']
    c1, u = dat['hidden_code_I_1'], dat['hidden_u_genes']
    examples = []
    for state in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]:
        hit = [i for i in range(len(head)) if tuple(c1[i, :3]) == state]
        if hit:
            examples.append((hit[0], state))

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK_2,
                         'xtick.color': INK_2, 'ytick.color': INK})
    n_img_rows = 1 + len(rows)
    fig = plt.figure(figsize=(11, 3.2 + 1.18 * n_img_rows), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.6, 1.18 * n_img_rows], hspace=0.28,
                          left=0.27, right=0.97, top=0.88, bottom=0.03)

    # ---- top: ranges, true values, naive belief ----------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(SURFACE)
    base = ev['none']['truth']
    ys = np.arange(len(rows))[::-1]
    for y, (label, opt) in zip(ys, rows):
        e = ev[opt]
        if estimates is not None and e['true_upper'] - e['true_lower'] > 1e-6:
            ax.plot([e['true_lower'], e['true_upper']], [y - 0.22, y - 0.22], color='#b9b8b3', lw=3,
                    solid_capstyle='round', zorder=2)
        if e['upper'] - e['lower'] > 1e-6:
            ax.plot([e['lower'], e['upper']], [y, y], color=C_RANGE, lw=7, solid_capstyle='round', zorder=2)
        elif estimates is not None and opt != 'none':   # a point estimate (no uncertainty in the ordering)
            ax.plot(e['lower'], y, marker='|', ms=16, mew=4, color=C_RANGE, zorder=3, ls='none')
        if label == 'Naive':
            ax.plot(e['naive'], y, marker='D', ms=10, mfc=SURFACE, mec=C_NAIVE, mew=2.2, zorder=4, ls='none')
            ax.annotate('believes {:.0%}'.format(e['naive']), (e['naive'], y), xytext=(0, 11),
                        textcoords='offset points', ha='center', fontsize=8.5, color=INK_2)
        ax.plot(e['truth'], y, marker='o', ms=10, mfc=C_TRUTH, mec=SURFACE, mew=2, zorder=5, ls='none')
        ax.annotate('{:.0%}'.format(e['truth']), (e['truth'], y), xytext=(0, -15),
                    textcoords='offset points', ha='center', fontsize=8.5, color=INK)
    ax.axvline(base, color=INK_2, lw=0.8, zorder=1)
    ax.annotate('no intervention', (base, ys[0] + 0.55), xytext=(5, 0), textcoords='offset points',
                ha='left', va='center', fontsize=8, color=INK_2)
    ax.set_yticks(ys)
    ax.set_yticklabels(['{}\n{}'.format(label, option_words(opt)) for label, opt in rows], fontsize=9)
    lo = min(min(ev[o]['lower'] for _, o in rows), min(ev[o]['truth'] for _, o in rows)) - 0.04
    hi = max(ev[o]['naive'] for _, o in rows) + 0.04
    ax.set_xlim(lo, min(hi, 1.0))
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel('Share of digits labelled good (R = 1)', fontsize=9)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(axis='y', length=0)
    handles = [Line2D([], [], color=C_RANGE, lw=7, solid_capstyle='round',
                      label='range our method estimated' if estimates is not None else 'range our method reports'),
               Line2D([], [], marker='o', ls='none', ms=9, mfc=C_TRUTH, mec=SURFACE, label='true value'),
               Line2D([], [], marker='D', ls='none', ms=9, mfc=SURFACE, mec=C_NAIVE, mew=2, label="naive's belief")]
    if estimates is not None:
        handles.insert(1, Line2D([], [], color='#b9b8b3', lw=3, solid_capstyle='round', label='true range'))
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 1.02), ncol=len(handles), frameon=False, fontsize=8.5)

    # ---- bottom: what each policy does to example digits -------------------
    sub = gs[1].subgridspec(n_img_rows, len(examples), wspace=0.08, hspace=0.12)
    img_rows = [('Original digit (I_1)', None)] + [(label, opt) for label, opt in rows]
    for r, (label, opt) in enumerate(img_rows):
        for c, (i, state) in enumerate(examples):
            a = fig.add_subplot(sub[r, c])
            if opt is None:
                a.imshow(dat['I_1'][i])
                a.set_title(' + '.join(w for w, b in zip(STATE_WORDS, state) if b) or 'fine', fontsize=8, color=INK_2)
            else:
                forced = () if opt == 'none' else tuple(opt.split('+'))
                combo = realised_combo(forced, c1[i], u[i], p)
                a.imshow(head[i, GENE_COMBOS.index(combo)])
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            if c == 0:
                a.set_ylabel(label if opt is None else '{}\n{}'.format(label, option_words(opt)),
                             rotation=0, ha='right', va='center', fontsize=8.5, labelpad=10)

    regime = meta.get('regime', '')
    fig.suptitle('Which genes to force on ({} regime)'.format(regime), x=0.27, ha='left', fontsize=13, color=INK, y=0.975)
    note = ('Blue: ranges estimated by the trained model; gray: true ranges; orange: true values.'
            if estimates is not None else
            'Ranges and true values come from the data-generating process; no model has been trained on these images yet.')
    fig.text(0.27, 0.935, note, fontsize=8.5, color=INK_2)
    fig.savefig(out_path, dpi=130, facecolor=SURFACE)
    print('wrote', out_path)
    for label, opt in rows:
        e = ev[opt]
        print('  {:<30} {:<40} range [{:.3f}, {:.3f}]  truth {:.3f}  naive {:.3f}'.format(
            label, option_words(opt), e['lower'], e['upper'], e['truth'], e['naive']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset_dir')
    ap.add_argument('out_path')
    ap.add_argument('--estimates', default=None, help="experiment output dir with one genes_do<set> run per option")
    a = ap.parse_args()
    main(a.dataset_dir, a.out_path, a.estimates)
