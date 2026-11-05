#!/usr/bin/env python
"""Score intervention-choice rules over randomly drawn gene mechanisms.

Uses the exact (enumerated) mechanism behind the colour-MNIST genes data:
three binary bad states in I_1, genes that track their own state and
suppress later genes (true order Z -> X -> Y), genes that remove their bad
state and may harm a digit that did not need them, and R drawn from what
is left. Measurement and repairs are perfect here; the image datasets add
classifier / rendering noise on top.

For each draw, every one of the eight options (force nothing, one gene, a
pair, all three) gets its range over the six gene orderings, its true value
and its naive value, and each rule picks one option:
    oracle       best true value (knows the ordering)
    lower        best lower bound                (our method, cautious)
    upper        best upper bound                (our method, optimistic)
    random_dag   best value under one ordering drawn at random
    naive        best observed conditional rate
    nothing      force nothing

Families:
    colour   harms as in make_color_dataset.py: straighten mild (0-0.3),
             recolour as bad as the state itself, renumber harmless
    general  every gene harms by a random amount up to its state's severity

Usage: python scripts/genes/sweep_policies.py [--draws N] [--out-dir DIR]
"""
import argparse
import csv
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import make_dataset as genes  # noqa: E402

G = genes.GENES
SETS = [()] + [c for r in (1, 2, 3) for c in itertools.combinations(G, r)]
ORDERS = [''.join(o) for o in itertools.permutations(G)]
TRUE = ''.join(genes.TRUE_ORDER)
RULES = ('oracle', 'lower', 'upper', 'random_dag', 'naive', 'nothing')
RULE_WORDS = {'oracle': 'Oracle (knows the ordering)', 'lower': 'Our method, best lower bound',
              'upper': 'Our method, best upper bound', 'random_dag': 'One compatible structure, at random',
              'naive': 'Naive', 'nothing': 'Force nothing'}


def joint(p, harm):
    """Table over (bad states (3), X, Y, Z, R); harm[k] = cost of gene k acting on a digit without its state."""
    table = np.zeros([2] * 7)
    for d in itertools.product([0, 1], repeat=3):
        pd = np.prod([p['prev'][k] if d[k] else 1 - p['prev'][k] for k in range(3)])
        for x, y, z in itertools.product([0, 1], repeat=3):
            px, py, pz = genes._gene_probs(p, d, x, z)
            pg = (px if x else 1 - px) * (py if y else 1 - py) * (pz if z else 1 - pz)
            g = (x, y, z)
            good = 1.0
            for k in range(3):
                if d[k] and not g[k]:
                    good *= 1 - p['sev'][k]
                elif not d[k] and g[k]:
                    good *= 1 - harm[k]
            pr = p['noise'] + (1 - 2 * p['noise']) * good
            table[d + g + (1,)] = pd * pg * pr
            table[d + g + (0,)] = pd * pg * (1 - pr)
    return table


def do_value(table, order, forced):
    """P(R=1 | do(forced = 1)) if the gene ordering were `order` (truncated factorisation)."""
    n = table.sum(-1)
    pr = table[..., 1] / n
    pc = n.sum(axis=(3, 4, 5))
    total = 0.0
    for c in itertools.product([0, 1], repeat=3):
        for a in itertools.product([0, 1], repeat=3):
            if any(a[G.index(g)] != 1 for g in forced):
                continue
            w = 1.0
            for g in G:
                if g in forced:
                    continue
                keep = sorted([G.index(q) for q in order[:order.index(g)]] + [G.index(g)])
                sub = n[c].sum(axis=tuple(i for i in range(3) if i not in keep))
                w *= sub[tuple(a[i] for i in keep)] / sub[tuple(slice(None) if i == G.index(g) else a[i] for i in keep)].sum()
            total += pc[c] * w * pr[c + a]
    return total


def draw(rng, family):
    p = dict(prev=tuple(rng.uniform(0.2, 0.8, 3)), sev=tuple(rng.uniform(0.3, 0.9, 3)),
             base=rng.uniform(-2.5, -1.5), track=rng.uniform(4.0, 5.5), noise=0.03,
             reg_zx=rng.uniform(-2.5, 0.0), reg_zy=rng.uniform(-2.5, 0.0), reg_xy=rng.uniform(-2.5, 0.0))
    if family == 'colour':
        harm = (rng.uniform(0.0, 0.3), p['sev'][1], 0.0)
    else:
        harm = tuple(rng.uniform(0.0, 1.0, 3) * np.asarray(p['sev']))
    return p, harm, int(rng.randint(len(ORDERS)))


def evaluate(args):
    p, harm, random_order = args
    table = joint(p, harm)
    none = float(table[..., 1].sum())
    vals = {s: ({o: none for o in ORDERS} if not s else {o: do_value(table, o, s) for o in ORDERS}) for s in SETS}
    truth = {s: vals[s][TRUE] for s in SETS}
    lower = {s: min(vals[s].values()) for s in SETS}
    upper = {s: max(vals[s].values()) for s in SETS}
    naive = {}
    for s in SETS:
        sub = table[(slice(None),) * 3 + tuple(1 if g in s else slice(None) for g in G)]
        naive[s] = float(sub[..., 1].sum() / sub.sum())
    picks = {'oracle': max(SETS, key=truth.get), 'lower': max(SETS, key=lower.get),
             'upper': max(SETS, key=upper.get), 'naive': max(SETS, key=naive.get), 'nothing': (),
             'random_dag': max(SETS, key=lambda s: vals[s][ORDERS[random_order]])}
    return {'none': none, 'best': truth[picks['oracle']],
            'picks': {r: '+'.join(s) or 'none' for r, s in picks.items()},
            'value': {r: truth[s] for r, s in picks.items()},
            'naive_belief': naive[picks['naive']],
            'certain': lower[picks['lower']] >= max(upper[s] for s in SETS if s != picks['lower']) - 1e-12}


def summarise(rows):
    out = {}
    for r in RULES:
        v = np.array([row['value'][r] for row in rows])
        none = np.array([row['none'] for row in rows])
        best = np.array([row['best'] for row in rows])
        gain = v - none
        out[r] = {
            'better_than_nothing': float((gain > 1e-9).mean()),
            'chooses_nothing': float(np.mean([row['picks'][r] == 'none' for row in rows])),
            'worse_than_nothing': float((gain < -1e-9).mean()),
            'mean_gain_points': float(100 * gain.mean()),
            'worst_gain_points': float(100 * gain.min()),
            'mean_regret_points': float(100 * (best - v).mean()),
            'picks_the_best': float(np.isclose(v, best).mean()),
        }
    out['naive']['mean_overconfidence_points'] = float(100 * np.mean([row['naive_belief'] - row['value']['naive'] for row in rows]))
    out['share_certain'] = float(np.mean([row['certain'] for row in rows]))
    return out


def plot(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    SURFACE, INK, INK_2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e6e5e0'
    C_BETTER, C_SAME, C_WORSE = '#2a78d6', '#b9b8b3', '#e34948'   # diverging: blue / gray / red
    rules = list(RULES)
    fams = list(results)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'xtick.color': INK_2, 'ytick.color': INK})
    fig, axes = plt.subplots(1, len(fams), figsize=(5.6 * len(fams), 4.0), facecolor=SURFACE, squeeze=False)
    for ax, fam in zip(axes[0], fams):
        s = results[fam]['summary']
        ys = np.arange(len(rules))[::-1]
        for y, r in zip(ys, rules):
            b, w = s[r]['better_than_nothing'], s[r]['worse_than_nothing']
            same = 1 - b - w
            left = 0.0
            for share, col in ((b, C_BETTER), (same, C_SAME), (w, C_WORSE)):
                if share > 0:
                    ax.barh(y, share - 0.004, left=left + 0.002, height=0.5, color=col)
                    if share > 0.07:
                        ax.text(left + share / 2, y, '{:.0%}'.format(share), ha='center', va='center',
                                fontsize=8, color='white' if col != C_SAME else INK)
                left += share
            ax.text(1.02, y, '{:+.1f} pts'.format(s[r]['mean_gain_points']), va='center', fontsize=8.5, color=INK)
        ax.set_yticks(ys)
        ax.set_yticklabels([RULE_WORDS[r] for r in rules], fontsize=8.5)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel('Share of mechanisms', fontsize=8.5, color=INK_2)
        ax.set_title('{} family ({} mechanisms)'.format(fam.capitalize(), results[fam]['draws']), fontsize=10, loc='left')
        ax.set_facecolor(SURFACE)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.tick_params(axis='y', length=0)
    handles = [matplotlib.patches.Patch(color=c, label=l) for c, l in
               ((C_BETTER, 'choice beats doing nothing'), (C_SAME, 'chooses to do nothing'), (C_WORSE, 'choice is worse than doing nothing'))]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 0.995), ncol=3, frameon=False, fontsize=8.5)
    fig.text(0.012, 0.905, 'Right of each bar: average change in the share of good digits versus doing nothing, in percentage points.',
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0, 0.96, 0.86))
    fig.savefig(path, dpi=130, facecolor=SURFACE)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--draws', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--out-dir', default=os.path.join(repo_root, 'out', 'genes_sweep'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    results = {}
    with Pool(args.workers) as pool:
        for k, fam in enumerate(('colour', 'general')):
            rng = np.random.RandomState(args.seed + k)
            draws = [draw(rng, fam) for _ in range(args.draws)]
            rows = pool.map(evaluate, draws, chunksize=16)
            results[fam] = {'draws': args.draws, 'summary': summarise(rows)}
            with open(os.path.join(args.out_dir, 'draws_{}.csv'.format(fam)), 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['prev_x', 'prev_y', 'prev_z', 'sev_x', 'sev_y', 'sev_z', 'harm_x', 'harm_y', 'harm_z',
                            'base', 'track', 'reg_zx', 'reg_zy', 'reg_xy', 'nothing', 'best']
                           + ['{}_pick'.format(r) for r in RULES] + ['{}_value'.format(r) for r in RULES])
                for (p, harm, _), row in zip(draws, rows):
                    w.writerow(list(p['prev']) + list(p['sev']) + list(harm)
                               + [p['base'], p['track'], p['reg_zx'], p['reg_zy'], p['reg_xy'], row['none'], row['best']]
                               + [row['picks'][r] for r in RULES] + [row['value'][r] for r in RULES])
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as fh:
        json.dump(results, fh, indent=2)
    for fam, res in results.items():
        s = res['summary']
        print('== {} family: {} mechanisms; our cautious rule is certain of its pick in {:.0%}'.format(fam, res['draws'], s['share_certain']))
        print('   {:<38} {:>9} {:>9} {:>9} {:>10} {:>10} {:>9}'.format('rule', 'better', 'nothing', 'worse', 'mean gain', 'worst', 'regret'))
        for r in RULES:
            q = s[r]
            print('   {:<38} {:>9.0%} {:>9.0%} {:>9.0%} {:>+10.2f} {:>+10.2f} {:>9.2f}'.format(
                RULE_WORDS[r], q['better_than_nothing'], q['chooses_nothing'], q['worse_than_nothing'],
                q['mean_gain_points'], q['worst_gain_points'], q['mean_regret_points']))
        print('   naive overstates its pick by {:.1f} points on average'.format(s['naive']['mean_overconfidence_points']))
    plot(results, os.path.join(args.out_dir, 'policy_sweep.png'))
    print('wrote', os.path.join(args.out_dir, 'policy_sweep.png'))


if __name__ == '__main__':
    main()
