"""The gene mechanism and its exact interventional bounds.

Shared by the data generator, the regime search, the evaluation scripts and
the robustness sweep. Notation follows the paper (Sec. 5.3 / App.):

    defects of I_1     d = (slanted, red, low number)          d_k in {0, 1}
    genes              X = straighten, Y = recolour, Z = renumber
    true gene order    Z -> X -> Y
    gene k fires w.p.  sigmoid(base + track * d_k + sum_{j before k} reg_jk * G_j)
    outcome            P(R=1 | I_2) = noise + (1 - 2 noise) * prod_k (1 - sev_k)^{b_k(I_2)} * (1 - harm)^{lean(I_2)}

A parameter dict ``p`` holds prev (defect probabilities p_k), sev (costs s_k),
harm (h, cost of leaning back), base / track (beta_0 / beta_1), reg_zx,
reg_zy, reg_xy (gamma, one per gene pair) and noise.

The bounds on P(R=1 | do(S=1)) are the min / max over the six gene
orderings of the truncated factorisation (`do_value`); the value under the
true ordering is the truth.
"""
import itertools
import json

import numpy as np

GENES = ('X', 'Y', 'Z')
GENE_WORDS = {'X': 'straighten', 'Y': 'recolour', 'Z': 'renumber'}
TRUE_ORDER = ('Z', 'X', 'Y')
ORDERS = [''.join(o) for o in itertools.permutations(GENES)]
GENE_COMBOS = list(itertools.product([0, 1], repeat=3))                       # (X, Y, Z) settings
INTERVENTIONS = [s for r in range(4) for s in itertools.combinations(GENES, r)]   # (), ('X',), ..., ('X','Y','Z')


def set_name(s):
    """('X', 'Z') -> 'X+Z'; () -> 'none'."""
    return '+'.join(s) if s else 'none'


def _sig(t):
    return 1.0 / (1.0 + np.exp(-t))


def gene_probs(p, d, x, z):
    """Firing probabilities (P(X=1), P(Y=1), P(Z=1)) given defects d of I_1 and the earlier genes.

    Z is decided first, X given Z, Y given Z and X (true order Z -> X -> Y).
    """
    pz = _sig(p['base'] + p['track'] * d[2])
    px = _sig(p['base'] + p['track'] * d[0] + p['reg_zx'] * z)
    py = _sig(p['base'] + p['track'] * d[1] + p['reg_zy'] * z + p['reg_xy'] * x)
    return px, py, pz


def sample_genes(p, d, u):
    """Gene setting (x, y, z) for defects d and uniforms u = (u_X, u_Y, u_Z), in the true order."""
    z = int(u[2] < gene_probs(p, d, 0, 0)[2])
    x = int(u[0] < gene_probs(p, d, 0, z)[0])
    y = int(u[1] < gene_probs(p, d, x, z)[1])
    return x, y, z


def p_good(p, c):
    """P(R=1) for a measured code c = (slanted, red, low, leans back, unused) of I_2."""
    good = np.prod([(1 - p['sev'][k]) if c[k] else 1.0 for k in range(3)])
    good *= (1 - p['harm']) ** (int(c[3]) + int(c[4]))
    return p['noise'] + (1 - 2 * p['noise']) * good


# --------------------------------------------------------------------------
# Joint table over (defects of I_1, genes, R) and the truncated factorisation
# --------------------------------------------------------------------------

def outcome_table(p, c1_rows, p_good_all):
    """Table over (defects (3), X, Y, Z, R) from rendered rows.

    P(defects) and E[P(R=1) | defects, genes] are averages over the rows (so
    rendering / measurement noise is included); the gene mechanism is exact.
    p_good_all[i, j] is P(R=1) for row i under gene setting GENE_COMBOS[j].
    """
    table = np.zeros([2] * 7)
    for d in itertools.product([0, 1], repeat=3):
        rows = np.all(c1_rows[:, :3] == np.array(d), axis=1)
        if not rows.any():
            continue
        pd = rows.mean()
        for gi, (x, y, z) in enumerate(GENE_COMBOS):
            px, py, pz = gene_probs(p, d, x, z)
            pg = (px if x else 1 - px) * (py if y else 1 - py) * (pz if z else 1 - pz)
            q = p_good_all[rows, gi].mean()
            table[d + (x, y, z) + (1,)] = pd * pg * q
            table[d + (x, y, z) + (0,)] = pd * pg * (1 - q)
    return table


def exact_table(p, harm):
    """Table over (defects (3), X, Y, Z, R) from the mechanism alone (no images).

    Perfect measurement and repairs: a gene removes its own defect, and harms a
    digit without that defect by harm[k] (k = X, Y, Z). Used by the regime
    search and the robustness sweep.
    """
    table = np.zeros([2] * 7)
    for d in itertools.product([0, 1], repeat=3):
        pd = np.prod([p['prev'][k] if d[k] else 1 - p['prev'][k] for k in range(3)])
        for g in GENE_COMBOS:
            px, py, pz = gene_probs(p, d, g[0], g[2])
            pg = (px if g[0] else 1 - px) * (py if g[1] else 1 - py) * (pz if g[2] else 1 - pz)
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
    """P(R=1 | do(forced genes = 1)) if the gene ordering were ``order``.

    Truncated factorisation over (defects, X, Y, Z): forced genes are set to
    1, every other gene keeps its conditional given the defects and the genes
    before it in ``order``, read off ``table``.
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


def naive_value(table, s):
    """Observed rate P(R=1 | S=1): what the naive policy ranks by."""
    sel = table[(slice(None),) * 3 + tuple(1 if g in s else slice(None) for g in GENES)]
    return float(sel[..., 1].sum() / sel.sum())


def option_values(table):
    """For every option S (incl. doing nothing): value per ordering, bounds, truth, naive rate."""
    none = float(table[..., 1].sum())
    out = {}
    for s in INTERVENTIONS:
        vals = {o: (none if not s else do_value(table, o, s)) for o in ORDERS}
        out[s] = {'by_ordering': vals, 'lower': min(vals.values()), 'upper': max(vals.values()),
                  'truth': vals[''.join(TRUE_ORDER)], 'naive': naive_value(table, s)}
    return out


def _direct_do(p, c1_rows, p_good_all, forced):
    """P(R=1 | do(forced = 1)) straight from the mechanism (check on do_value)."""
    total = 0.0
    for d in itertools.product([0, 1], repeat=3):
        rows = np.all(c1_rows[:, :3] == np.array(d), axis=1)
        if not rows.any():
            continue
        for gi, (x, y, z) in enumerate(GENE_COMBOS):
            px, py, pz = gene_probs(p, d, x, z)
            pg = 1.0
            for name, val, prob in (('X', x, px), ('Y', y, py), ('Z', z, pz)):
                if name in forced:
                    pg *= 1.0 if val == 1 else 0.0
                else:
                    pg *= prob if val else 1 - prob
            total += rows.mean() * pg * p_good_all[rows, gi].mean()
    return float(total)


def ground_truth(p, c1_rows, p_good_all):
    """Gold-standard bounds for a rendered dataset (written to *_ground_truth_bounds.json).

    The genes depend on I_1 only through its measured defects, so adjusting
    for the defects is valid under every DAG in the equivalence class. The
    true-order value is checked against direct simulation of the mechanism.
    """
    table = outcome_table(p, c1_rows, p_good_all)
    events, by_order = {}, {o: {} for o in ORDERS}
    for s in INTERVENTIONS:
        vals = {o: do_value(table, o, s) for o in ORDERS}
        truth = vals[''.join(TRUE_ORDER)]
        direct = _direct_do(p, c1_rows, p_good_all, s)
        if abs(truth - direct) > 1e-9:
            raise AssertionError("do_value {} != mechanism {} for {}".format(truth, direct, s))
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
            'naive': naive_value(table, s),
            'by_ordering': vals,
        }
    return {
        'bounds_by_treatment_event': events,
        'best_option_by_ordering': {o: max(v, key=v.get) for o, v in by_order.items()},
        'true_ordering': ''.join(TRUE_ORDER),
    }
