"""Graph-specific configuration for the PAG model.

This module centralizes the per-graph hard structural prior (which directed
edges between observed variables are *allowed* by the model class), the
fixed (true) DAG used by mask_structure='fixed', collider patterns to
penalize, and the bound type used for ground-truth query bounds.

Adding a new graph means adding one entry to ``GRAPH_CONFIGS``; the rest of
the model / data / pipeline code reads from the config rather than hard-coding
chain-specific assumptions.

Conventions
-----------
* Variable names are stored uppercase. The default ordering ``[X, Y, Z]`` is
  shared by every graph defined here so existing serialization formats keep
  working.
* ``allowed_edges`` is the list of directed edges the model is permitted to
  consider in any sampled / decoded DAG. The order of the list defines the
  index that ``edge_logits`` and the REINFORCE sampler use.
* ``fixed_dag_edges`` must be a subset of ``allowed_edges`` and is used by
  ``mask_structure='fixed'`` to install the true DAG.
* ``collider_patterns`` is a list of ``(parent1, mid, parent2)`` triples that
  describe colliders the soft / sampled adjacency should *not* exhibit. For
  the chain graph the only forbidden collider is ``X -> Y <- Z``; for the
  backdoor graph there are no forbidden colliders (the true DAG itself has
  ``Y`` as a collider).
* ``bound_kind`` selects how ``compute_query_bounds`` constructs the
  ground-truth bound for ``P(target | do(...))``:
    - ``'conditional'``: bound is ``[min(P(target), P(target|do_var)),
      max(...)]`` (chain-style, no third candidate).
    - ``'backdoor_adjustment'``: also includes the back-door adjusted
      estimate ``sum_z P(target | do_var, Z=z) P(Z=z)`` as a candidate;
      lower / upper are the min / max across all three candidates.
    - ``'multi_backdoor_adjustment'``: candidates are
      ``{P(target | do_var)} ∪ {one back-door adjusted estimate per
      entry in ``adjustment_variables``}``. Each entry may be either a
      single variable name (single-var adjustment ``sum_z P(target |
      do_var, Z=z) P(Z=z)``) OR a list/tuple of names (joint adjustment
      ``sum_{z1,z2,...} P(target | do_var, Z1=z1, Z2=z2, ...)
      P(Z1=z1, Z2=z2, ...)``). For example
      ``adjustment_variables=['Z', 'W', ['Z', 'W']]`` yields three
      adjusted candidates -- one per Z, one per W, one per the joint
      (Z, W). The marginal ``P(target)`` is included in the candidate
      set iff ``include_marginal_in_bounds=True``; otherwise it is
      reported in the bound dict's ``p_marginal`` field for diagnostics
      but is not part of the lower / upper computation.
* ``required_collider_patterns`` is the dual of ``collider_patterns``:
  triples ``(parent1, mid, parent2)`` whose absence is penalised. The
  collider_penalty term adds ``(1 - adj[p1, mid] * adj[p2, mid])`` per
  triple, pushing the model to include the collider.
"""
import os
import re

import torch as T


def _cg_dir():
    """Resolve dat/cg/ relative to this source file (works regardless of cwd)."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'dat', 'cg'))


def read_equiv_cg(path):
    """Parse a ``_equiv.cg`` file with directed (``->``) and undirected (``--``) edges.

    Returns ``(nodes, directed_edges, undirected_edges)`` where edges are
    lists of (src, dst) name tuples. Undirected edges are returned as
    declared in the file (no canonical ordering); callers that want a
    deterministic ordering should sort each pair.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "equiv graph file not found: {}".format(path))
    nodes = []
    directed = []
    undirected = []
    mode = None
    with open(path) as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            m = re.match(r'<([A-Z]+)>', line)
            if m:
                mode = m.group(1)
                continue
            if mode == 'NODES':
                if not line.isidentifier():
                    raise ValueError(
                        "{}:{}: invalid node identifier {!r}".format(path, lineno, line))
                nodes.append(line)
            elif mode == 'EDGES':
                if '<->' in line:
                    raise ValueError(
                        "{}:{}: bidirected edge '<->' not supported in equiv files;"
                        " use '--' for undirected.".format(path, lineno))
                if '->' in line:
                    a, b = (s.strip() for s in line.split('->', 1))
                    directed.append((a, b))
                elif '--' in line:
                    a, b = (s.strip() for s in line.split('--', 1))
                    undirected.append((a, b))
                else:
                    raise ValueError(
                        "{}:{}: edge line is neither '->' nor '--': {!r}".format(
                            path, lineno, line))
            else:
                raise ValueError(
                    "{}:{}: line outside <NODES> or <EDGES> section: {!r}".format(
                        path, lineno, line))
    return nodes, directed, undirected


def _read_dag_cg(path):
    """Light-weight reader for ``{graph}.cg`` files (directed edges only).

    Mirrors src.ds.causal_graph.CausalGraph.read but returns plain tuples so
    we can use it inside this module without dragging the full CausalGraph
    object into the import graph (and so that bidirected edges, which equiv
    barley.cg never contains, raise a clear error here too).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "ground-truth graph file not found: {}".format(path))
    nodes = []
    directed = []
    mode = None
    with open(path) as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            m = re.match(r'<([A-Z]+)>', line)
            if m:
                mode = m.group(1)
                continue
            if mode == 'NODES':
                nodes.append(line)
            elif mode == 'EDGES':
                if '->' in line and '<->' not in line:
                    a, b = (s.strip() for s in line.split('->', 1))
                    directed.append((a, b))
                else:
                    raise ValueError(
                        "{}:{}: only '->' edges expected here, got {!r}".format(
                            path, lineno, line))
    return nodes, directed


class ParentAdjConfig:
    """Per-graph metadata for the ``--parent-adj`` mask sampler.

    Computed once at GraphConfig construction time from a ``_equiv.cg``
    file. Captures (a) which edges are deterministically present, (b) which
    are sampled with the parent-set + ordering scheme, and (c) the
    candidate parent sets for the intervened variable.

    Fields (all variable refs are uppercase):
      always_present_edges
        list of (src_name, dst_name) directed edges that must be in any
        sampled adjacency. Includes every '->' edge from the equiv file
        plus every '--' edge in a connected component that does NOT
        contain ``intervened_var`` (those are oriented per ``ground_truth``
        from ``{graph}.cg``).
      intervention_pairs
        list of (u_name, v_name) UNORDERED pairs (u < v lex) whose
        direction is sampled. These come from '--' edges inside the
        connected component containing ``intervened_var``.
      intervention_component
        frozenset of variable names in the component containing
        ``intervened_var``.
      intervened_var
        the variable to be intervened on (e.g. 'sort' for barley).
      parent_set_candidates
        tuple of tuples; each inner tuple is one candidate parent set
        for ``intervened_var``. The sampler will pick one candidate per
        step and force its members to precede ``intervened_var`` in the
        sampled topological order.
    """

    def __init__(self, always_present_edges, intervention_pairs,
                 intervention_component, intervened_var,
                 parent_set_candidates):
        self.always_present_edges = tuple(
            (str(s).upper(), str(d).upper()) for (s, d) in always_present_edges)
        self.intervention_pairs = tuple(
            (str(a).upper(), str(b).upper()) for (a, b) in intervention_pairs)
        self.intervention_component = frozenset(
            str(v).upper() for v in intervention_component)
        self.intervened_var = str(intervened_var).upper()
        if self.intervened_var not in self.intervention_component:
            raise ValueError(
                "intervened_var {!r} not in intervention_component {}".format(
                    self.intervened_var, sorted(self.intervention_component)))
        self.parent_set_candidates = tuple(
            tuple(str(v).upper() for v in cand) for cand in parent_set_candidates)
        for cand in self.parent_set_candidates:
            for v in cand:
                if v not in self.intervention_component:
                    raise ValueError(
                        "parent-set candidate variable {!r} not in"
                        " intervention component {}".format(
                            v, sorted(self.intervention_component)))
                if v == self.intervened_var:
                    raise ValueError(
                        "intervened_var {!r} cannot also be a parent-set candidate".format(v))


def _connected_components(nodes, edges):
    """Plain undirected connected components on ``nodes`` over ``edges`` (unordered pairs)."""
    parent = {v: v for v in nodes}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in edges:
        union(a, b)
    groups = {}
    for v in nodes:
        groups.setdefault(find(v), []).append(v)
    return list(groups.values())


def build_parent_adj_config(graph_name, intervened_var, parent_set_candidates,
                            cg_dir=None):
    """Compute a :class:`ParentAdjConfig` for ``graph_name``.

    Reads ``{graph_name}_equiv.cg`` (must exist) and ``{graph_name}.cg``
    (must exist; supplies ground-truth orientations for non-intervention
    '--' edges).
    """
    base = cg_dir if cg_dir is not None else _cg_dir()
    equiv_path = os.path.join(base, "{}_equiv.cg".format(graph_name))
    gt_path = os.path.join(base, "{}.cg".format(graph_name))

    eq_nodes, eq_directed, eq_undirected = read_equiv_cg(equiv_path)
    gt_nodes, gt_directed = _read_dag_cg(gt_path)

    if eq_nodes != gt_nodes:
        raise ValueError(
            "{}: node lists differ between {} and {}.".format(
                graph_name, equiv_path, gt_path))

    # Build a lookup: for each unordered pair {u, v} declared as '--' in
    # equiv, find the orientation in the GT DAG.
    gt_dir_set = set(gt_directed)
    intervened = str(intervened_var).upper()
    eq_undirected_norm = [
        (str(a).upper(), str(b).upper()) for (a, b) in eq_undirected]
    nodes_upper = [str(n).upper() for n in eq_nodes]
    if intervened not in nodes_upper:
        raise ValueError(
            "intervened_var {!r} not present in graph '{}' nodes".format(
                intervened, graph_name))

    # Connected components on the '--'-only undirected subgraph.
    components = _connected_components(nodes_upper, [
        (a, b) for (a, b) in eq_undirected_norm])
    intervention_component = next(
        (comp for comp in components if intervened in comp), None)
    if intervention_component is None:
        # Singleton -- intervened var has no '--' edges. Still a valid
        # configuration; the intervention component is just {intervened}.
        intervention_component = [intervened]
    intervention_set = set(intervention_component)

    intervention_pairs = []
    non_intervention_oriented = []  # (src, dst) per GT
    for (a, b) in eq_undirected_norm:
        if a in intervention_set and b in intervention_set:
            # Sampled. Canonicalize unordered.
            intervention_pairs.append(tuple(sorted((a, b))))
            continue
        # Outside intervention component: orient per GT.
        a_up = str(a).upper()
        b_up = str(b).upper()
        # GT edges in equiv file may be lowercase like the file itself; normalize.
        # gt_dir_set entries are case-sensitive matches against gt_nodes.
        # We compare case-insensitively by re-normalising both sides.
        gt_dir_upper = {(str(s).upper(), str(d).upper()) for (s, d) in gt_directed}
        if (a_up, b_up) in gt_dir_upper:
            non_intervention_oriented.append((a_up, b_up))
        elif (b_up, a_up) in gt_dir_upper:
            non_intervention_oriented.append((b_up, a_up))
        else:
            raise ValueError(
                "{}: undirected edge {{{}, {}}} declared in equiv has no"
                " corresponding directed edge in the GT DAG.".format(
                    graph_name, a, b))

    # Always-present edges = every '->' from equiv + every non-intervention
    # '--' edge oriented per GT. Both directions of intervention '--' edges
    # are SAMPLED (not in always_present_edges).
    always_present_edges = [
        (str(s).upper(), str(d).upper()) for (s, d) in eq_directed]
    always_present_edges += non_intervention_oriented

    return ParentAdjConfig(
        always_present_edges=always_present_edges,
        intervention_pairs=intervention_pairs,
        intervention_component=intervention_component,
        intervened_var=intervened,
        parent_set_candidates=parent_set_candidates,
    )


class GraphConfig:
    def __init__(
        self,
        name,
        variable_names,
        allowed_edges,
        fixed_dag_edges,
        collider_patterns=(),
        required_collider_patterns=(),
        bound_kind='conditional',
        adjustment_variable=None,
        adjustment_variables=None,
        include_marginal_in_bounds=False,
        parent_adj_config=None,
    ):
        self.name = str(name)
        self.variable_names = [str(v).upper() for v in variable_names]
        self._name_to_idx = {v: i for i, v in enumerate(self.variable_names)}
        self.allowed_edges = [self._normalize_edge(e) for e in allowed_edges]
        if len(set(self.allowed_edges)) != len(self.allowed_edges):
            raise ValueError("allowed_edges has duplicates: {}".format(self.allowed_edges))
        self.fixed_dag_edges = [self._normalize_edge(e) for e in fixed_dag_edges]
        allowed_set = set(self.allowed_edges)
        for edge in self.fixed_dag_edges:
            if edge not in allowed_set:
                raise ValueError(
                    "fixed_dag_edges {} not allowed by '{}' graph prior {}.".format(
                        edge, self.name, self.allowed_edges))
        self.collider_patterns = [self._normalize_collider(c) for c in collider_patterns]
        self.required_collider_patterns = [
            self._normalize_collider(c) for c in required_collider_patterns]
        valid_bound_kinds = {
            'conditional', 'backdoor_adjustment', 'multi_backdoor_adjustment'}
        if bound_kind not in valid_bound_kinds:
            raise ValueError("Unknown bound_kind '{}'.".format(bound_kind))
        self.bound_kind = bound_kind
        # Normalize adjustment variables. Accept either the legacy singular
        # ``adjustment_variable=str`` (used by 'backdoor_adjustment') or the
        # plural ``adjustment_variables=[...]`` (used by
        # 'multi_backdoor_adjustment'). For 'multi_backdoor_adjustment'
        # each entry in ``adjustment_variables`` may itself be either a
        # single variable name (single-var adjustment) or a list/tuple of
        # names (joint adjustment over the joint marginal of those vars).
        # Internally we store ``self.adjustment_variables`` as a list of
        # tuples (length-1 for single-var, length>=2 for joint). The legacy
        # ``self.adjustment_variable`` attribute exposes the first entry's
        # first variable as a plain string for callers that still read it
        # that way (only meaningful for 'backdoor_adjustment').
        if adjustment_variables is not None and adjustment_variable is not None:
            raise ValueError(
                "Cannot pass both adjustment_variable and adjustment_variables.")

        def _normalize_adj_entry(entry):
            if isinstance(entry, (list, tuple, set)):
                names = tuple(str(v).upper() for v in entry)
                if not names:
                    raise ValueError(
                        "Empty joint adjustment entry in adjustment_variables.")
            else:
                names = (str(entry).upper(),)
            for nm in names:
                if nm not in self._name_to_idx:
                    raise ValueError(
                        "adjustment variable '{}' is not in variable_names {}.".format(
                            nm, self.variable_names))
            if len(set(names)) != len(names):
                raise ValueError(
                    "Joint adjustment entry has duplicate vars: {}.".format(names))
            return names

        if adjustment_variables is not None:
            adj_list = [_normalize_adj_entry(e) for e in adjustment_variables]
        elif adjustment_variable is not None:
            adj_list = [_normalize_adj_entry(adjustment_variable)]
        else:
            adj_list = []
        # Reject duplicate adjustment SETS (treat as unordered).
        seen = set()
        for entry in adj_list:
            key = tuple(sorted(entry))
            if key in seen:
                raise ValueError(
                    "Duplicate adjustment entry {} in adjustment_variables.".format(entry))
            seen.add(key)

        self.adjustment_variables = adj_list
        self.adjustment_variable = adj_list[0][0] if adj_list else None
        self.include_marginal_in_bounds = bool(include_marginal_in_bounds)
        if self.bound_kind == 'backdoor_adjustment':
            if len(adj_list) != 1 or len(adj_list[0]) != 1:
                raise ValueError(
                    "bound_kind='backdoor_adjustment' requires exactly one"
                    " single-variable adjustment; got {}.".format(adj_list))
        if self.bound_kind == 'multi_backdoor_adjustment' and len(adj_list) < 2:
            raise ValueError(
                "bound_kind='multi_backdoor_adjustment' requires at least two"
                " adjustment entries; got {}.".format(adj_list))

        # Optional metadata for the --parent-adj mask sampler. None means
        # the graph is sampled with the standard learnable-edges machinery
        # over self.allowed_edges.
        self.parent_adj_config = parent_adj_config
        if parent_adj_config is not None:
            # Sanity check the references are all in this graph's variable list.
            unknown_in_pa = []
            for (s, d) in parent_adj_config.always_present_edges:
                if s not in self._name_to_idx:
                    unknown_in_pa.append(s)
                if d not in self._name_to_idx:
                    unknown_in_pa.append(d)
            for (a, b) in parent_adj_config.intervention_pairs:
                if a not in self._name_to_idx:
                    unknown_in_pa.append(a)
                if b not in self._name_to_idx:
                    unknown_in_pa.append(b)
            if parent_adj_config.intervened_var not in self._name_to_idx:
                unknown_in_pa.append(parent_adj_config.intervened_var)
            if unknown_in_pa:
                raise ValueError(
                    "parent_adj_config references unknown variables: {}".format(
                        sorted(set(unknown_in_pa))))
            # Every always_present edge must appear in allowed_edges; every
            # intervention pair must have BOTH directions in allowed_edges
            # (so the sampler has logits for either orientation).
            allowed_set = set(self.allowed_edges)
            for edge in parent_adj_config.always_present_edges:
                if edge not in allowed_set:
                    raise ValueError(
                        "parent_adj.always_present_edges {} not in allowed_edges".format(edge))
            for (a, b) in parent_adj_config.intervention_pairs:
                if (a, b) not in allowed_set or (b, a) not in allowed_set:
                    raise ValueError(
                        "parent_adj.intervention_pair {{{}, {}}} requires BOTH"
                        " directions in allowed_edges".format(a, b))

    def _normalize_edge(self, edge):
        src, dst = edge
        s = str(src).upper()
        d = str(dst).upper()
        if s not in self._name_to_idx:
            raise ValueError("Unknown variable '{}'.".format(s))
        if d not in self._name_to_idx:
            raise ValueError("Unknown variable '{}'.".format(d))
        if s == d:
            raise ValueError("Self-loop not allowed: {} -> {}.".format(s, d))
        return (s, d)

    def _normalize_collider(self, collider):
        if len(collider) != 3:
            raise ValueError("Collider must be a (parent, mid, parent) triple.")
        s1, mid, s2 = collider
        return (str(s1).upper(), str(mid).upper(), str(s2).upper())

    @property
    def num_variables(self):
        return len(self.variable_names)

    @property
    def num_allowed_edges(self):
        return len(self.allowed_edges)

    def name_to_idx(self, name):
        return self._name_to_idx[str(name).upper()]

    def edge_position_tuples(self):
        """Return ``[(k, src_idx, dst_idx)]`` for each allowed edge.

        The index ``k`` matches ``edge_logits[k]``.
        """
        return tuple(
            (k, self.name_to_idx(s), self.name_to_idx(d))
            for k, (s, d) in enumerate(self.allowed_edges)
        )

    def edge_label(self, k, sep='->'):
        s, d = self.allowed_edges[k]
        return "{}{}{}".format(s, sep, d)

    def edge_log_name(self, k):
        s, d = self.allowed_edges[k]
        return "{}_to_{}".format(s.lower(), d.lower())

    def edge_pair_layout(self):
        """Group ``allowed_edges`` into bidirectional pairs and singletons.

        Returns ``(pairs, singletons)`` where:
          * ``pairs`` is a tuple of ``(k_fwd, k_rev)`` -- one entry per
            unordered pair ``{(s, d), (d, s)}`` that has BOTH directions
            present in ``allowed_edges``. ``k_fwd < k_rev``: the lower
            index is reported first so iteration order is deterministic.
          * ``singletons`` is a tuple of edge indices ``k`` whose reverse
            direction is NOT in ``allowed_edges``.

        The two collections together partition ``range(num_allowed_edges)``
        with no overlap. Used by the optional ``edge_pair_mode='exclusive2'``
        feature on ``LearnableDAGAttentionMask`` to constrain
        ``p(s->d) + p(d->s) = 1`` per pair (the user-facing prior
        ``--edge-pair-mode`` flag in ``pag_main.py``).
        """
        edge_to_idx = {edge: k for k, edge in enumerate(self.allowed_edges)}
        pairs = []
        singletons = []
        seen = set()
        for k, (s, d) in enumerate(self.allowed_edges):
            if k in seen:
                continue
            rev_k = edge_to_idx.get((d, s))
            if rev_k is None:
                singletons.append(k)
                seen.add(k)
                continue
            if rev_k == k:
                # Defensive: self-loops are already rejected in __init__,
                # but guard against a zero-length pair just in case.
                singletons.append(k)
                seen.add(k)
                continue
            k_fwd, k_rev = (k, rev_k) if k < rev_k else (rev_k, k)
            pairs.append((k_fwd, k_rev))
            seen.add(k_fwd)
            seen.add(k_rev)
        return tuple(pairs), tuple(singletons)

    def collider_index_patterns(self):
        return [
            (self.name_to_idx(s1), self.name_to_idx(mid), self.name_to_idx(s2))
            for s1, mid, s2 in self.collider_patterns
        ]

    def required_collider_index_patterns(self):
        return [
            (self.name_to_idx(s1), self.name_to_idx(mid), self.name_to_idx(s2))
            for s1, mid, s2 in self.required_collider_patterns
        ]

    @staticmethod
    def adjustment_entry_key(entry):
        """Stable string key for one adjustment entry (single or joint).

        Single-var entry ``('Z',)`` -> ``'Z'``;
        joint entry ``('Z', 'W')`` -> ``'Z_W'`` (variables joined by ``_``
        in the order declared, NOT sorted, so the key matches the way
        upstream metadata files name the joint adjustment metric, e.g.
        ``true_adjusted_Z_W_P(Y=1 | do(X=0))`` in
        ``four_clique_ground_truth_bounds.json``).
        """
        names = tuple(entry)
        return "_".join(names)

    def fixed_adjacency_tensor(self, dtype=T.float32):
        n = self.num_variables
        W = T.zeros((n, n), dtype=dtype)
        for s, d in self.fixed_dag_edges:
            W[self.name_to_idx(s), self.name_to_idx(d)] = 1.0
        return W

    def attention_allow_mask(self):
        """Hard attention mask of shape ``(2N, 2N)``.

        Token order is ``[u_v1, ..., u_vN, v1, ..., vN]``. Each token can
        attend to itself; ``u_v`` can additionally attend to observed token
        ``v'`` whenever ``v' -> v`` is an allowed edge (so ``v'`` is a
        possible parent of ``v``).
        """
        n = self.num_variables
        seq_len = 2 * n
        allow = T.zeros((seq_len, seq_len), dtype=T.bool)
        for i in range(seq_len):
            allow[i, i] = True
        for s, d in self.allowed_edges:
            si = self.name_to_idx(s)
            di = self.name_to_idx(d)
            allow[di, n + si] = True
        return allow

    def attention_gate_layout(self):
        """Map allowed edges to ``(row, col, k, src_idx, dst_idx)`` tuples.

        For each allowed edge ``(src, dst)`` the soft gate cell that scales
        the attention weight from ``u_dst`` onto observed ``src`` is
        ``gates[dst_idx, N + src_idx]``, and the gate value is
        ``adjacency[src_idx, dst_idx]``.
        """
        n = self.num_variables
        return tuple(
            (self.name_to_idx(d), n + self.name_to_idx(s),
             k, self.name_to_idx(s), self.name_to_idx(d))
            for k, (s, d) in enumerate(self.allowed_edges)
        )


GRAPH_CONFIGS = {
    'chain': GraphConfig(
        name='chain',
        # Skeleton: X -- Z -- Y  (Z is the mediator). The shipped paper-bound
        # chain dataset was generated with this topology -- in particular the
        # data dict has direct dependence X-Z and Z-Y but only the
        # mediated dependence between X and Y. The previous configuration had
        # Y as the mediator (allowed edges X<->Y and Y<->Z), which silently
        # mis-labelled which variable was the middle node when loading the
        # dataset. See the metadata's bound-treatment=X / bound-outcome=Y
        # plus the chain_ground_truth_bounds.json (P(Y|X) != P(Y|do(X))).
        variable_names=['X', 'Y', 'Z'],
        allowed_edges=[('X', 'Z'), ('Z', 'X'), ('Y', 'Z'), ('Z', 'Y')],
        # Plausible orientation that gives X -> Z -> Y (a member of the MEC);
        # used by mask_structure='fixed'. Not used by REINFORCE.
        fixed_dag_edges=[('X', 'Z'), ('Z', 'Y')],
        # Forbidden v-structure: X -> Z <- Y (would break the chain MEC since
        # the data has no marginal X _||_ Y independence pattern).
        collider_patterns=[('X', 'Z', 'Y')],
        bound_kind='conditional',
    ),
    'backdoor': GraphConfig(
        name='backdoor',
        variable_names=['X', 'Y', 'Z'],
        allowed_edges=[
            ('X', 'Y'), ('X', 'Z'),
            ('Y', 'X'), ('Y', 'Z'),
            ('Z', 'X'), ('Z', 'Y'),
        ],
        fixed_dag_edges=[('Z', 'X'), ('Z', 'Y'), ('X', 'Y')],
        # The true backdoor DAG (X <- Z -> Y, X -> Y) makes Y a collider, so
        # there is no forbidden collider pattern here.
        collider_patterns=[],
        bound_kind='backdoor_adjustment',
        adjustment_variable='Z',
    ),
    'square': GraphConfig(
        name='square',
        variable_names=['X', 'Y', 'Z', 'W'],
        # Forbidden directed edges (per spec):
        #   X->Y, Y->X (X has no direct edge to/from Y),
        #   Y->W, Z->W, W->Z (W and Z are unrelated siblings; Y is a sink),
        # Required directed edges (per spec):
        #   Z->Y, W->Y (collider parents of Y).
        # Y->Z is NOT in the forbidden list per the user's clarification, so
        # it is allowed -- but the required Z->Y forces Z before Y in any
        # sampled topological order, which makes Y->Z order-forbidden in
        # practice (no DAG can have both Z->Y and Y->Z).
        allowed_edges=[
            ('X', 'Z'), ('X', 'W'),
            ('Y', 'Z'),
            ('Z', 'X'), ('Z', 'Y'),
            ('W', 'X'), ('W', 'Y'),
        ],
        # Fixed/true DAG used by mask_structure='fixed' and (if regenerated)
        # by the synthetic data generator. The square data shipped under
        # dat/paper_bound_datasets/graph=square-* was generated externally
        # (CTM with dat/cg/square.cg, which is not in this repo); we choose
        # one plausible orientation here that satisfies the bound semantics.
        # Not used for REINFORCE runs, which read edge_logits/order_logits.
        fixed_dag_edges=[('Z', 'Y'), ('W', 'Y'), ('X', 'Z'), ('X', 'W')],
        # No FORBIDDEN colliders -- the truth has Y as a collider Z->Y<-W.
        collider_patterns=[],
        # REQUIRED collider: penalize sampled DAGs that miss Z->Y<-W. This
        # is what enforces the user's "Z->Y, W->Y must both exist" spec.
        required_collider_patterns=[('Z', 'Y', 'W')],
        bound_kind='multi_backdoor_adjustment',
        # Three GT bound candidates: P(Y|X), sum_z P(Y|X,z)P(z),
        # sum_w P(Y|X,w)P(w). Lower/upper = min/max over these three.
        adjustment_variables=['Z', 'W'],
    ),
    # 'barley' is special: too large to learn unaided. Adjacency sampling
    # is constrained by --parent-adj using barley_equiv.cg + barley.cg
    # (see ParentAdjConfig). It has no entry under the standard sampler;
    # using --graph barley without --parent-adj will be rejected at the
    # pipeline boundary in stage 5.
    # The allowed_edges list is built programmatically below.

    'four_clique': GraphConfig(
        name='four_clique',
        variable_names=['X', 'Y', 'Z', 'W'],
        # No forbidden directed edges and no required edges (per spec):
        # the model is allowed to consider every directed edge between
        # the four variables, and must learn the structure unaided.
        allowed_edges=[
            ('X', 'Y'), ('X', 'Z'), ('X', 'W'),
            ('Y', 'X'), ('Y', 'Z'), ('Y', 'W'),
            ('Z', 'X'), ('Z', 'Y'), ('Z', 'W'),
            ('W', 'X'), ('W', 'Y'), ('W', 'Z'),
        ],
        # Plausible "all observables affect Y" DAG used only by
        # mask_structure='fixed' (not by REINFORCE). Picked to satisfy
        # acyclicity over [X, Z, W, Y] -- four_clique data is shipped
        # precomputed under dat/paper_bound_datasets/, so this fixed DAG
        # is for diagnostic / fixed-structure baselines only.
        fixed_dag_edges=[('X', 'Y'), ('X', 'Z'), ('X', 'W'),
                         ('Z', 'Y'), ('W', 'Y'), ('Z', 'W')],
        # No FORBIDDEN or REQUIRED collider patterns.
        collider_patterns=[],
        required_collider_patterns=[],
        bound_kind='multi_backdoor_adjustment',
        # Five GT bound candidates per the four_clique spec:
        #   P(Y), P(Y|X), sum_z P(Y|X,z)P(z), sum_w P(Y|X,w)P(w),
        #   sum_{z,w} P(Y|X,z,w) P(z,w).
        # Marginal P(Y) is included via include_marginal_in_bounds=True;
        # the joint (Z, W) entry below adds the joint backdoor candidate
        # alongside the two single-var ones.
        adjustment_variables=['Z', 'W', ['Z', 'W']],
        include_marginal_in_bounds=True,
    ),
}


def _build_barley_graph_config():
    """Build the barley GraphConfig by parsing dat/cg/barley[_equiv].cg.

    Done lazily-ish (at module import time, but after the rest of
    GRAPH_CONFIGS is populated, so a missing cg file does not block imports
    of unrelated graphs). The resulting entry is registered into
    GRAPH_CONFIGS.
    """
    base = _cg_dir()
    equiv_path = os.path.join(base, "barley_equiv.cg")
    gt_path = os.path.join(base, "barley.cg")
    if not (os.path.isfile(equiv_path) and os.path.isfile(gt_path)):
        # Not an error at import time -- get_graph_config('barley') will
        # raise its own clear error when actually requested.
        return None

    eq_nodes, eq_directed, eq_undirected = read_equiv_cg(equiv_path)
    parent_adj = build_parent_adj_config(
        graph_name='barley',
        intervened_var='sort',
        parent_set_candidates=[('sorttkv',), ('srtsize',), ('srtprot',)],
        cg_dir=base,
    )

    # allowed_edges = every '->' from equiv (always present)
    #               + GT-oriented '--' edges in non-intervention components
    #                 (always present)
    #               + BOTH directions of '--' edges in the intervention
    #                 component (sampled with the parent-adj XOR rule).
    allowed = list(parent_adj.always_present_edges)
    for (a, b) in parent_adj.intervention_pairs:
        allowed.append((a, b))
        allowed.append((b, a))

    # fixed_dag_edges: a single plausible orientation that is consistent
    # with the GT DAG. Used when mask_structure='fixed'. Just the GT.
    gt_nodes, gt_directed = _read_dag_cg(gt_path)
    fixed = [(str(s).upper(), str(d).upper()) for (s, d) in gt_directed]
    # Drop fixed edges that aren't in allowed_edges (defensive: GT may
    # contain edges that were not declared in equiv at all -- shouldn't
    # happen for barley but cheap to enforce).
    allowed_set = set(allowed)
    fixed = [e for e in fixed if e in allowed_set]

    return GraphConfig(
        name='barley',
        variable_names=eq_nodes,
        allowed_edges=allowed,
        fixed_dag_edges=fixed,
        # Bound semantics for barley match the metadata shipped with the
        # high-dim trial folders: do(sort) -> protein, conditional bound.
        bound_kind='conditional',
        parent_adj_config=parent_adj,
    )


_barley_cfg = _build_barley_graph_config()
if _barley_cfg is not None:
    GRAPH_CONFIGS['barley'] = _barley_cfg


def is_supported_graph(name):
    return name in GRAPH_CONFIGS


def supported_graph_names():
    return sorted(GRAPH_CONFIGS.keys())


def get_graph_config(name):
    if name not in GRAPH_CONFIGS:
        raise ValueError("Unknown graph '{}'. Supported: {}.".format(
            name, supported_graph_names()))
    return GRAPH_CONFIGS[name]
