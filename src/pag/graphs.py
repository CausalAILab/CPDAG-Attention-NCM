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
import itertools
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

    Captures the high-level RL-sampling pseudocode:

        Get chain components C_1, ..., C_n of the CPDAG E (the equiv file).
        Order so C_1..C_k intersect X (intervention vars), C_{k+1}..C_n disjoint.
        For each C_i with i in {k+1..n}: G_i = pdag_to_dag(C_i)  (precomputed).
        For each C_i with i in {1..k}:
          for each x in (X ∩ C_i):
            sample valid Pa(x) ⊂ Neighbors(x, C_i)  ~ Categorical(candidate_logits[x])
            orient (Pa(x) -> x) AND (x -> non-Pa neighbors) inside C_i
          C_i = pdag_to_mpdag(C_i)
          G_i = pdag_to_dag(C_i)
        Combine all G_i with the directed '->' edges from equiv to get the full DAG.

    Fields (variable refs are uppercase):
      always_present_directed_edges
        Tuple of (src, dst): the directed '->' edges in the equiv file.
        Always present in every sampled adjacency.

      intervention_vars
        Tuple of variable names to intervene on (in stable order).

      intervention_components
        Tuple of frozensets, one per chain component that contains at
        least one intervention variable.

      non_intervention_components
        Tuple of frozensets, one per chain component disjoint from
        ``intervention_vars``. (Singleton components with no '--' edges
        are excluded -- they have no edges to orient.)

      non_intervention_dag_edges
        Tuple of (src, dst) directed edges produced by running Dor-Tarsi
        on each non-intervention component. Computed ONCE at config
        build time, reused on every sample.

      candidates_by_var
        Mapping ``var_name -> tuple of frozensets``, one per intervention
        variable. Each inner frozenset is one valid candidate parent set
        ``Pa(x)``. The sampler draws ``Pa(x) ~ Categorical(candidate_logits[x])``.

      neighbors_by_var
        Mapping ``var_name -> tuple`` of x's '--'-neighbours in its chain
        component, in stable (sorted) order. Used by the sampler to
        orient ``x -> non-chosen-neighbour`` after picking ``Pa(x)``.

      component_of_var
        Mapping ``var_name -> frozenset`` (the chain component containing
        x). Defined for every intervention variable.

      undirected_edges_in_component
        Mapping ``frozenset(component) -> tuple of (u, v) sorted pairs``,
        listing the '--' edges entirely inside that component. Used by
        the sampler to assemble the per-component PDAG.
    """

    def __init__(self,
                 always_present_directed_edges,
                 intervention_vars,
                 intervention_components,
                 non_intervention_components,
                 non_intervention_dag_edges,
                 candidates_by_var,
                 neighbors_by_var,
                 component_of_var,
                 undirected_edges_in_component):
        self.always_present_directed_edges = tuple(
            (str(s).upper(), str(d).upper())
            for (s, d) in always_present_directed_edges)
        self.intervention_vars = tuple(
            str(v).upper() for v in intervention_vars)
        self.intervention_components = tuple(
            frozenset(str(v).upper() for v in c) for c in intervention_components)
        self.non_intervention_components = tuple(
            frozenset(str(v).upper() for v in c) for c in non_intervention_components)
        self.non_intervention_dag_edges = tuple(
            (str(s).upper(), str(d).upper())
            for (s, d) in non_intervention_dag_edges)
        self.candidates_by_var = {
            str(v).upper(): tuple(
                frozenset(str(p).upper() for p in cand) for cand in cands)
            for v, cands in candidates_by_var.items()
        }
        self.neighbors_by_var = {
            str(v).upper(): tuple(str(n).upper() for n in nbrs)
            for v, nbrs in neighbors_by_var.items()
        }
        self.component_of_var = {
            str(v).upper(): frozenset(str(n).upper() for n in c)
            for v, c in component_of_var.items()
        }
        # Re-key by frozenset (it is the canonical id for a component).
        self.undirected_edges_in_component = {
            frozenset(str(v).upper() for v in comp): tuple(
                tuple(sorted((str(a).upper(), str(b).upper()))) for (a, b) in edges)
            for comp, edges in undirected_edges_in_component.items()
        }

        # Sanity checks.
        if not self.intervention_vars:
            raise ValueError("intervention_vars must be non-empty.")
        for v in self.intervention_vars:
            if v not in self.candidates_by_var:
                raise ValueError(
                    "intervention var {!r} has no entry in candidates_by_var".format(v))
            if v not in self.component_of_var:
                raise ValueError(
                    "intervention var {!r} has no entry in component_of_var".format(v))
            for cand in self.candidates_by_var[v]:
                for parent in cand:
                    if parent not in self.component_of_var[v]:
                        raise ValueError(
                            "candidate parent {!r} for {!r} not in its component {}".format(
                                parent, v, sorted(self.component_of_var[v])))
                    if parent == v:
                        raise ValueError(
                            "{!r} cannot be its own parent-set member".format(v))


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


def _build_per_component_pdag(component_names, name_to_idx, eq_undirected_norm):
    """Build a small PDAG numpy array (int) for a single chain component.

    Returns ``(P, local_index)`` where ``P`` has shape ``(|component|, |component|)``
    with all '--' edges in the component represented as ``P[i,j] = P[j,i] = 1``,
    and ``local_index[name] = i`` maps a global variable name to its row in P.
    """
    import numpy as np
    nodes = sorted(component_names, key=lambda v: name_to_idx[v])
    local = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    P = np.zeros((n, n), dtype=np.int64)
    for (a, b) in eq_undirected_norm:
        if a in local and b in local:
            P[local[a], local[b]] = 1
            P[local[b], local[a]] = 1
    return P, local, nodes


def _enumerate_valid_parent_sets(x, neighbors, P_component, local_index):
    """Return all subsets of ``neighbors`` that are MEC-valid as Pa(x).

    A subset is valid iff orienting (Pa -> x) AND (x -> non-Pa neighbors)
    leaves a PDAG that admits a Meek-closed Dor-Tarsi extension WITHOUT
    creating any new unshielded v-structure at x.

    Practically: x acquires multiple parents (|Pa| > 1) iff every pair
    of Pa members is adjacent in the component PDAG (otherwise an
    unshielded collider at x is implied). Since the equiv file's
    components are typically sparse, this prunes most multi-parent sets.

    We do a brute-force enumeration over the 2^|N(x)| subsets and check
    pairwise adjacency among Pa members.
    """
    import itertools
    valid = []
    n_nbr = len(neighbors)
    nbr_local = [local_index[n] for n in neighbors]
    x_local = local_index[x]
    for r in range(n_nbr + 1):
        for combo in itertools.combinations(range(n_nbr), r):
            # Check pairwise adjacency among Pa members in the component.
            ok = True
            for i, j in itertools.combinations(combo, 2):
                ai, bi = nbr_local[i], nbr_local[j]
                # adjacent if either P[ai,bi] or P[bi,ai] is 1.
                if P_component[ai, bi] == 0 and P_component[bi, ai] == 0:
                    ok = False
                    break
            if ok:
                valid.append(frozenset(neighbors[k] for k in combo))
    return tuple(valid)


def build_parent_adj_config(graph_name, intervention_vars,
                            candidates_by_var=None,
                            cg_dir=None):
    """Compute a :class:`ParentAdjConfig` for ``graph_name``.

    Reads ``{graph_name}_equiv.cg`` (must exist). Does NOT read
    ``{graph_name}.cg`` -- non-intervention component orientations are
    derived from the equiv file's MEC via Meek + Dor-Tarsi (lowest-index
    sink), not from the ground-truth DAG.

    Parameters
    ----------
    graph_name : str
    intervention_vars : iterable of str
        Variables to intervene on. Each one's chain component becomes an
        "intervention component"; sampling per-step picks Pa(x) for each.
    candidates_by_var : dict[str, iterable[iterable[str]]] or None
        Per-variable candidate parent sets. If ``None`` (default), all
        MEC-valid Pa(x) are auto-enumerated for each x. Pass an explicit
        list to restrict (e.g. exclude the empty set, or pin a singleton).
    """
    import numpy as np
    from .pdag import meek_closure, dor_tarsi

    base = cg_dir if cg_dir is not None else _cg_dir()
    equiv_path = os.path.join(base, "{}_equiv.cg".format(graph_name))
    eq_nodes, eq_directed, eq_undirected = read_equiv_cg(equiv_path)

    nodes_upper = [str(n).upper() for n in eq_nodes]
    name_to_idx = {n: i for i, n in enumerate(nodes_upper)}
    eq_undirected_norm = [
        (str(a).upper(), str(b).upper()) for (a, b) in eq_undirected]
    intervention_set = {str(v).upper() for v in intervention_vars}
    intervention_order = tuple(str(v).upper() for v in intervention_vars)

    for v in intervention_set:
        if v not in name_to_idx:
            raise ValueError(
                "intervention variable {!r} not present in graph '{}' nodes".format(
                    v, graph_name))

    # Chain components of the '--'-only subgraph (singletons included).
    components = _connected_components(nodes_upper, eq_undirected_norm)

    # Bucket components: intervention vs non-intervention.
    intervention_components = []
    non_intervention_components = []
    for comp in components:
        comp_set = frozenset(comp)
        if comp_set & intervention_set:
            intervention_components.append(comp_set)
        else:
            non_intervention_components.append(comp_set)

    # For each variable, find its component (only meaningful for intervention vars).
    component_of_var = {}
    for v in intervention_set:
        for comp in intervention_components:
            if v in comp:
                component_of_var[v] = comp
                break

    # For each variable, '--'-neighbours within its component.
    neighbors_by_var = {}
    for v in intervention_set:
        comp = component_of_var[v]
        nbrs = []
        for (a, b) in eq_undirected_norm:
            if a in comp and b in comp:
                if a == v and b != v:
                    nbrs.append(b)
                elif b == v and a != v:
                    nbrs.append(a)
        # Stable order by global var index.
        nbrs = sorted(set(nbrs), key=lambda n: name_to_idx[n])
        neighbors_by_var[v] = tuple(nbrs)

    # '--' edges grouped by component (used by the sampler to assemble PDAGs).
    undirected_edges_in_component = {}
    for comp in intervention_components + non_intervention_components:
        edges = []
        for (a, b) in eq_undirected_norm:
            if a in comp and b in comp:
                edges.append(tuple(sorted((a, b))))
        undirected_edges_in_component[comp] = tuple(sorted(set(edges)))

    # Auto-enumerate MEC-valid Pa(x) candidates for any var lacking an
    # explicit list.
    if candidates_by_var is None:
        candidates_by_var = {}
    candidates_by_var = {str(k).upper(): v for k, v in candidates_by_var.items()}
    final_candidates = {}
    for v in intervention_set:
        comp = component_of_var[v]
        nbrs = neighbors_by_var[v]
        P_comp, local_idx, _ = _build_per_component_pdag(
            comp, name_to_idx, eq_undirected_norm)
        if v in candidates_by_var:
            user_cands = tuple(frozenset(str(p).upper() for p in c)
                               for c in candidates_by_var[v])
            # Validate that each user-supplied candidate is MEC-valid.
            valid_set = set(_enumerate_valid_parent_sets(v, nbrs, P_comp, local_idx))
            for cand in user_cands:
                if cand not in valid_set:
                    raise ValueError(
                        "Pa({}) candidate {} is not MEC-valid for graph '{}'."
                        " Valid candidates would be: {}".format(
                            v, sorted(cand), graph_name,
                            [sorted(c) for c in sorted(valid_set, key=lambda s: (len(s), sorted(s)))]))
            final_candidates[v] = user_cands
        else:
            final_candidates[v] = _enumerate_valid_parent_sets(
                v, nbrs, P_comp, local_idx)

    # Pre-compute Dor-Tarsi DAGs for non-intervention components ONCE.
    non_intervention_dag_edges = []
    for comp in non_intervention_components:
        if not undirected_edges_in_component.get(comp):
            # Singleton (no '--' edges) -- nothing to orient.
            continue
        P_comp, local_idx, comp_nodes = _build_per_component_pdag(
            comp, name_to_idx, eq_undirected_norm)
        G = dor_tarsi(meek_closure(P_comp))
        for i in range(len(comp_nodes)):
            for j in range(len(comp_nodes)):
                if G[i, j] == 1 and G[j, i] == 0:
                    non_intervention_dag_edges.append((comp_nodes[i], comp_nodes[j]))

    always_present_directed_edges = [
        (str(s).upper(), str(d).upper()) for (s, d) in eq_directed]

    return ParentAdjConfig(
        always_present_directed_edges=always_present_directed_edges,
        intervention_vars=intervention_order,
        intervention_components=intervention_components,
        non_intervention_components=non_intervention_components,
        non_intervention_dag_edges=non_intervention_dag_edges,
        candidates_by_var=final_candidates,
        neighbors_by_var=neighbors_by_var,
        component_of_var=component_of_var,
        undirected_edges_in_component=undirected_edges_in_component,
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
        dataset_name=None,
        high_dim_variables=None,
    ):
        self.name = str(name)
        # Name used to locate dataset folders / files on disk. Defaults to
        # the graph name; several configs can share one dataset (e.g. the
        # per-gene 'genes_do*' configs all load 'graph=genes-...').
        self.dataset_name = str(dataset_name) if dataset_name is not None else self.name
        self.variable_names = [str(v).upper() for v in variable_names]
        self._name_to_idx = {v: i for i, v in enumerate(self.variable_names)}
        # Variables that become d-dim under --dim d. None keeps the legacy
        # convention (X and Y scalar, everything else d-dim).
        if high_dim_variables is None:
            self.high_dim_variables = None
        else:
            self.high_dim_variables = tuple(str(v).upper() for v in high_dim_variables)
            for v in self.high_dim_variables:
                if v not in self._name_to_idx:
                    raise ValueError(
                        "high_dim_variables entry '{}' is not in variable_names {}.".format(
                            v, self.variable_names))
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
            unknown = set()
            for (s, d) in parent_adj_config.always_present_directed_edges:
                if s not in self._name_to_idx: unknown.add(s)
                if d not in self._name_to_idx: unknown.add(d)
            for v in parent_adj_config.intervention_vars:
                if v not in self._name_to_idx: unknown.add(v)
            for comp in (parent_adj_config.intervention_components
                         + parent_adj_config.non_intervention_components):
                for v in comp:
                    if v not in self._name_to_idx: unknown.add(v)
            if unknown:
                raise ValueError(
                    "parent_adj_config references unknown variables: {}".format(
                        sorted(unknown)))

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


def _build_parent_adj_graph_config(name, intervention_vars, equiv_name=None,
                                   bound_kind='conditional',
                                   high_dim_variables=None):
    """Build a --parent-adj GraphConfig by parsing ``dat/cg/{equiv_name}_equiv.cg``.

    Chain components are computed, intervention components carry per-x
    parent-set candidates, and non-intervention components are
    pre-extended with Dor-Tarsi (no GT peek). ``equiv_name`` defaults to
    ``name``; when it differs, the config loads its datasets under
    ``equiv_name`` too (several configs sharing one graph file / dataset,
    differing only in the intervention variable). Returns None if the
    equiv file is missing, so ``get_graph_config(name)`` raises a clear
    error when first requested.
    """
    equiv_name = name if equiv_name is None else equiv_name
    base = _cg_dir()
    equiv_path = os.path.join(base, "{}_equiv.cg".format(equiv_name))
    if not os.path.isfile(equiv_path):
        return None

    eq_nodes, eq_directed, eq_undirected = read_equiv_cg(equiv_path)

    # Pa(x) candidates are auto-enumerated over the MEC -- no manual
    # whitelist -- so the sampler covers every valid orientation choice.
    parent_adj = build_parent_adj_config(
        graph_name=equiv_name,
        intervention_vars=intervention_vars,
        candidates_by_var=None,
        cg_dir=base,
    )

    # allowed_edges: every '->' from equiv + every directed edge ANY
    # sample could produce. With the new sampler the latter includes:
    #   * Both directions of every '--' edge in any intervention component
    #     (sampler may orient either way depending on Pa(x) choice).
    #   * Pre-computed Dor-Tarsi orientations for non-intervention
    #     components (fixed; only one direction).
    allowed = list((str(s).upper(), str(d).upper()) for (s, d) in eq_directed)
    allowed += list(parent_adj.non_intervention_dag_edges)
    for comp in parent_adj.intervention_components:
        for (a, b) in parent_adj.undirected_edges_in_component.get(comp, ()):
            allowed.append((a, b))
            allowed.append((b, a))
    # De-dup while preserving order.
    seen = set(); allowed_unique = []
    for e in allowed:
        if e not in seen:
            seen.add(e); allowed_unique.append(e)
    allowed = allowed_unique

    # fixed_dag_edges: pick one self-consistent DAG. Easiest: equiv '->'
    # edges + the non-intervention Dor-Tarsi orientations + Dor-Tarsi
    # extension of each intervention component with Pa(x) = empty for
    # every x (so x is the root of its component and orients edges OUT).
    # Compute that on the fly.
    import numpy as np
    name_to_idx = {n: i for i, n in enumerate(parent_adj.intervention_vars + ())}
    # Re-derive name_to_idx properly (parent_adj_vars only has intervention vars).
    full_name_to_idx = {n.upper(): i for i, n in enumerate(eq_nodes)}
    fixed = list((str(s).upper(), str(d).upper()) for (s, d) in eq_directed)
    fixed += list(parent_adj.non_intervention_dag_edges)
    for comp in parent_adj.intervention_components:
        comp_nodes = sorted(comp, key=lambda v: full_name_to_idx[v])
        local = {v: i for i, v in enumerate(comp_nodes)}
        n = len(comp_nodes)
        P = np.zeros((n, n), dtype=np.int64)
        # Start with every '--' edge in the component.
        for (a, b) in parent_adj.undirected_edges_in_component.get(comp, ()):
            P[local[a], local[b]] = 1
            P[local[b], local[a]] = 1
        # Apply Pa(x) = first candidate (singleton) for each intervention
        # x in this component, just to anchor a fixed DAG. (Used only by
        # mask_structure='fixed'; not by REINFORCE.)
        for x in parent_adj.intervention_vars:
            if x not in comp:
                continue
            cands = parent_adj.candidates_by_var[x]
            if not cands:
                continue
            chosen = list(cands[0])
            x_local = local[x]
            for nbr in parent_adj.neighbors_by_var[x]:
                nbr_local = local[nbr]
                if nbr in chosen:
                    P[x_local, nbr_local] = 0  # nbr -> x
                else:
                    P[nbr_local, x_local] = 0  # x -> nbr
        from .pdag import meek_closure, dor_tarsi
        G = dor_tarsi(meek_closure(P))
        for i in range(n):
            for j in range(n):
                if G[i, j] == 1 and G[j, i] == 0:
                    fixed.append((comp_nodes[i], comp_nodes[j]))
    # Restrict fixed to entries in allowed.
    allowed_set = set(allowed)
    fixed = [e for e in fixed if e in allowed_set]
    # De-dup.
    seen = set(); fixed_unique = []
    for e in fixed:
        if e not in seen:
            seen.add(e); fixed_unique.append(e)
    fixed = fixed_unique

    return GraphConfig(
        name=name,
        variable_names=eq_nodes,
        allowed_edges=allowed,
        fixed_dag_edges=fixed,
        bound_kind=bound_kind,
        parent_adj_config=parent_adj,
        dataset_name=equiv_name,
        high_dim_variables=high_dim_variables,
    )


def _build_barley_graph_config():
    # Default barley experiment: joint intervention on 'sort' and
    # 'saatid' (matches the metadata shipped in dat/barley-multi, where
    # bound_do = {sort=0, saatid=0}). Bound semantics match the metadata
    # shipped with the high-dim trial folders: do(sort) -> protein,
    # conditional bound.
    return _build_parent_adj_graph_config(
        'barley', intervention_vars=['sort', 'saatid'], bound_kind='conditional')


_barley_cfg = _build_barley_graph_config()
if _barley_cfg is not None:
    GRAPH_CONFIGS['barley'] = _barley_cfg


# 'genes': I_1 -> {X, Y, Z} -> I_2 -> R with an unoriented X -- Y -- Z
# triangle (dat/cg/genes_equiv.cg). One config per intervened gene, all
# sharing the 'genes' dataset: the --parent-adj sampler draws Pa(x) for
# the intervened gene(s), so 'genes_dox' pairs with --query-do X=...,
# 'genes_doy' with Y=..., 'genes_doz' with Z=....
# Under --dim d only I_1 and I_2 are d-dim; genes and R stay scalar.
# Ground-truth bounds come from the dataset's metadata file.
# Joint interventions get their own configs too: 'genes_doxz' pairs with
# --query-do X=...,Z=..., 'genes_doxyz' with all three.
for _r in (1, 2, 3):
    for _set in itertools.combinations(('X', 'Y', 'Z'), _r):
        _genes_cfg = _build_parent_adj_graph_config(
            'genes_do{}'.format(''.join(_set).lower()),
            intervention_vars=list(_set),
            equiv_name='genes',
            high_dim_variables=['I_1', 'I_2'],
        )
        if _genes_cfg is not None:
            GRAPH_CONFIGS[_genes_cfg.name] = _genes_cfg


def is_supported_graph(name):
    return name in GRAPH_CONFIGS


def supported_graph_names():
    return sorted(GRAPH_CONFIGS.keys())


def get_graph_config(name):
    if name not in GRAPH_CONFIGS:
        raise ValueError("Unknown graph '{}'. Supported: {}.".format(
            name, supported_graph_names()))
    return GRAPH_CONFIGS[name]


