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
      ``{P(target | do_var), sum_z P(target | do_var, Z=z) P(Z=z),
        sum_w P(target | do_var, W=w) P(W=w), ...}`` -- one adjusted
      estimate per variable in ``adjustment_variables``. The marginal
      ``P(target)`` is NOT included in the candidate set (callers that
      want it for logging can read ``p_marginal`` from the bound dict).
* ``required_collider_patterns`` is the dual of ``collider_patterns``:
  triples ``(parent1, mid, parent2)`` whose absence is penalised. The
  collider_penalty term adds ``(1 - adj[p1, mid] * adj[p2, mid])`` per
  triple, pushing the model to include the collider.
"""
import torch as T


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
        # 'multi_backdoor_adjustment'). Internally store as a list, with
        # ``adjustment_variable`` exposed as the first element for backwards
        # compatibility with callers that read it as a string.
        if adjustment_variables is not None and adjustment_variable is not None:
            raise ValueError(
                "Cannot pass both adjustment_variable and adjustment_variables.")
        if adjustment_variables is not None:
            adj_list = [str(v).upper() for v in adjustment_variables]
        elif adjustment_variable is not None:
            adj_list = [str(adjustment_variable).upper()]
        else:
            adj_list = []
        for adj in adj_list:
            if adj not in self._name_to_idx:
                raise ValueError(
                    "adjustment variable '{}' is not in variable_names {}.".format(
                        adj, self.variable_names))
        self.adjustment_variables = adj_list
        self.adjustment_variable = adj_list[0] if adj_list else None
        if self.bound_kind == 'backdoor_adjustment' and len(adj_list) != 1:
            raise ValueError(
                "bound_kind='backdoor_adjustment' requires exactly one"
                " adjustment_variable; got {}.".format(adj_list))
        if self.bound_kind == 'multi_backdoor_adjustment' and len(adj_list) < 2:
            raise ValueError(
                "bound_kind='multi_backdoor_adjustment' requires at least two"
                " adjustment_variables; got {}.".format(adj_list))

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
        variable_names=['X', 'Y', 'Z'],
        allowed_edges=[('X', 'Y'), ('Y', 'X'), ('Y', 'Z'), ('Z', 'Y')],
        fixed_dag_edges=[('X', 'Y'), ('Y', 'Z')],
        collider_patterns=[('X', 'Y', 'Z')],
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
}


def is_supported_graph(name):
    return name in GRAPH_CONFIGS


def supported_graph_names():
    return sorted(GRAPH_CONFIGS.keys())


def get_graph_config(name):
    if name not in GRAPH_CONFIGS:
        raise ValueError("Unknown graph '{}'. Supported: {}.".format(
            name, supported_graph_names()))
    return GRAPH_CONFIGS[name]
