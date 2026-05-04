import contextlib
import math

import torch as T
import torch.nn as nn
import torch.nn.functional as F

from .graphs import get_graph_config


class SimpleMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, num_layers=2, activation=nn.GELU):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        layers = []
        in_dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(activation())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

        self.net.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)


class LearnableDAGAttentionMask(nn.Module):
    """Graph-agnostic learnable adjacency mask.

    The structural prior of which directed edges are allowed is loaded from
    ``src.pag.graphs.GRAPH_CONFIGS``. Edge logits are sized to the number of
    allowed edges in that graph, and the hard attention mask plus the soft
    gate matrix are derived from the graph's allowed-edge layout.

    See ``src/pag/graphs.py`` for how to add new graphs without touching this
    file.
    """

    EDGE_PAIR_MODES = ("independent", "exclusive2")

    def __init__(
        self,
        seq_len,
        graph="chain",
        mask_structure="learnable",
        dag_constraint="dagma",
        dagma_s=2.0,
        hard_mask_value=1e4,
        init_edge_logit=0,
        init_edge_logit_std=1.0,
        adjacency_normalization="none",
        gate_floor=0.05,
        dag_constraint_normalize=False,
        edge_pair_mode="independent",
        parent_adj_mode=False,
    ):
        super().__init__()
        self.graph_config = get_graph_config(graph)
        n = self.graph_config.num_variables
        if seq_len != 2 * n:
            raise ValueError(
                "seq_len={} does not match graph '{}' which expects 2*N={}.".format(
                    seq_len, graph, 2 * n))
        if mask_structure not in {"learnable", "fixed", "fixed-chain"}:
            raise ValueError("mask_structure must be 'learnable' or 'fixed'.")
        if adjacency_normalization not in {"none", "sum"}:
            raise ValueError("adjacency_normalization must be 'none' or 'sum'.")
        if dag_constraint not in {"dagma", "notears"}:
            raise ValueError("dag_constraint must be 'dagma' or 'notears'.")
        if dag_constraint == "dagma" and dagma_s <= 0:
            raise ValueError("dagma_s must be positive.")
        if gate_floor < 0 or gate_floor >= 1:
            raise ValueError("gate_floor must lie in [0, 1).")
        if edge_pair_mode not in self.EDGE_PAIR_MODES:
            raise ValueError(
                "edge_pair_mode must be one of {}, got {!r}.".format(
                    self.EDGE_PAIR_MODES, edge_pair_mode))
        # 'fixed-chain' is the legacy alias for 'fixed'; both pin the
        # adjacency to graph_config.fixed_dag_edges.
        if mask_structure == "fixed-chain":
            mask_structure = "fixed"

        self.graph = graph
        self.mask_structure = mask_structure
        self.seq_len = seq_len
        self.num_variables = n
        self.num_edges = self.graph_config.num_allowed_edges
        self.dag_constraint = dag_constraint
        self.dagma_s = dagma_s
        self.hard_mask_value = hard_mask_value
        self.adjacency_normalization = adjacency_normalization
        self.gate_floor = gate_floor
        # When True, normalize the acyclicity penalty by ||W o W||_1 + eps so
        # that uniformly shrinking every edge does NOT trivially reduce the
        # penalty. Makes the penalty depend on the *shape* (which edges are
        # present) rather than the *scale* of W. See dag_penalty().
        self.dag_constraint_normalize = bool(dag_constraint_normalize)

        # Edge layout: ((edge_idx, src_idx, dst_idx), ...). Frozen after
        # construction; accessed by sample_hard_adjacency, project to order,
        # and the pipeline's MAP decode.
        self._edge_positions = self.graph_config.edge_position_tuples()

        # Optional 2-way-softmax constraint on bidirectional edge pairs.
        # When edge_pair_mode='exclusive2', for each pair (k_fwd, k_rev) of
        # bidirectional edges we set p(s->d) = sigmoid(logit_fwd - logit_rev)
        # and p(d->s) = 1 - p(s->d), so the two probabilities sum to 1
        # (no "both" or "neither" outcome at the soft-prob level).
        # Singleton edges (no reverse direction in allowed_edges) are
        # deterministically pinned to 1.0 -- under the exclusive2 prior
        # ("every entry in allowed_edges represents a slot where an edge
        # MUST exist"), a singleton has no alternative direction, so it
        # is structurally guaranteed to be present.
        self.edge_pair_mode = edge_pair_mode
        edge_pairs, edge_singletons = self.graph_config.edge_pair_layout()
        self._edge_pair_indices = edge_pairs        # tuple of (k_fwd, k_rev)
        self._edge_singleton_indices = edge_singletons   # tuple of k
        if edge_pair_mode == "exclusive2" and not edge_pairs:
            # Asking for the constrained mode on a graph with zero
            # bidirectional pairs is almost certainly a user mistake.
            raise ValueError(
                "edge_pair_mode='exclusive2' requested on graph '{}' which has"
                " no bidirectional edge pairs in allowed_edges; the flag would"
                " be a silent no-op.".format(graph))

        # Required-collider pinning under exclusive2: each pattern
        # (p1, mid, p2) declared by the graph means BOTH p1->mid and
        # p2->mid are required. Under exclusive2 we pin those edges to 1
        # deterministically and pin the reverse direction of any paired
        # required edge to 0. The reverse pinning matters: it forces the
        # softmax mass entirely onto the required orientation rather than
        # leaving it to the soft --lambda-collider penalty to fight for.
        # Implementation note: pinning is built ONCE here so that
        # ``edge_probs`` and ``sample_hard_adjacency`` can short-circuit
        # to the deterministic value cheaply per-step. In 'independent'
        # mode this whole block is a no-op (the two sets stay empty), so
        # legacy behavior is unaffected.
        self._pinned_present_indices = ()  # tuple of edge-idx -> p_k = 1
        self._pinned_absent_indices = ()   # tuple of edge-idx -> p_k = 0
        if edge_pair_mode == "exclusive2":
            edge_to_idx = {edge: k for k, edge in enumerate(self.graph_config.allowed_edges)}
            pair_partner = {}  # k_fwd -> k_rev (and vice versa)
            for k_fwd, k_rev in edge_pairs:
                pair_partner[k_fwd] = k_rev
                pair_partner[k_rev] = k_fwd
            present, absent = set(), set()
            conflicts = []
            for p1, mid, p2 in self.graph_config.required_collider_patterns:
                for parent in (p1, p2):
                    edge = (parent, mid)
                    k = edge_to_idx.get(edge)
                    if k is None:
                        # The graph config declares a required collider whose
                        # parent->mid direction is not even in allowed_edges.
                        # Refuse: the collider can never be satisfied by the
                        # model and silently dropping the constraint would be
                        # confusing. (Independent mode does not raise here
                        # because the soft collider penalty still operates
                        # on whatever soft adjacency entry exists; under
                        # pinning we want the contradiction surfaced.)
                        raise ValueError(
                            "graph '{}' declares required collider {!r} but"
                            " {}->{} is not in allowed_edges; cannot pin under"
                            " edge_pair_mode='exclusive2'.".format(
                                graph, (p1, mid, p2), parent, mid))
                    present.add(k)
                    if k in pair_partner:
                        absent.add(pair_partner[k])
            for k in present & absent:
                src, dst = self.graph_config.allowed_edges[k]
                conflicts.append("{}->{} required as both PRESENT and ABSENT".format(src, dst))
            if conflicts:
                raise ValueError(
                    "graph '{}' has conflicting required_collider_patterns under"
                    " edge_pair_mode='exclusive2': {}.".format(graph, "; ".join(conflicts)))
            self._pinned_present_indices = tuple(sorted(present))
            self._pinned_absent_indices = tuple(sorted(absent))

        allow = self.graph_config.attention_allow_mask()
        self.register_buffer('allow_mask', allow)
        hard_mask = T.full((seq_len, seq_len), -hard_mask_value)
        hard_mask = T.where(allow, T.zeros_like(hard_mask), hard_mask)
        self.register_buffer('hard_mask', hard_mask)

        # --parent-adj: dispatch to a constrained sampler (parent-set
        # categorical + Plackett-Luce over the intervention component).
        # Most other code paths short-circuit here; see _sample_hard_adjacency
        # _parent_adj for the sampling logic.
        self.parent_adj_mode = bool(parent_adj_mode)
        if self.parent_adj_mode:
            if self.graph_config.parent_adj_config is None:
                raise ValueError(
                    "parent_adj_mode=True requires graph '{}' to declare a"
                    " parent_adj_config.".format(graph))
            if self.mask_structure != "learnable":
                raise ValueError(
                    "parent_adj_mode is only meaningful when mask_structure="
                    "'learnable'; got '{}'.".format(self.mask_structure))

        # Source -> target adjacency over observed variables. Storage uses
        # the convention adjacency[src, dst] = edge weight from src to dst.
        if self.mask_structure == "fixed":
            self.register_buffer(
                'fixed_adjacency', self.graph_config.fixed_adjacency_tensor())
            self.register_parameter('edge_logits', None)
            self.register_parameter('order_logits', None)
        else:
            edge_logits = T.full((self.num_edges,), float(init_edge_logit), dtype=T.float32)
            if init_edge_logit_std > 0:
                edge_logits = edge_logits + init_edge_logit_std * T.randn(self.num_edges)
            self.edge_logits = nn.Parameter(edge_logits)
            # --- order_logits for Plackett-Luce topological-order sampling.
            # One score per observed variable. Higher score => earlier in
            # the sampled topological order. Initialized to small random
            # values so the initial distribution over the N! orders is
            # near-uniform but not symmetric.
            self.order_logits = nn.Parameter(init_edge_logit_std * T.randn(n))

        if self.parent_adj_mode:
            self._init_parent_adj_state(init_edge_logit_std)

        self.register_buffer('frozen_adjacency', T.zeros(n, n))
        self.register_buffer('has_frozen_adjacency', T.tensor(False, dtype=T.bool))
        # Override adjacency for REINFORCE-based sampling. When non-None,
        # the attention gate matrix is built from this NxN binary tensor
        # instead of edge_logits. Always a detached sample, so no gradient
        # flows through it to edge_logits / order_logits (those receive
        # gradient only via log_prob_W in the REINFORCE surrogate).
        self._override_adjacency = None

    # Backwards-compat: keep the legacy attribute used by external tests
    # to inspect the edge layout.
    @property
    def _EDGE_POSITIONS(self):
        return self._edge_positions

    def _uses_hard_observed_adjacency(self):
        if self.mask_structure == "fixed":
            return True
        if bool(self.has_frozen_adjacency.item()):
            return True
        if self._override_adjacency is not None:
            return True
        return False

    def _init_parent_adj_state(self, init_std):
        """One-time setup for parent_adj_mode: precompute edge indices,
        component layout, and allocate the constrained sampler's learnable
        parameters (parent-set categorical + intervention-component Plackett-Luce)."""
        pa = self.graph_config.parent_adj_config
        gc = self.graph_config
        edge_to_idx = {edge: k for k, edge in enumerate(gc.allowed_edges)}

        # 1. Indices of always-present edges.
        self._pa_always_present_indices = tuple(sorted(
            edge_to_idx[(s, d)] for (s, d) in pa.always_present_edges))

        # 2. Intervention pair indices: for each unordered (a, b), store
        # both directed edge indices so the sampler can flip a single bit
        # to choose a->b or b->a.
        intervention = []
        for (a, b) in pa.intervention_pairs:
            k_ab = edge_to_idx[(a, b)]
            k_ba = edge_to_idx[(b, a)]
            intervention.append((a, b, k_ab, k_ba))
        self._pa_intervention_pair_indices = tuple(intervention)

        # 3. Intervention component members (uppercase names + global var indices).
        comp_names = sorted(pa.intervention_component, key=lambda v: gc.name_to_idx(v))
        self._pa_component_var_names = tuple(comp_names)
        self._pa_component_var_indices = tuple(gc.name_to_idx(v) for v in comp_names)
        self._pa_component_pos_of = {v: i for i, v in enumerate(comp_names)}
        self._pa_intervened_position_in_component = self._pa_component_pos_of[pa.intervened_var]
        self._pa_intervened_var_idx = gc.name_to_idx(pa.intervened_var)

        # 4. Candidates as positions within the component.
        self._pa_candidates_component_positions = tuple(
            tuple(self._pa_component_pos_of[v] for v in cand)
            for cand in pa.parent_set_candidates
        )

        # 5. Learnable parameters: candidate Categorical + per-component-member
        # Plackett-Luce scores. Init small random so the initial categorical
        # is near-uniform.
        n_cand = len(self._pa_candidates_component_positions)
        n_comp = len(self._pa_component_var_indices)
        scale = float(init_std) if init_std > 0 else 0.1
        self.candidate_logits = nn.Parameter(scale * T.randn(n_cand))
        self.intervention_order_logits = nn.Parameter(scale * T.randn(n_comp))

    def edge_probs(self, detach=False):
        """Per-edge presence probability vector ``p_k`` over allowed edges.

        Branches on ``edge_pair_mode``:
          * ``'independent'`` (default): ``p_k = sigmoid(edge_logits[k])``
            for every allowed edge -- the legacy independent-Bernoulli
            interpretation, fully backwards-compatible with all prior
            sweeps. Probabilities of (s->d) and (d->s) are unconstrained
            so ``p(s->d) + p(d->s)`` lies anywhere in [0, 2].
          * ``'exclusive2'``: encodes the prior "every entry in
            ``allowed_edges`` represents a slot where an edge MUST exist;
            the only learnable thing is which direction (when both are
            allowed)." Concretely:
            - For every paired ``(k_fwd, k_rev)`` we apply a 2-way
              softmax on the pair logits, i.e.
              ``p(s->d) = sigmoid(logit_fwd - logit_rev)`` and
              ``p(d->s) = 1 - p(s->d)``. The two probabilities sum to 1
              exactly.
            - For every SINGLETON edge (no reverse counterpart in
              ``allowed_edges``) we set ``p_k = 1.0`` deterministically.
              A singleton has no alternative direction, so under the
              "an edge must exist here" prior it is structurally
              guaranteed to be present. Its ``edge_logits[k]`` becomes
              vestigial -- no gradient flows through ``edge_probs`` to
              it (sampling is deterministic).
            - For every required collider ``(p1, mid, p2)`` declared on
              the graph, BOTH parent edges ``p1->mid`` and ``p2->mid``
              are pinned to ``p = 1`` (overriding the pair softmax) and
              the reverse direction ``mid->p1`` / ``mid->p2`` of any
              paired required edge is pinned to ``p = 0``. The resulting
              edges become deterministic; their logits are vestigial in
              the same sense as singletons. The soft
              ``--lambda-collider`` penalty becomes redundant for these
              required-collider edges (it still applies to forbidden
              colliders).

        ``detach=True`` returns a copy with no grad attached -- useful for
        the pipeline's confidence / MAP-decode helpers.
        """
        if self.parent_adj_mode:
            # Parent-adj: edge_logits are vestigial. The soft-penalty paths
            # (DAG / L1 / collider) are short-circuited to zero in this
            # mode, so this heuristic value is only used by attention gates
            # and validation logging. Always-present edges contribute 1.0;
            # intervention-pair edges contribute their MARGINAL presence
            # probability under (candidate Categorical, P-L order), which
            # reduces to 0.5 for the symmetric init -- precise marginals
            # require summing over candidates and order positions, not
            # worth computing here.
            device = self.candidate_logits.device
            probs = T.zeros(self.num_edges, device=device, dtype=T.float32)
            if self._pa_always_present_indices:
                idx = T.tensor(self._pa_always_present_indices,
                               device=device, dtype=T.long)
                probs = probs.index_put((idx,), T.ones(len(idx), device=device))
            for _, _, k_ab, k_ba in self._pa_intervention_pair_indices:
                probs = probs.clone()
                probs[k_ab] = 0.5
                probs[k_ba] = 0.5
            if detach:
                return probs.detach()
            return probs
        logits = self.edge_logits.detach() if detach else self.edge_logits
        if self.edge_pair_mode == "independent":
            return T.sigmoid(logits)

        # exclusive2: per-edge probability vector with paired entries from
        # the 2-way softmax (gradient flows to BOTH logits in the pair via
        # the difference) and singletons pinned to 1.0 (deterministic; no
        # gradient to the singleton's logit through this term). We assemble
        # the vector via index_put on a fresh zeros tensor so autograd
        # tracks each contribution cleanly.
        probs = logits.new_zeros(logits.shape[0])
        if self._edge_pair_indices:
            fwd_idx = T.tensor([p[0] for p in self._edge_pair_indices],
                               device=logits.device, dtype=T.long)
            rev_idx = T.tensor([p[1] for p in self._edge_pair_indices],
                               device=logits.device, dtype=T.long)
            p_fwd = T.sigmoid(logits[fwd_idx] - logits[rev_idx])
            probs = probs.index_put((fwd_idx,), p_fwd)
            probs = probs.index_put((rev_idx,), 1.0 - p_fwd)
        if self._edge_singleton_indices:
            sing_idx = T.tensor(list(self._edge_singleton_indices),
                                device=logits.device, dtype=T.long)
            probs = probs.index_put(
                (sing_idx,),
                T.ones(len(self._edge_singleton_indices),
                       device=logits.device, dtype=logits.dtype),
            )
        # Required-collider pinning takes precedence over both pair
        # softmax and singleton pinning. We apply it last so the
        # deterministic 0/1 values overwrite anything previously written.
        if self._pinned_present_indices:
            idx = T.tensor(list(self._pinned_present_indices),
                           device=logits.device, dtype=T.long)
            probs = probs.index_put(
                (idx,),
                T.ones(len(self._pinned_present_indices),
                       device=logits.device, dtype=logits.dtype),
            )
        if self._pinned_absent_indices:
            idx = T.tensor(list(self._pinned_absent_indices),
                           device=logits.device, dtype=T.long)
            probs = probs.index_put(
                (idx,),
                T.zeros(len(self._pinned_absent_indices),
                        device=logits.device, dtype=logits.dtype),
            )
        return probs

    def get_raw_observed_adjacency(self):
        if self._override_adjacency is not None:
            return self._override_adjacency
        if self.mask_structure == "fixed":
            return self.fixed_adjacency
        if bool(self.has_frozen_adjacency.item()):
            return self.frozen_adjacency
        weights = self.edge_probs()
        adjacency = weights.new_zeros(self.num_variables, self.num_variables)
        for k, src, dst in self._edge_positions:
            adjacency[src, dst] = weights[k]
        return adjacency

    @contextlib.contextmanager
    def with_override_adjacency(self, adjacency):
        """Temporarily replace the observed adjacency with a fixed NxN tensor.

        Used by the REINFORCE path: sample a hard DAG, forward the model
        under it (so theta's NLL/Q gradients are w.r.t. the sampled
        structure), then restore the learned adjacency. ``adjacency`` must
        be detached from the mask_module's parameters -- gradient to
        edge_logits / order_logits comes only through log_prob_W in the
        REINFORCE surrogate.
        """
        n = self.num_variables
        if adjacency.shape != (n, n):
            raise ValueError("override adjacency must be shape ({}, {}), got {}".format(
                n, n, tuple(adjacency.shape)))
        prev = self._override_adjacency
        self._override_adjacency = adjacency
        try:
            yield
        finally:
            self._override_adjacency = prev

    # --- REINFORCE sampler ---------------------------------------------------
    # Topological-order-first sampling to guarantee acyclicity:
    #   1. Sample a permutation pi of the observed variables via Plackett-Luce
    #      from order_logits.
    #   2. For every allowed edge (src, dst) with rank[src] < rank[dst],
    #      sample its presence as Bernoulli(sigmoid(edge_logits[k])).
    #   3. log_prob_W = log P(permutation) + sum log P(each sampled edge).
    #
    # The set of order-allowed edges is graph-dependent: for the chain (4
    # allowed edges) at most two Bernoullis fire per sample; for the backdoor
    # graph (6 allowed edges) all three "forward" edges among the 3 vars fire.
    def _sample_topological_order(self):
        """Plackett-Luce sample of a permutation over the N observed variables."""
        scores = self.order_logits  # shape (N,)
        n = scores.shape[0]
        log_prob = scores.new_zeros(())
        mask = T.zeros(n, dtype=T.bool, device=scores.device)
        perm = []
        for _ in range(n):
            logits = scores.masked_fill(mask, float('-inf'))
            dist = T.distributions.Categorical(logits=logits)
            choice = dist.sample()
            log_prob = log_prob + dist.log_prob(choice)
            perm.append(int(choice.item()))
            mask = mask.clone()
            mask[int(choice.item())] = True
        return perm, log_prob

    def sample_hard_adjacency(self):
        """Sample a hard DAG from the learned distribution.

        Returns:
            (W_hard, log_prob_W, perm)
              W_hard: (N, N) binary tensor. Always acyclic by construction.
              log_prob_W: scalar with gradient to order_logits (via permutation
                          sampling) and to edge_logits (via Bernoulli edge
                          sampling). REINFORCE multiplies the advantage
                          against this term.
              perm: length-N list of ints, the sampled topological order.

        Behavior under override / frozen / fixed-graph:
            If ``_override_adjacency`` is set or the adjacency is frozen /
            fixed, returns that deterministic adjacency with log_prob_W = 0
            (no grad flows to any sampling parameter). This makes the
            REINFORCE path a no-op post-freeze.
        """
        if self._uses_hard_observed_adjacency():
            adj = self.get_raw_observed_adjacency()
            log_prob = adj.new_zeros(())
            return adj.detach(), log_prob, list(range(self.num_variables))

        if self.parent_adj_mode:
            return self._sample_hard_adjacency_parent_adj()

        perm, log_prob_perm = self._sample_topological_order()
        rank = [0] * self.num_variables
        for pos, node in enumerate(perm):
            rank[node] = pos

        # Per-edge presence probabilities. Under edge_pair_mode='exclusive2'
        # paired probabilities sum to 1 by construction; singletons are
        # pinned to 1.0 (must-exist edge with no alternative direction);
        # required-collider parents are pinned to 1.0 (and the reverse
        # direction of any paired required edge is pinned to 0.0). For
        # any of those deterministic edges we SKIP the Bernoulli draw
        # entirely -- the value is assigned by the order/pin and the
        # log-prob contribution is 0. Stochastic Bernoulli sampling
        # remains for paired non-pinned edges.
        edge_probs = self.edge_probs()
        W_hard = edge_probs.new_zeros(self.num_variables, self.num_variables)
        log_prob_edges = edge_probs.new_zeros(())
        # Fast lookups: which allowed-edge indices are deterministic
        # (singleton / pinned present / pinned absent)? Empty under
        # 'independent' mode, so the legacy Bernoulli loop body runs
        # unchanged for every edge.
        if self.edge_pair_mode == "exclusive2":
            singleton_set = set(self._edge_singleton_indices)
            pinned_present_set = set(self._pinned_present_indices)
            pinned_absent_set = set(self._pinned_absent_indices)
        else:
            singleton_set = pinned_present_set = pinned_absent_set = set()

        for edge_idx, src, dst in self._edge_positions:
            if rank[src] < rank[dst]:
                if edge_idx in pinned_present_set or edge_idx in singleton_set:
                    # Deterministic present: either a required-collider
                    # parent (pinned by graph_config) or an exclusive2
                    # singleton (no alternative direction). No Bernoulli,
                    # no log-prob contribution; logit is vestigial.
                    W_hard = W_hard.clone()
                    W_hard[src, dst] = 1.0
                    continue
                if edge_idx in pinned_absent_set:
                    # Deterministic absent: the reverse direction of a
                    # required-collider parent paired edge. Order may
                    # still nominate it; we just leave W_hard[src,dst]=0
                    # (its initial value) and skip Bernoulli.
                    continue
                p = edge_probs[edge_idx]
                sample = T.bernoulli(p)
                W_hard = W_hard.clone()
                W_hard[src, dst] = sample
                log_p = T.log(p.clamp_min(1e-12))
                log_one_minus = T.log((1.0 - p).clamp_min(1e-12))
                log_prob_edges = log_prob_edges + sample * log_p + (1.0 - sample) * log_one_minus

        log_prob_W = log_prob_perm + log_prob_edges
        return W_hard.detach(), log_prob_W, perm

    def _sample_hard_adjacency_parent_adj(self):
        """Constrained sampler for the --parent-adj mode.

        Pipeline (per call):
          1. Set every always-present edge to 1.
          2. Sample one parent-set candidate from a Categorical over
             ``self.candidate_logits``.
          3. Sample a topological order over the intervention component
             with the partial-order constraint
               (chosen parents)  ->  intervened_var  ->  (other component members)
             via constrained Plackett-Luce on ``self.intervention_order_logits``.
          4. Orient each '--' intervention pair per the sampled order
             (rank[a] < rank[b]  =>  a -> b).

        Returns ``(W_hard, log_prob_W, perm)`` matching the standard
        sampler's interface. ``perm`` is a length-N identity list (the
        constrained sampler does not produce a global permutation -- the
        non-intervention edges already define the rest of the structure).
        ``log_prob_W = log_prob(candidate) + log_prob(constrained order)``,
        with gradient to ``candidate_logits`` and
        ``intervention_order_logits`` only. ``edge_logits`` and
        ``order_logits`` get no gradient in this mode.
        """
        gc = self.graph_config
        device = self.candidate_logits.device
        n = self.num_variables
        W = T.zeros((n, n), device=device, dtype=T.float32)

        # 1. Always-present edges.
        for k in self._pa_always_present_indices:
            s, d = gc.allowed_edges[k]
            W[gc.name_to_idx(s), gc.name_to_idx(d)] = 1.0

        # 2. Sample parent-set candidate.
        cand_dist = T.distributions.Categorical(logits=self.candidate_logits)
        cand_idx_t = cand_dist.sample()
        log_prob_cand = cand_dist.log_prob(cand_idx_t)
        chosen_parent_positions = set(
            self._pa_candidates_component_positions[int(cand_idx_t.item())])

        # 3. Sample constrained Plackett-Luce order over the component.
        # The partial order is derived per-edge from the intervention pairs:
        #   * Each '--' edge incident to intervened_var with the other
        #     endpoint in chosen_parents: that endpoint must precede
        #     intervened_var (so the sampled direction is in -> intervened).
        #   * Each '--' edge incident to intervened_var with the other
        #     endpoint NOT in chosen_parents: that endpoint must follow
        #     intervened_var (otherwise the candidate would not uniquely
        #     determine intervened_var's parent set).
        #   * '--' edges not touching intervened_var: no order constraint
        #     from this rule. Their direction is whatever the sampled order
        #     happens to give.
        # Members of the component not touched by ANY constraint above are
        # FREE to appear at any position in the order (including before the
        # chosen parents).
        n_comp = len(self._pa_component_var_indices)
        intervened_pos = self._pa_intervened_position_in_component
        non_chosen_connected = set()
        for (a_name, b_name, _, _) in self._pa_intervention_pair_indices:
            a_pos = self._pa_component_pos_of[a_name]
            b_pos = self._pa_component_pos_of[b_name]
            if a_pos == intervened_pos:
                other = b_pos
            elif b_pos == intervened_pos:
                other = a_pos
            else:
                continue
            if other not in chosen_parent_positions:
                non_chosen_connected.add(other)

        log_prob_order = self.intervention_order_logits.new_zeros(())
        chosen_mask = T.zeros(n_comp, dtype=T.bool, device=device)
        perm_positions = []

        for _ in range(n_comp):
            chosen_set = set(int(p) for p in T.nonzero(chosen_mask, as_tuple=False).flatten().tolist())
            intervened_chosen = intervened_pos in chosen_set
            all_parents_chosen = chosen_parent_positions.issubset(chosen_set)
            eligible = set()
            for p in range(n_comp):
                if p in chosen_set:
                    continue
                if p == intervened_pos:
                    # intervened_var: needs all chosen parents in first.
                    if not all_parents_chosen:
                        continue
                elif p in non_chosen_connected:
                    # Non-chosen, '--'-connected to intervened: needs
                    # intervened in first (so the resulting edge points
                    # OUT of intervened).
                    if not intervened_chosen:
                        continue
                # Chosen parent / free position: always eligible.
                eligible.add(p)
            avail = T.zeros(n_comp, dtype=T.bool, device=device)
            for p in eligible:
                avail[p] = True
            scores = self.intervention_order_logits.masked_fill(~avail, float('-inf'))
            dist = T.distributions.Categorical(logits=scores)
            choice = dist.sample()
            log_prob_order = log_prob_order + dist.log_prob(choice)
            perm_positions.append(int(choice.item()))
            chosen_mask = chosen_mask.clone()
            chosen_mask[int(choice.item())] = True

        rank_pos = {p: i for i, p in enumerate(perm_positions)}

        # 4. Orient intervention '--' edges per the sampled order.
        comp_names = self._pa_component_var_names
        for (a_name, b_name, _k_ab, _k_ba) in self._pa_intervention_pair_indices:
            a_pos = self._pa_component_pos_of[a_name]
            b_pos = self._pa_component_pos_of[b_name]
            a_idx = gc.name_to_idx(a_name)
            b_idx = gc.name_to_idx(b_name)
            if rank_pos[a_pos] < rank_pos[b_pos]:
                W[a_idx, b_idx] = 1.0
            else:
                W[b_idx, a_idx] = 1.0

        log_prob_W = log_prob_cand + log_prob_order
        # Identity perm: the global topological order of barley is fixed
        # by the always-present edges (a subset of the GT DAG); only the
        # local intervention component orientations are sampled. Callers
        # that consume `perm` (logging only, currently) get the trivial
        # default.
        return W.detach(), log_prob_W, list(range(n))

    def project_adjacency_to_order(self, adjacency, order):
        """Zero out every adjacency entry whose source is *after* its target."""
        if len(order) != self.num_variables:
            raise ValueError("order must contain exactly {} variables.".format(self.num_variables))
        ranks = {node: idx for idx, node in enumerate(order)}
        projected = adjacency.new_zeros(adjacency.shape)
        for _, src, dst in self._edge_positions:
            if ranks[src] < ranks[dst]:
                projected[src, dst] = adjacency[src, dst]
        return projected

    def freeze_to_order(self, order):
        if self.mask_structure != "learnable":
            return
        raw_adjacency = self.get_raw_observed_adjacency().detach()
        projected = self.project_adjacency_to_order(raw_adjacency, order)
        self.frozen_adjacency.copy_(projected.to(
            device=self.frozen_adjacency.device, dtype=self.frozen_adjacency.dtype))
        self.has_frozen_adjacency.fill_(True)

    def freeze_to_hard_adjacency(self, W_hard):
        """Freeze directly to a pre-computed hard adjacency.

        Unlike ``freeze_to_order`` (which projects the soft edge values into
        the allowed direction), this commits to an exact binary DAG with no
        thresholding afterward. Used by the REINFORCE MAP-decode freeze
        path: ``W_hard`` is already argmax-decoded so we just copy it in.
        """
        if self.mask_structure != "learnable":
            return
        n = self.num_variables
        if W_hard.shape != (n, n):
            raise ValueError("W_hard must be ({0}, {0}), got {1}".format(
                n, tuple(W_hard.shape)))
        W = W_hard.to(device=self.frozen_adjacency.device, dtype=self.frozen_adjacency.dtype)
        self.frozen_adjacency.copy_(W)
        self.has_frozen_adjacency.fill_(True)

    def get_observed_adjacency(self):
        adjacency = self.get_raw_observed_adjacency()
        # Skip normalization when the adjacency is hard (override / frozen
        # / fixed): those cases already represent a final binary DAG and
        # sum-normalization would wrongly rescale it.
        if self.adjacency_normalization == "sum" and not self._uses_hard_observed_adjacency():
            adjacency = adjacency / adjacency.sum().clamp_min(1e-12)
        return adjacency

    def expanded_gate_matrix(self):
        adjacency = self.get_observed_adjacency()
        gate_edges = adjacency
        if not self._uses_hard_observed_adjacency():
            gate_edges = self.gate_floor + (1.0 - self.gate_floor) * adjacency

        gates = adjacency.new_zeros(self.seq_len, self.seq_len)
        gates.fill_diagonal_(1.0)
        # gates[i, j] is the soft factor on token i attending to token j.
        # For each allowed edge (src, dst), gate the (u_dst -> observed_src)
        # cell by the adjacency weight from src to dst.
        for row, col, _, src, dst in self.graph_config.attention_gate_layout():
            gates[row, col] = gate_edges[src, dst]
        return gates

    def expanded_mask_weights(self):
        return self.expanded_gate_matrix()

    def apply_hard_mask(self, logits):
        hard_mask = self.hard_mask.to(device=logits.device, dtype=logits.dtype)
        return logits + hard_mask.unsqueeze(0).unsqueeze(0)

    def apply_log_gate_mask(self, logits):
        gates = self.expanded_gate_matrix().to(device=logits.device, dtype=logits.dtype)
        log_gates = T.where(gates > 0, T.log(gates), T.full_like(gates, -self.hard_mask_value))
        return logits + log_gates.unsqueeze(0).unsqueeze(0)

    def observed_dependency_scores(self, num_variables):
        if num_variables * 2 != self.seq_len:
            raise ValueError("num_variables does not match the configured sequence length.")
        # Return target <- source scores for sampling order heuristics.
        return self.get_observed_adjacency().transpose(0, 1)

    def dag_penalty(self):
        if self._uses_hard_observed_adjacency() or self.parent_adj_mode:
            return T.zeros((), device=self.hard_mask.device, dtype=T.float32)
        adjacency = self.get_observed_adjacency()
        gram = adjacency * adjacency
        d = gram.shape[0]
        if self.dag_constraint == "notears":
            penalty = T.trace(T.matrix_exp(gram)) - d
        else:
            system = self.dagma_s * T.eye(d, device=gram.device, dtype=gram.dtype) - gram
            sign, logabsdet = T.linalg.slogdet(system)
            if T.any(sign <= 0) or not T.isfinite(logabsdet):
                raise ValueError("DAG penalty is undefined because sI - W o W left the positive-logdet domain.")
            penalty = -logabsdet + d * math.log(self.dagma_s)
        if self.dag_constraint_normalize:
            # See the longer comment in the prior implementation: dividing
            # by (sum(W o W))^2 + eps gives an approximately scale-invariant
            # penalty that depends on the shape of W rather than its scale.
            eps = 1e-8
            scale = gram.sum().pow(2) + eps
            penalty = penalty / scale
        return penalty

    def l1_penalty(self):
        if self._uses_hard_observed_adjacency() or self.parent_adj_mode:
            return T.zeros((), device=self.hard_mask.device, dtype=T.float32)
        return self.get_raw_observed_adjacency().abs().sum()

    def collider_penalty(self):
        """Penalize forbidden colliders and reward required colliders.

        Two contributions, both summed into a single scalar:
          * Forbidden colliders (``collider_patterns``): per triple
            ``(p1, mid, p2)``, add ``adj[p1, mid] * adj[p2, mid]`` -- pushes
            BOTH edges toward zero.
          * Required colliders (``required_collider_patterns``): per triple,
            add ``(1 - adj[p1, mid] * adj[p2, mid])`` -- pushes BOTH edges
            toward one (the collider must appear).

        Graphs that declare neither kind of pattern (e.g. backdoor) get an
        identically-zero penalty.
        """
        if self._uses_hard_observed_adjacency() or self.parent_adj_mode:
            return T.zeros((), device=self.hard_mask.device, dtype=T.float32)
        forbidden = self.graph_config.collider_index_patterns()
        required = self.graph_config.required_collider_index_patterns()
        if not forbidden and not required:
            return T.zeros((), device=self.hard_mask.device, dtype=T.float32)
        adjacency = self.get_observed_adjacency()
        total = adjacency.new_zeros(())
        for src1, mid, src2 in forbidden:
            total = total + adjacency[src1, mid] * adjacency[src2, mid]
        for src1, mid, src2 in required:
            total = total + (1.0 - adjacency[src1, mid] * adjacency[src2, mid])
        return total


# Backwards-compat alias: code that imports the chain-specific class name
# keeps working. New code should use ``LearnableDAGAttentionMask``.
LearnableDAGChainAttentionMask = LearnableDAGAttentionMask


class MaskedAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_hidden_dim, dropout=0.0, residual=True):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.residual = residual

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden_dim, embed_dim),
        )

    def _reshape_heads(self, x):
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def _merge_heads(self, x):
        batch_size, num_heads, seq_len, head_dim = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(batch_size, seq_len, num_heads * head_dim)

    def forward(self, x, mask_module):
        residual = x
        x_norm = self.norm1(x)

        q = self._reshape_heads(self.q_proj(x_norm))
        k = self._reshape_heads(self.k_proj(x_norm))
        v = self._reshape_heads(self.v_proj(x_norm))

        attn_logits = T.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_logits = mask_module.apply_hard_mask(attn_logits)
        attn_logits = mask_module.apply_log_gate_mask(attn_logits)
        attn_weights = T.softmax(attn_logits, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_out = T.matmul(attn_weights, v)
        attn_out = self._merge_heads(attn_out)
        attn_out = self.dropout(self.out_proj(attn_out))
        if self.residual:
            x = residual + attn_out
        else:
            x = attn_out

        ffn_out = self.dropout(self.ffn(self.norm2(x)))
        if self.residual:
            x = x + ffn_out
        else:
            x = ffn_out
        return x


class ARHead(nn.Module):
    """MADE-style autoregressive head over d binary coordinates.

    For variable V with v_size = d > 1, returns d logits where logit_k
    depends on (u_token, V_{<k}). Per-coord Bernoulli (the default head)
    can only express product distributions over V's coords given
    (U_V, parents); AR factorisation can represent any joint over
    {0,1}^d, which lets the model fit CTM's deterministic per-region
    d-bit lookups (the underfit we measured on chain dim=8).

    Implementation: d separate small MLPs, one per coord. Coord k takes
    (u_token, V_{0..k-1}) as input. For d=8 with hidden=64 and embed=64
    this is roughly d * (E+k)*H + H*1 ~ 60k params per high-dim variable.
    """

    def __init__(self, embed_dim, hidden_dim, d):
        super().__init__()
        if d <= 0:
            raise ValueError("ARHead requires d > 0 (got {}).".format(d))
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.d = int(d)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(self.embed_dim + k),
                nn.Linear(self.embed_dim + k, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, 1),
            )
            for k in range(self.d)
        ])

    def forward(self, u_token, v_values):
        """Compute d logits in parallel under teacher forcing.

        ``u_token`` has shape (B, M, E); ``v_values`` has shape (B, d)
        and supplies the binary context coords (observed during training,
        or the running sample during ancestral sampling). Returns (B, M, d).

        Each logit_k is a function of (u_token, v_values[:, :k]). Because
        v_values[:, k:] is *not* an input to head_k, gradient never leaks
        from logit_k to V_k+ -- the autoregressive factorisation is
        enforced by the input slicing, not by weight masking.
        """
        if v_values is None:
            v_values = u_token.new_zeros(u_token.shape[0], self.d)
        if v_values.shape[-1] != self.d:
            raise ValueError(
                "ARHead expects v_values with last dim {} (got {}).".format(
                    self.d, v_values.shape[-1]))
        v_exp = v_values.unsqueeze(1).expand(-1, u_token.shape[1], -1)
        out = []
        for k in range(self.d):
            inp = u_token if k == 0 else T.cat([u_token, v_exp[:, :, :k]], dim=-1)
            out.append(self.heads[k](inp))
        # Each entry is (B, M, 1); concat along last dim -> (B, M, d).
        return T.cat(out, dim=-1)


class PAGModel(nn.Module):
    def __init__(
        self,
        num_variables,
        latent_dim=8,
        embed_dim=64,
        num_heads=4,
        num_layers=1,
        ffn_hidden_dim=128,
        latent_mlp_hidden_dim=128,
        latent_mlp_layers=2,
        head_hidden_dim=64,
        graph="chain",
        mask_structure="learnable",
        dag_constraint="dagma",
        dagma_s=2.0,
        init_edge_logit=0,
        mask_init_std=1.0,
        adjacency_normalization="none",
        gate_floor=0.05,
        dropout=0.0,
        latent_prior="normal",
        residual=True,
        dag_constraint_normalize=False,
        edge_pair_mode="independent",
        v_sizes=None,
        ar_head=False,
        parent_adj_mode=False,
    ):
        super().__init__()
        self.graph_config = get_graph_config(graph)
        self.ar_head = bool(ar_head)
        if num_variables <= 0:
            raise ValueError("num_variables must be positive.")
        if num_variables != self.graph_config.num_variables:
            raise ValueError(
                "graph '{}' expects {} variables, got num_variables={}.".format(
                    graph, self.graph_config.num_variables, num_variables))

        self.parent_adj_mode = bool(parent_adj_mode)
        # Per-variable feature dimensions. v_sizes accepts a dict
        # {var_name: int} or a list aligned with graph_config.variable_names.
        # None defaults to scalar (1) for every variable, preserving the
        # historical dim=1 binary behavior bitwise.
        if v_sizes is None:
            v_sizes_list = [1] * num_variables
        elif isinstance(v_sizes, dict):
            missing = [v for v in self.graph_config.variable_names if v not in v_sizes]
            if missing:
                raise ValueError(
                    "v_sizes dict missing entries for variables: {}".format(missing))
            v_sizes_list = [int(v_sizes[v]) for v in self.graph_config.variable_names]
        else:
            v_sizes_list = [int(s) for s in v_sizes]
            if len(v_sizes_list) != num_variables:
                raise ValueError(
                    "v_sizes length {} does not match num_variables={}.".format(
                        len(v_sizes_list), num_variables))
        if any(s < 1 for s in v_sizes_list):
            raise ValueError("v_sizes entries must be >= 1; got {}.".format(v_sizes_list))
        self.v_sizes = v_sizes_list
        self.total_feature_dim = sum(v_sizes_list)
        offsets = [0]
        for s in v_sizes_list:
            offsets.append(offsets[-1] + s)
        self.var_slices = [slice(offsets[i], offsets[i + 1]) for i in range(num_variables)]
        self.is_high_dim = any(s > 1 for s in v_sizes_list)

        self.num_variables = num_variables
        self.latent_dim = latent_dim
        self.embed_dim = embed_dim
        self.latent_prior = latent_prior
        self.graph = graph
        self.mask_structure = mask_structure
        self.dag_constraint = dag_constraint
        self.dagma_s = dagma_s
        self.init_edge_logit = init_edge_logit
        self.adjacency_normalization = adjacency_normalization
        self.gate_floor = gate_floor
        self.dag_constraint_normalize = bool(dag_constraint_normalize)

        self.variable_embedding = nn.Embedding(num_variables, embed_dim)
        self.token_type_embedding = nn.Embedding(2, embed_dim)
        # Per-variable value encoder. For scalar variables (v_size==1) we keep
        # the historical Embedding(2, E) for binary values so dim=1 weights
        # match exactly. For high-dim variables (v_size==d>1) we use
        # Linear(d, E) on the float bit-vector -- equivalent function class to
        # summed per-coord embeddings but with d*E + E parameters instead of
        # 2*d*E, and it lets the model learn per-coord weights (which carry
        # information in the CTM regime).
        encoders = []
        for s in v_sizes_list:
            if s == 1:
                encoders.append(nn.Embedding(2, embed_dim))
            else:
                encoders.append(nn.Linear(s, embed_dim))
        self.value_embeddings = nn.ModuleList(encoders)
        self.latent_embedders = nn.ModuleList([
            SimpleMLP(latent_dim, embed_dim, latent_mlp_hidden_dim, num_layers=latent_mlp_layers)
            for _ in range(num_variables)
        ])

        self.mask_module = LearnableDAGAttentionMask(
            seq_len=2 * num_variables,
            graph=graph,
            mask_structure=mask_structure,
            dag_constraint=dag_constraint,
            dagma_s=dagma_s,
            init_edge_logit=init_edge_logit,
            init_edge_logit_std=mask_init_std,
            adjacency_normalization=adjacency_normalization,
            gate_floor=gate_floor,
            dag_constraint_normalize=dag_constraint_normalize,
            edge_pair_mode=edge_pair_mode,
            parent_adj_mode=self.parent_adj_mode,
        )

        self.blocks = nn.ModuleList([
            MaskedAttentionBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                ffn_hidden_dim=ffn_hidden_dim,
                dropout=dropout,
                residual=residual,
            )
            for _ in range(num_layers)
        ])

        # Output heads: scalar variables always use the historical Linear
        # head (preserves dim=1 weights bitwise). High-dim variables use
        # ARHead when ar_head=True, otherwise the per-coord Bernoulli
        # Linear head (output dim = v_size).
        heads = []
        for s in v_sizes_list:
            if self.ar_head and s > 1:
                heads.append(ARHead(embed_dim, head_hidden_dim, s))
            else:
                heads.append(nn.Sequential(
                    nn.LayerNorm(embed_dim),
                    nn.Linear(embed_dim, head_hidden_dim),
                    nn.GELU(),
                    nn.Linear(head_hidden_dim, s),
                ))
        self.output_heads = nn.ModuleList(heads)

    @staticmethod
    def _sample_from_logits(logits):
        probs = T.sigmoid(logits)
        return T.bernoulli(probs).float()

    def sample_latents(self, batch_size, mc_samples, device):
        shape = (batch_size, mc_samples, self.num_variables, self.latent_dim)
        if self.latent_prior == "normal":
            return T.randn(shape, device=device)
        if self.latent_prior == "uniform":
            return T.rand(shape, device=device)
        raise ValueError("Unsupported latent_prior '{}'.".format(self.latent_prior))

    def _embed_latents(self, latents):
        latent_tokens = []
        for idx, embedder in enumerate(self.latent_embedders):
            cur_latent = latents[:, :, idx, :]
            cur_embed = embedder(cur_latent)
            latent_tokens.append(cur_embed.unsqueeze(2))
        return T.cat(latent_tokens, dim=2)

    def _embed_values(self, values, mc_samples):
        value_tokens = []
        for idx, encoder in enumerate(self.value_embeddings):
            slice_v = self.var_slices[idx]
            cur_value = values[:, slice_v]
            if isinstance(encoder, nn.Embedding):
                # v_size==1: scalar binary input. Reproduce the historical
                # `values[:, idx].long()` shape (B,) for embedding lookup.
                cur_embed = encoder(cur_value.long().squeeze(-1))
            else:
                cur_embed = encoder(cur_value.float())
            cur_embed = cur_embed.unsqueeze(1).expand(-1, mc_samples, -1)
            value_tokens.append(cur_embed.unsqueeze(2))
        return T.cat(value_tokens, dim=2)

    def _add_token_metadata(self, tokens):
        device = tokens.device
        variable_ids = T.arange(self.num_variables, device=device)
        variable_embed = self.variable_embedding(variable_ids).unsqueeze(0).unsqueeze(0)
        variable_embed = variable_embed.expand(tokens.shape[0], tokens.shape[1], -1, -1)

        token_type_ids = T.tensor([0] * self.num_variables + [1] * self.num_variables, device=device)
        token_type_embed = self.token_type_embedding(token_type_ids).unsqueeze(0).unsqueeze(0)
        token_type_embed = token_type_embed.expand(tokens.shape[0], tokens.shape[1], -1, -1)

        variable_embed = T.cat([variable_embed, variable_embed], dim=2)
        return tokens + variable_embed + token_type_embed

    def _compute_logits_from_u_tokens(self, u_tokens, values=None):
        # Each head outputs (B, M, v_size[idx]). Concatenated along the
        # trailing axis the result has shape (B, M, total_feature_dim),
        # which for dim=1 is identical to the historical (B, M, N) layout
        # (the previous squeeze/unsqueeze pair was a no-op on size-1 axes).
        # AR heads additionally consume values[:, var_slice] for the
        # autoregressive context; non-AR heads ignore ``values`` entirely.
        logits = []
        for idx, head in enumerate(self.output_heads):
            if isinstance(head, ARHead):
                v_v = values[:, self.var_slices[idx]] if values is not None else None
                cur_logits = head(u_tokens[:, :, idx, :], v_v)
            else:
                cur_logits = head(u_tokens[:, :, idx, :])
            logits.append(cur_logits)
        return T.cat(logits, dim=-1)

    def forward(self, values, latents):
        batch_size, mc_samples, _, _ = latents.shape

        latent_tokens = self._embed_latents(latents)
        value_tokens = self._embed_values(values, mc_samples)
        tokens = T.cat([latent_tokens, value_tokens], dim=2)
        tokens = self._add_token_metadata(tokens)

        tokens = tokens.view(batch_size * mc_samples, 2 * self.num_variables, self.embed_dim)
        for block in self.blocks:
            tokens = block(tokens, self.mask_module)
        tokens = tokens.view(batch_size, mc_samples, 2 * self.num_variables, self.embed_dim)

        u_tokens = tokens[:, :, :self.num_variables, :]
        logits = self._compute_logits_from_u_tokens(u_tokens, values=values)
        return logits

    def conditional_log_prob(self, values, latents):
        logits = self.forward(values, latents)
        expanded_values = values.unsqueeze(1).expand(-1, latents.shape[1], -1)
        log_prob = -F.binary_cross_entropy_with_logits(logits, expanded_values, reduction='none')
        return log_prob.sum(dim=-1)

    def marginal_log_prob(self, values, mc_samples, latents=None):
        if latents is None:
            latents = self.sample_latents(values.shape[0], mc_samples, values.device)
        cond_log_prob = self.conditional_log_prob(values, latents)
        return T.logsumexp(cond_log_prob, dim=1) - math.log(cond_log_prob.shape[1])

    @T.no_grad()
    def normalized_state_distribution(self, mc_samples, device):
        """Enumerate all 2^d binary assignments and return normalized probabilities."""
        if self.is_high_dim:
            raise NotImplementedError(
                "normalized_state_distribution: exact 2^N enumeration is not"
                " supported when any variable has v_size > 1 (got v_sizes={}).".format(
                    self.v_sizes))
        d = self.num_variables
        bit_values = T.tensor([0.0, 1.0], device=device)
        assignments = T.cartesian_prod(*([bit_values] * d)).reshape(-1, d)
        log_probs = self.marginal_log_prob(assignments, mc_samples)
        total_mass = T.exp(log_probs).sum()
        probs = T.exp(log_probs) / total_mass
        return assignments, probs, log_probs, total_mass

    def interventional_log_prob(self, values, latents, do_mask):
        """Log-probability with do-variables excluded from the product.

        ``do_mask`` shape:
          * (total_feature_dim,) -- per-coordinate mask. 1.0 entries are
            treated as 'do'-clamped and dropped from the product. This is
            the canonical form and works for any v_sizes layout.
          * (num_variables,)     -- per-variable mask. Backward-compatible
            shorthand: each entry is broadcast across the variable's
            coordinates. Used by legacy callers; equivalent to the per-coord
            form at dim=1 (where total_feature_dim == num_variables).
        """
        logits = self.forward(values, latents)
        expanded_values = values.unsqueeze(1).expand(-1, latents.shape[1], -1)
        log_prob = -F.binary_cross_entropy_with_logits(logits, expanded_values, reduction='none')
        if do_mask.shape[0] == self.num_variables and self.num_variables != self.total_feature_dim:
            # Per-variable -> per-coordinate broadcast.
            do_mask_per_coord = do_mask.new_zeros(self.total_feature_dim)
            for var_idx in range(self.num_variables):
                do_mask_per_coord[self.var_slices[var_idx]] = do_mask[var_idx]
            do_mask = do_mask_per_coord
        elif do_mask.shape[0] != self.total_feature_dim:
            raise ValueError(
                "do_mask shape {} matches neither num_variables ({}) nor"
                " total_feature_dim ({}).".format(
                    tuple(do_mask.shape), self.num_variables, self.total_feature_dim))
        keep = (1.0 - do_mask.float()).unsqueeze(0).unsqueeze(0)
        return (log_prob * keep).sum(dim=-1)

    def compute_query_log_prob(
        self, do_values, query_values, mc_samples,
        device=None, mode='auto',
        sampled_n=1024, enum_cap=512, is_samples=64,
    ):
        """Compute ``log P(query | do(...))`` under the model.

        Three estimators, dispatched via ``mode``:

        * ``'enum'``     -- exact enumeration of every free-variable bit
          assignment (scalar AND high-dim coords). No IS, no Jensen bias.
          Cost grows as ``2^|free_total_coord| * mc_samples``; feasible
          only for small free-coord counts.
        * ``'sampled'``  -- ancestral sampling of ``sampled_n`` rollouts
          under do(...), then ``log(empirical_freq[query])``. Variance
          shrinks as ``1/sampled_n`` so the Jensen bias on the outer log
          is negligible. Non-differentiable (Bernoulli draws), but the
          REINFORCE reward detaches anyway.
        * ``'is'``       -- uniform importance sampling over the high-dim
          free coords (legacy hybrid). Unbiased in linear space but
          heavily Jensen-biased on the log scale at small ``is_samples``.
        * ``'auto'``     -- ``'enum'`` if
          ``2^|free_total_coord| <= enum_cap``, else ``'sampled'``.
          Default; gives bias-free behaviour at small graphs (chain
          dim=8 has 256 free combos -> enum) and graceful fallback at
          large ones (square dim=8 has 65k -> sampled; barley -> sampled).

        ``do_values`` and ``query_values`` map variable indices -> scalar
        (for v_size==1) or 1-D length-d iterable (for v_size==d) values.
        """
        if device is None:
            device = next(self.parameters()).device

        fixed = dict(do_values)
        fixed.update(query_values)
        free_indices = [i for i in range(self.num_variables) if i not in fixed]
        free_scalar = [i for i in free_indices if self.v_sizes[i] == 1]
        free_hi = [i for i in free_indices if self.v_sizes[i] > 1]
        free_hi_dim = sum(self.v_sizes[i] for i in free_hi)
        total_free_coord = len(free_scalar) + free_hi_dim

        if mode == 'auto':
            mode = 'enum' if (2 ** total_free_coord) <= int(enum_cap) else 'sampled'
        if mode not in ('enum', 'sampled', 'is'):
            raise ValueError(
                "compute_query_log_prob mode must be one of"
                " 'auto'/'enum'/'sampled'/'is', got {!r}.".format(mode))

        if mode == 'sampled':
            return self._query_log_prob_sampled(
                do_values, query_values, sampled_n, device)

        # Both 'enum' and 'is' are grid estimators: enumerate the scalar
        # free vars; either enumerate or IS-sample the high-dim free
        # coords; assemble assignments; one big interventional_log_prob.
        do_mask = T.zeros(self.total_feature_dim, device=device)
        for var_idx in do_values:
            do_mask[self.var_slices[var_idx]] = 1.0

        # Scalar free combos: 2^|free_scalar| binary assignments.
        if free_scalar:
            bit_values = T.tensor([0.0, 1.0], device=device)
            scalar_combos = T.cartesian_prod(*([bit_values] * len(free_scalar))).reshape(
                -1, len(free_scalar))
        else:
            scalar_combos = T.zeros((1, 0), device=device)
        n_scalar = scalar_combos.shape[0]

        # High-dim free coords: enum (2^free_hi_dim rows) or IS
        # (is_samples rows of uniform binary draws).
        if free_hi:
            if mode == 'enum':
                bit_values = T.tensor([0.0, 1.0], device=device)
                hi_combos = T.cartesian_prod(*([bit_values] * free_hi_dim)).reshape(
                    -1, free_hi_dim)
            else:  # 'is'
                K = max(1, int(is_samples))
                hi_combos = (T.rand((K, free_hi_dim), device=device) > 0.5).float()
        else:
            hi_combos = T.zeros((1, 0), device=device)
        n_hi = hi_combos.shape[0]

        n_combos = n_scalar * n_hi
        assignments = T.zeros((n_combos, self.total_feature_dim), device=device)

        def _fill_var(rows, var_idx, val):
            slice_v = self.var_slices[var_idx]
            v_size = self.v_sizes[var_idx]
            val_t = T.as_tensor(val, dtype=assignments.dtype, device=device)
            if v_size == 1:
                rows[:, slice_v] = float(val_t.reshape(-1)[0])
            else:
                if val_t.numel() != v_size:
                    raise ValueError(
                        "value for var {} has {} elements, expected v_size={}.".format(
                            var_idx, val_t.numel(), v_size))
                rows[:, slice_v] = val_t.reshape(1, v_size).expand(rows.shape[0], -1)

        for var_idx, val in fixed.items():
            _fill_var(assignments, var_idx, val)

        if free_scalar:
            scalar_rep = scalar_combos.repeat_interleave(n_hi, dim=0)
            for col, var_idx in enumerate(free_scalar):
                assignments[:, self.var_slices[var_idx]] = scalar_rep[:, col:col + 1]

        if free_hi:
            hi_rep = hi_combos.repeat(n_scalar, 1)
            offset = 0
            for var_idx in free_hi:
                v_size = self.v_sizes[var_idx]
                assignments[:, self.var_slices[var_idx]] = hi_rep[:, offset:offset + v_size]
                offset += v_size

        if mc_samples is None or mc_samples <= 0:
            mc_samples = 1
        shared_latents = self.sample_latents(1, mc_samples, device)
        latents = shared_latents.expand(n_combos, -1, -1, -1)
        cond = self.interventional_log_prob(assignments, latents, do_mask)
        log_marginals = T.logsumexp(cond, dim=1) - math.log(mc_samples)

        result = T.logsumexp(log_marginals, dim=0)
        if mode == 'is' and free_hi:
            # Uniform IS Jacobian: sum_z f(z) ≈ (2^d / K) * sum_k f(z_k).
            # Add log(2^d / K) = d*log(2) - log(K). For 'enum' this is
            # the identity (we summed all 2^d states with weight 1) so
            # NO correction term is added.
            result = result + float(free_hi_dim) * math.log(2.0) - math.log(n_hi)
        return result

    @T.no_grad()
    def _query_log_prob_sampled(self, do_values, query_values, sampled_n, device):
        """Empirical-log-freq estimator: ancestrally sample N rollouts
        under do(...), count rows whose ``query_values`` match exactly,
        return ``log(freq.clamp_min(1e-12))``.

        Cost: ~num_variables forward passes at batch ``sampled_n`` each
        (one forward per variable in topo order from
        ``sample_interventional``). At chain dim=8 with N=1024 this
        is roughly the same as one NLL forward at batch=1024.
        """
        sampled_n = int(max(1, sampled_n))
        samples = self.sample_interventional(sampled_n, do_values, device)
        matches = T.ones(sampled_n, dtype=T.bool, device=device)
        for var_idx, val in query_values.items():
            slice_v = self.var_slices[var_idx]
            v_size = self.v_sizes[var_idx]
            val_t = T.as_tensor(val, dtype=samples.dtype, device=device)
            if v_size == 1:
                target = float(val_t.reshape(-1)[0])
                matches = matches & (samples[:, slice_v.start] == target)
            else:
                if val_t.numel() != v_size:
                    raise ValueError(
                        "query value for var {} has {} elements, expected v_size={}.".format(
                            var_idx, val_t.numel(), v_size))
                target_row = val_t.reshape(1, v_size).expand(sampled_n, -1)
                matches = matches & (samples[:, slice_v] == target_row).all(dim=-1)
        freq = matches.float().mean()
        return T.log(freq.clamp_min(1e-12))

    def get_observed_adjacency(self):
        return self.mask_module.get_observed_adjacency()

    def expanded_gate_matrix(self):
        return self.mask_module.expanded_gate_matrix()

    def expanded_mask_weights(self):
        return self.mask_module.expanded_mask_weights()

    def dag_penalty(self):
        return self.mask_module.dag_penalty()

    def l1_penalty(self):
        return self.mask_module.l1_penalty()

    def collider_penalty(self):
        return self.mask_module.collider_penalty()

    def _sampling_dependency_scores(self):
        return self.mask_module.observed_dependency_scores(self.num_variables)

    def _build_confidence_order(self):
        dep_scores = self._sampling_dependency_scores().clone()
        dep_scores.fill_diagonal_(0.0)

        remaining = set(range(self.num_variables))
        order = []

        while remaining:
            available = []
            for idx in remaining:
                incoming = dep_scores[idx, list(remaining)].sum().item()
                if incoming <= 1e-8:
                    total_dep = dep_scores[idx].sum().item()
                    available.append((total_dep, idx))

            if available:
                _, chosen = min(available)
            else:
                ranked = []
                for idx in remaining:
                    incoming = dep_scores[idx, list(remaining)].sum().item()
                    total_dep = dep_scores[idx].sum().item()
                    ranked.append((incoming, total_dep, idx))
                _, _, chosen = min(ranked)

            order.append(chosen)
            remaining.remove(chosen)

        return order

    def sample_interventional(self, sample_count, do_values, device):
        """Ancestral sampling with do-variables clamped to fixed values.

        ``do_values`` keys are variable indices; values are scalar (for v_size==1
        variables) or 1-D length-d tensors / iterables (for v_size==d variables).
        """
        latents = self.sample_latents(sample_count, 1, device=device)
        values = T.zeros((sample_count, self.total_feature_dim), device=device)

        for var_idx, val in do_values.items():
            slice_v = self.var_slices[var_idx]
            v_size = self.v_sizes[var_idx]
            val_t = T.as_tensor(val, dtype=values.dtype, device=device)
            if v_size == 1:
                values[:, slice_v] = float(val_t.reshape(-1)[0])
            else:
                if val_t.numel() != v_size:
                    raise ValueError(
                        "do_values[{}] has {} elements, expected v_size={}.".format(
                            var_idx, val_t.numel(), v_size))
                values[:, slice_v] = val_t.reshape(1, v_size).expand(sample_count, -1)

        update_order = self._build_confidence_order()
        for var_idx in update_order:
            if var_idx in do_values:
                continue
            self._sample_one_variable_inplace(var_idx, values, latents)

        return values

    def _sample_one_variable_inplace(self, var_idx, values, latents):
        """Sample variable ``var_idx`` into ``values`` (in place).

        For non-AR heads: one forward pass, sample all v_size coords at
        once from the per-coord-Bernoulli logits.
        For AR heads: v_size sequential forward passes; coord k is sampled
        from logit_k, which conditions on coords 0..k-1 already filled in.
        """
        slice_v = self.var_slices[var_idx]
        d_v = self.v_sizes[var_idx]
        head = self.output_heads[var_idx]
        if isinstance(head, ARHead) and d_v > 1:
            for k in range(d_v):
                logits = self.forward(values, latents).squeeze(1)
                coord_logit = logits[:, slice_v.start + k:slice_v.start + k + 1]
                values[:, slice_v.start + k] = self._sample_from_logits(coord_logit).squeeze(-1)
        else:
            logits = self.forward(values, latents).squeeze(1)
            values[:, slice_v] = self._sample_from_logits(logits[:, slice_v])

    def sample_observational(self, sample_count, depth, device):
        """Sample one row at a time in the model's ancestral order.

        Used for validation: produces samples from ``P(V)`` (no
        intervention) so the empirical table can be compared to the
        ground-truth observational distribution. ``depth`` must equal
        ``num_variables``. Returns a (sample_count, total_feature_dim)
        tensor; for dim=1 graphs total_feature_dim == num_variables and
        the layout is identical to the historical scalar-binary one.
        """
        if depth != self.num_variables:
            raise ValueError(
                "sample_observational requires depth={} for graph '{}'.".format(
                    self.num_variables, self.graph))

        latents = self.sample_latents(sample_count, 1, device=device)
        values = T.zeros((sample_count, self.total_feature_dim), device=device)

        update_order = self._build_confidence_order()
        if len(update_order) != depth:
            raise ValueError(
                "Sampling order must contain exactly {} variables.".format(depth))

        for var_idx in update_order:
            self._sample_one_variable_inplace(var_idx, values, latents)

        return values

    # Backwards-compat: old callers use ``sample_chain``. New code should
    # use ``sample_observational`` since the routine is graph-agnostic.
    def sample_chain(self, sample_count, depth, device):
        return self.sample_observational(sample_count, depth, device)
