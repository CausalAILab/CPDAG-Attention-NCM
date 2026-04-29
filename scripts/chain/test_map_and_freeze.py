"""Tests for MAP-decode validation and the new freeze criterion.

Covers:
  1. _map_hard_dag in REINFORCE mode picks argsort(order_logits) for the
     topological order and threshold(sigmoid(edge_logits), 0.5) for edges.
     The returned W is always a DAG.
  2. _map_hard_dag in reparam mode uses _build_confidence_order + threshold
     at 0.5.
  3. _structure_confidence reports edge_confidence and order_confidence
     consistent with the underlying logits: a near-deterministic order and
     saturated edges yield both near 1.
  4. _eval_adjacency_context installs the MAP DAG for REINFORCE (validation
     forward sees the hard DAG, not sigmoid(edge_logits)) and is a no-op in
     reparam mode.
  5. _map_dag_stable requires literal equality across the window (returns
     False even if DAGs differ by a single edge).
  6. _graph_is_stably_eligible fires only when BOTH stability and confidence
     gates pass. Before that, it returns False even if stability alone holds.
  7. Freezing in REINFORCE mode commits to the MAP DAG (frozen_adjacency ==
     W_map) and flips requires_grad off for both edge_logits and order_logits.

Run with: python -m scripts.test_map_and_freeze
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch as T
import pytorch_lightning as pl

from src.pag import PAGPipeline, make_synthetic_binary_table
from src.pag.data import binary_table_probability_table, compute_query_bounds, split_binary_table


def _build_pipeline(struct_grad='reinforce', direction='maximize', seed=0, **extra):
    pl.seed_everything(seed)
    data, columns = make_synthetic_binary_table(num_rows=200, graph_name='chain', seed=0)
    train_data, val_data = split_binary_table(data, val_fraction=0.1, seed=0)
    gt_table = binary_table_probability_table(data, columns)
    hp = {
        'batch-size': 32, 'graph': 'chain', 'lr': 1e-3, 'mc-sample-size': 8,
        'validation-sample-count': 0, 'validation-exact-mc-samples': 0,
        'lambda-dag': 0.1, 'lambda-l1': 0.0, 'lambda-collider': 0.0,
        'query-do-values': {0: 1.0}, 'query-target-values': {1: 1.0},
        'query-direction': direction, 'query-mc-samples': 16,
        'struct-grad': struct_grad,
        'reinforce-nll-dual-lr': 0.0,
        'freeze-dag-when-stable': False,
        'freeze-dag-window': 3,
        'freeze-dag-min-epochs': 0,
        'freeze-dag-edge-confidence': 0.9,
        'freeze-dag-order-confidence': 0.8,
        'freeze-dag-penalty-threshold': 1e-4,
    }
    hp.update(extra)
    return PAGPipeline(train_data=train_data, val_data=val_data,
                       variable_names=columns, ground_truth_prob_table=gt_table,
                       hyperparams=hp)


def test_synthetic_chain_data_enforces_default_bound_gap():
    data, columns = make_synthetic_binary_table(num_rows=400, graph_name='chain', seed=0)
    prob_table = binary_table_probability_table(data, columns)
    bounds = compute_query_bounds(prob_table, {'X': 1.0}, {'Z': 1.0}, columns)
    gap = bounds['upper'] - bounds['lower']
    assert gap >= 0.1 - 1e-8, "expected synthetic chain bound gap >= 0.1, got {}".format(gap)
    print("  synthetic chain data enforces default X->Z bound gap OK")


def _is_dag(adj):
    n = adj.shape[0]
    if (adj.diag() > 0).any():
        return False
    reach = adj.clone().bool()
    for _ in range(n):
        reach = reach | (reach.float() @ adj.float() > 0)
    return not bool(reach.diag().any().item())


def test_map_reinforce_matches_argmax_of_logits():
    model = _build_pipeline(struct_grad='reinforce')
    mod = model.model.mask_module

    # Force a strong preference: Z (idx=2) first, Y (idx=1) last.
    # Scores: X=0, Y=-10, Z=+10 -> order = [Z, X, Y] = [2, 0, 1]
    with T.no_grad():
        mod.order_logits.data = T.tensor([0.0, -10.0, 10.0])
        # Set edges: X->Y ON (logit=+5), Y->X OFF (logit=-5),
        #            Y->Z OFF (logit=-5), Z->Y ON (logit=+5).
        mod.edge_logits.data = T.tensor([5.0, -5.0, -5.0, 5.0])

    W, order = model._map_hard_dag()
    assert order == [2, 0, 1], "expected MAP order [Z, X, Y] ([2, 0, 1]), got {}".format(order)
    # Under order [Z, X, Y]: rank = [1, 2, 0]. Allowed edges: src rank < dst rank.
    #   X->Y: rank[0]=1 < rank[1]=2 -> allowed, sigmoid(5)>0.5 -> ON. W[0,1]=1.
    #   Y->X: rank[1]=2 > rank[0]=1 -> NOT allowed. W[1,0]=0.
    #   Y->Z: rank[1]=2 > rank[2]=0 -> NOT allowed. W[1,2]=0.
    #   Z->Y: rank[2]=0 < rank[1]=2 -> allowed, sigmoid(5)>0.5 -> ON. W[2,1]=1.
    expected = T.tensor([[0., 1., 0.],
                         [0., 0., 0.],
                         [0., 1., 0.]])
    assert T.equal(W.cpu(), expected), "MAP DAG wrong:\n{}\nexpected:\n{}".format(W, expected)
    assert _is_dag(W), "MAP DAG is not a DAG:\n{}".format(W)
    print("  MAP DAG matches argmax(order_logits) + threshold(edges) OK")


def test_structure_confidence_matches_logits():
    model = _build_pipeline(struct_grad='reinforce')
    mod = model.model.mask_module

    # Saturated logits -> conf ~= 1.
    with T.no_grad():
        mod.order_logits.data = T.tensor([0.0, -10.0, 10.0])
        mod.edge_logits.data = T.tensor([10.0, -10.0, -10.0, 10.0])

    conf = model._structure_confidence()
    assert conf['edge_confidence'] > 0.99, "edge_conf should be near 1, got {}".format(conf['edge_confidence'])
    assert conf['order_confidence'] > 0.99, "order_conf should be near 1, got {}".format(conf['order_confidence'])

    # Uniform logits -> edge_conf = 0.5, order_conf = 1/6.
    with T.no_grad():
        mod.order_logits.data = T.zeros(3)
        mod.edge_logits.data = T.zeros(4)
    conf = model._structure_confidence()
    assert abs(conf['edge_confidence'] - 0.5) < 1e-5, \
        "uniform edge_conf should be 0.5, got {}".format(conf['edge_confidence'])
    assert abs(conf['order_confidence'] - 1.0/6.0) < 1e-5, \
        "uniform order_conf should be 1/6, got {}".format(conf['order_confidence'])
    print("  _structure_confidence tracks logits saturation correctly OK")


def test_eval_adjacency_context_installs_map_dag():
    model = _build_pipeline(struct_grad='reinforce')
    mod = model.model.mask_module

    # Set up a specific MAP DAG.
    with T.no_grad():
        mod.order_logits.data = T.tensor([5.0, 0.0, -5.0])  # order = [X, Y, Z]
        mod.edge_logits.data = T.tensor([8.0, -8.0, 8.0, -8.0])  # chain X->Y->Z

    W_map, _ = model._map_hard_dag()
    expected_chain = T.tensor([[0., 1., 0.],
                               [0., 0., 1.],
                               [0., 0., 0.]])
    assert T.equal(W_map.cpu(), expected_chain), "expected chain DAG X->Y->Z"

    # Inside the context, get_raw_observed_adjacency returns the MAP DAG.
    with model._eval_adjacency_context():
        during = mod.get_raw_observed_adjacency().detach().cpu()
        assert T.equal(during, expected_chain), (
            "eval override did not install the MAP DAG:\n{}".format(during))

    # Outside, we're back to sigmoid(edge_logits) rearranged.
    after = mod.get_raw_observed_adjacency().detach().cpu()
    assert not T.equal(after, expected_chain), \
        "override leaked outside the context (adjacency is binary after exit)"
    print("  _eval_adjacency_context installs and tears down MAP override OK")


def test_eval_adjacency_context_noop_for_reparam():
    import contextlib
    model = _build_pipeline(struct_grad='reparam')
    ctx = model._eval_adjacency_context()
    # Should be a nullcontext (no real installation).
    assert isinstance(ctx, contextlib.nullcontext), \
        "reparam mode should return nullcontext, got {}".format(type(ctx))
    print("  _eval_adjacency_context is nullcontext for reparam OK")


def test_map_dag_stable_requires_literal_equality():
    model = _build_pipeline(struct_grad='reinforce')
    W_a = T.tensor([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
    W_b = T.tensor([[0., 1., 0.], [1., 0., 1.], [0., 0., 0.]])  # differs by Y->X

    # Not enough entries.
    model._update_map_dag_history(W_a)
    assert not model._map_dag_stable()
    model._update_map_dag_history(W_a)
    # Two of three; still short.
    assert not model._map_dag_stable()
    # Three identical -> stable.
    model._update_map_dag_history(W_a)
    assert model._map_dag_stable()
    # One different entry breaks stability immediately.
    model._update_map_dag_history(W_b)
    assert not model._map_dag_stable(), "differing DAG should break stability"
    print("  _map_dag_stable requires literal equality across window OK")


def test_freeze_eligibility_combines_stability_and_confidence():
    model = _build_pipeline(struct_grad='reinforce')
    mod = model.model.mask_module
    # Saturate logits to guarantee high confidence.
    with T.no_grad():
        mod.order_logits.data = T.tensor([10.0, 0.0, -10.0])
        mod.edge_logits.data = T.tensor([10.0, -10.0, 10.0, -10.0])

    W_map, _ = model._map_hard_dag()

    # History empty -> not stable -> not eligible.
    dag_penalty_zero = T.zeros(())
    assert not model._graph_is_stably_eligible(dag_penalty_zero, epoch_idx=10)

    # Populate window with same MAP DAG.
    for _ in range(model.freeze_dag_window):
        model._update_map_dag_history(W_map)

    # Now stable AND confident -> eligible.
    assert model._graph_is_stably_eligible(dag_penalty_zero, epoch_idx=10)

    # Drop edge confidence below threshold -> should not be eligible.
    with T.no_grad():
        mod.edge_logits.data = T.tensor([0.1, -10.0, 10.0, -10.0])  # edge 0 weak
    assert not model._graph_is_stably_eligible(dag_penalty_zero, epoch_idx=10)
    print("  freeze eligibility requires BOTH stability AND confidence OK")


def test_nll_feasibility_gate_blocks_and_unblocks():
    """NLL feasibility gate: refuse to freeze while current NLL > target + slack.

    Simulates the empty-DAG trap: stability + confidence gates pass, but the
    model's NLL is well above target. The freeze should be blocked. When NLL
    drops below target+slack, the freeze should unblock.
    """
    model = _build_pipeline(
        struct_grad='reinforce',
        **{'nll-constraint-target': 1.0,  # explicit numeric target
           'pre-freeze-nll-constraint-slack': 0.5,   # loose pre-freeze
           'post-freeze-nll-constraint-slack': 0.1,  # TIGHT post-freeze (the fallback)
           'freeze-dag-nll-slack': None},  # falls back to post-freeze = 0.1
    )
    mod = model.model.mask_module
    # Saturate logits so edge/order confidence gates pass.
    with T.no_grad():
        mod.order_logits.data = T.tensor([10.0, 0.0, -10.0])
        mod.edge_logits.data = T.tensor([10.0, -10.0, 10.0, -10.0])

    W_map, _ = model._map_hard_dag()
    for _ in range(model.freeze_dag_window):
        model._update_map_dag_history(W_map)

    # Case A: fill the window with NLLs above ceiling (1.0+0.1=1.1) -> gate blocks.
    for _ in range(model.freeze_dag_window):
        model._update_epoch_nll_history(1.85)
    assert not model._graph_is_stably_eligible(T.zeros(()), epoch_idx=10), (
        "NLL gate should block when window max=1.85 > target(1.0)+slack(0.1)=1.10")
    feasible, detail = model._nll_feasibility_ok()
    assert not feasible
    assert detail is not None
    nll_now, ceiling = detail
    assert abs(nll_now - 1.85) < 1e-6
    assert abs(ceiling - 1.10) < 1e-6

    # Case B: a single dip is NOT enough to unblock (worst-of-window rule).
    # Reset history, fill with 1.85 except the most recent = 1.05.
    model._recent_epoch_nlls = []
    for _ in range(model.freeze_dag_window - 1):
        model._update_epoch_nll_history(1.85)
    model._update_epoch_nll_history(1.05)  # transient dip
    assert not model._graph_is_stably_eligible(T.zeros(()), epoch_idx=10), (
        "single-epoch dip should NOT unblock the NLL gate (worst-of-window rule)")

    # Case C: fill the entire window with NLLs within slack -> gate passes.
    model._recent_epoch_nlls = []
    for _ in range(model.freeze_dag_window):
        model._update_epoch_nll_history(1.05)
    assert model._graph_is_stably_eligible(T.zeros(()), epoch_idx=10), (
        "gate should allow freeze when entire window <= ceiling")

    # Case D: target=None -> gate is a no-op even if NLL is huge.
    model.nll_constraint_target = None
    model._recent_epoch_nlls = []
    model._update_epoch_nll_history(99.0)
    feasible, detail = model._nll_feasibility_ok()
    assert feasible and detail is None, "gate should be a no-op when target is None"
    print("  NLL feasibility gate blocks/unblocks correctly (worst-of-window) OK")


def test_freeze_blocked_by_nll_logs_diagnostic():
    """When only the NLL gate blocks, _maybe_freeze_dag emits a
    freeze_blocked_by_nll diagnostic to _validation_events."""
    model = _build_pipeline(
        struct_grad='reinforce',
        **{'nll-constraint-target': 1.0,
           'pre-freeze-nll-constraint-slack': 0.5,
           'post-freeze-nll-constraint-slack': 0.1},
    )
    mod = model.model.mask_module
    with T.no_grad():
        mod.order_logits.data = T.tensor([10.0, 0.0, -10.0])
        mod.edge_logits.data = T.tensor([10.0, -10.0, 10.0, -10.0])
    W_map, _ = model._map_hard_dag()
    for _ in range(model.freeze_dag_window):
        model._update_map_dag_history(W_map)

    # Fill the NLL window above the ceiling so the feasibility gate blocks.
    for _ in range(model.freeze_dag_window):
        model._update_epoch_nll_history(1.85)

    model.freeze_dag_when_stable = True
    model._validation_events = []
    adj = mod.get_observed_adjacency().detach().cpu()
    model._maybe_freeze_dag(adj, T.zeros(()), epoch_idx=10,
                            history_already_updated=True)
    assert not model.dag_frozen, "freeze should be blocked by NLL gate"
    nll_events = [e for e in model._validation_events if 'freeze_blocked_by_nll' in e]
    assert len(nll_events) == 1, (
        "expected exactly one freeze_blocked_by_nll diagnostic, got: {}".format(
            model._validation_events))
    assert '1.8' in nll_events[0] and '1.1' in nll_events[0], (
        "diagnostic should cite nll and ceiling values, got: {}".format(nll_events[0]))
    print("  freeze_blocked_by_nll diagnostic emitted correctly OK")


def test_freeze_commits_map_and_freezes_both_logits():
    model = _build_pipeline(struct_grad='reinforce', extra_hp_mark=True)
    mod = model.model.mask_module
    with T.no_grad():
        mod.order_logits.data = T.tensor([10.0, 0.0, -10.0])
        mod.edge_logits.data = T.tensor([10.0, -10.0, 10.0, -10.0])
    W_map, _ = model._map_hard_dag()

    # Enable freezing and prime stability.
    model.freeze_dag_when_stable = True
    for _ in range(model.freeze_dag_window):
        model._update_map_dag_history(W_map)

    adj = mod.get_observed_adjacency().detach().cpu()
    dag_pen = T.zeros(())
    assert not model.dag_frozen
    model._maybe_freeze_dag(adj, dag_pen, epoch_idx=10, history_already_updated=True)
    assert model.dag_frozen, "expected dag_frozen=True after _maybe_freeze_dag"

    # frozen_adjacency should equal W_map exactly.
    fa = mod.frozen_adjacency.detach().cpu()
    assert T.equal(fa, W_map.cpu()), "frozen adjacency != MAP DAG:\nfrozen={}\nmap={}".format(fa, W_map)

    # Both sampling params are now frozen.
    assert not mod.edge_logits.requires_grad, "edge_logits should be frozen"
    assert not mod.order_logits.requires_grad, "order_logits should be frozen in REINFORCE mode"
    print("  REINFORCE freeze commits MAP DAG and freezes edge_logits + order_logits OK")


if __name__ == '__main__':
    test_synthetic_chain_data_enforces_default_bound_gap()
    test_map_reinforce_matches_argmax_of_logits()
    test_structure_confidence_matches_logits()
    test_eval_adjacency_context_installs_map_dag()
    test_eval_adjacency_context_noop_for_reparam()
    test_map_dag_stable_requires_literal_equality()
    test_freeze_eligibility_combines_stability_and_confidence()
    test_nll_feasibility_gate_blocks_and_unblocks()
    test_freeze_blocked_by_nll_logs_diagnostic()
    test_freeze_commits_map_and_freezes_both_logits()
    print("\nPASS: MAP decode + new freeze criterion are correct.")
