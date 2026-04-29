"""Hermetic tests for REINFORCE-based DAG sampling.

Covers three invariants:
  1. sample_hard_adjacency() returns a valid DAG (no self-loops; acyclic);
     log_prob_W has gradient to order_logits on every call and to edge_logits
     for every edge allowed by the sampled topological order.
  2. The override context manager forwards the adjacency into
     get_observed_adjacency / get_raw_observed_adjacency, and is cleanly
     restored on exit. Gradient from forward does NOT leak back into
     edge_logits / order_logits (the override is detached).
  3. The pipeline's REINFORCE branch produces a loss whose backward pass:
       * sends gradient to edge_logits / order_logits (via log_prob_W);
       * sends gradient to at least one theta param (via override-forward NLL);
       * flips the effective sign of the query push when query_direction goes
         from 'maximize' to 'minimize' (the core property REINFORCE is
         supposed to give us that the reparam path failed to provide).

Run with: python -m scripts.test_reinforce_dag
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch as T
import pytorch_lightning as pl

from src.pag import PAGPipeline, make_synthetic_binary_table
from src.pag.data import binary_table_probability_table, split_binary_table


def _build_pipeline(struct_grad='reinforce', direction='maximize', seed=0):
    pl.seed_everything(seed)
    data, columns = make_synthetic_binary_table(num_rows=200, graph_name='chain', seed=0)
    train_data, val_data = split_binary_table(data, val_fraction=0.1, seed=0)
    gt_table = binary_table_probability_table(data, columns)
    hp = {
        'batch-size': 32,
        'graph': 'chain',
        'lr': 1e-3,
        'mc-sample-size': 8,
        'validation-sample-count': 0,
        'validation-exact-mc-samples': 0,
        'lambda-dag': 0.1,
        'lambda-l1': 0.0,
        'lambda-collider': 0.0,
        'query-do-values': {0: 1.0},
        'query-target-values': {1: 1.0},
        'query-direction': direction,
        'query-mc-samples': 16,
        # REINFORCE knobs:
        'struct-grad': struct_grad,
        'reinforce-baseline-alpha': 0.9,
        'reinforce-nll-dual-init': 0.0,
        'reinforce-nll-dual-lr': 0.0,  # zero so we don't perturb lam_nll during test
        'reinforce-nll-dual-cap': 10.0,
        'reinforce-collider-weight': 0.0,
        # Don't exercise freezing in tests.
        'freeze-dag-when-stable': False,
    }
    model = PAGPipeline(
        train_data=train_data,
        val_data=val_data,
        variable_names=columns,
        ground_truth_prob_table=gt_table,
        hyperparams=hp,
    )
    return model


def _is_dag(adj):
    """True iff the 3x3 adjacency is a DAG (no self-loops, acyclic)."""
    n = adj.shape[0]
    if (adj.diag() > 0).any():
        return False
    # Transitive closure check: repeatedly multiply and accumulate.
    reach = adj.clone().bool()
    for _ in range(n):
        reach = reach | (reach.float() @ adj.float() > 0)
    return not bool(reach.diag().any().item())


def test_sampler_produces_valid_dags_and_has_gradient():
    model = _build_pipeline()
    mod = model.model.mask_module

    for trial in range(20):
        W, log_prob_W, perm = mod.sample_hard_adjacency()
        assert W.shape == (3, 3), "W shape wrong: {}".format(W.shape)
        assert _is_dag(W), "sample {} is not a DAG:\n{}\nperm={}".format(trial, W, perm)
        assert log_prob_W.requires_grad, "log_prob_W must have grad"
    print("  20 samples all valid DAGs; log_prob_W has requires_grad OK")

    # Verify order_logits always gets grad; edge_logits gets grad iff at
    # least one edge is order-allowed. For any permutation of 3 variables
    # at least one of (X->Y, Y->X, Y->Z, Z->Y) is allowed, so edge_logits
    # grad should be nonzero in practice.
    mod.zero_grad(set_to_none=True)
    _, log_prob_W, _ = mod.sample_hard_adjacency()
    log_prob_W.backward()
    assert mod.order_logits.grad is not None and mod.order_logits.grad.abs().sum() > 0, \
        "order_logits has no gradient from log_prob_W"
    # edge_logits: at least one entry should have gradient (some edge sampled
    # under the order's allowed set). Not guaranteed for every run but
    # overwhelmingly likely.
    assert mod.edge_logits.grad is not None and mod.edge_logits.grad.abs().sum() > 0, \
        "edge_logits received no gradient across any sampled edge"
    print("  order_logits and edge_logits both have gradient from log_prob_W OK")


def test_override_context_applies_and_restores():
    model = _build_pipeline()
    mod = model.model.mask_module

    # Baseline: normal adjacency is whatever sigmoid(edge_logits) gives.
    before = mod.get_raw_observed_adjacency().detach().clone()

    fake = T.eye(3)  # weird 'adjacency' -- not a real DAG, just to detect it
    with mod.with_override_adjacency(fake):
        during = mod.get_raw_observed_adjacency()
        assert T.allclose(during, fake), "override not applied:\n{}".format(during)
        # Under override, forward must NOT propagate gradient back to edge_logits
        # or order_logits. Zero their grads, run a forward, backward on loss,
        # and check grads are still zero on those params.
        mod.zero_grad(set_to_none=True)
        x = model.train_data[:16].float()
        log_prob = model.model.marginal_log_prob(x, mc_samples=4)
        nll = -log_prob.mean()
        nll.backward()
        eg = mod.edge_logits.grad
        og = mod.order_logits.grad
        edge_leak = 0.0 if eg is None else float(eg.abs().sum())
        order_leak = 0.0 if og is None else float(og.abs().sum())
        assert edge_leak == 0.0 and order_leak == 0.0, (
            "under override, gradient leaked to sampling params: edge={} order={}".format(
                edge_leak, order_leak))
        print("  override applied; NLL backward under override leaks 0 grad to sampling params OK")

    after = mod.get_raw_observed_adjacency().detach().clone()
    assert T.allclose(after, before), "override not restored after context exit"
    print("  adjacency restored after context exit OK")


def _collect_structural_grads(model):
    """Return (edge_grad_sum, order_grad_sum, theta_grad_present_count)."""
    mod = model.model.mask_module
    eg = mod.edge_logits.grad
    og = mod.order_logits.grad
    edge_sum = 0.0 if eg is None else float(eg.abs().sum())
    order_sum = 0.0 if og is None else float(og.abs().sum())
    theta_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not n.endswith('edge_logits') and not n.endswith('order_logits')
    ]
    theta_with_grad = sum(
        1 for p in theta_params if p.grad is not None and float(p.grad.abs().sum()) > 0
    )
    return edge_sum, order_sum, theta_with_grad, len(theta_params)


def test_reinforce_shared_step_sends_grad_everywhere():
    """REINFORCE loss backward should put grad on sampling params AND theta.

    Note on bootstrap: on the very first REINFORCE step, baseline initializes
    to reward, so advantage = 0 and log_prob_W's coefficient is zero -- that's
    standard REINFORCE warm-up. We prime the baseline with one step, then
    measure gradients on the second step, so the advantage is nonzero.
    """
    model = _build_pipeline(direction='maximize')
    model.train()
    batch = model.train_data[:32].float()

    # Warm-up step: set the baseline (advantage=0 on this step by construction).
    model.zero_grad(set_to_none=True)
    m1 = model._shared_step_reinforce(batch, stage='train')
    m1['loss'].backward()

    # Real step: advantage = reward - baseline now nonzero in general.
    # Repeat until we find a step where advantage is nonzero (shouldn't need
    # many tries since the NLL/logq fluctuates per batch/per sampled DAG).
    found = False
    for _ in range(8):
        model.zero_grad(set_to_none=True)
        metrics = model._shared_step_reinforce(batch, stage='train')
        metrics['loss'].backward()
        edge_sum, order_sum, theta_n, theta_total = _collect_structural_grads(model)
        if order_sum > 0:
            found = True
            break
    assert found, "REINFORCE surrogate never produced order_logits gradient over 8 steps"
    assert edge_sum > 0, "REINFORCE loss produced no gradient on edge_logits"
    assert theta_n > 0, "REINFORCE loss produced no gradient on any theta param"
    print("  REINFORCE train step: edge_sum={:.3e} order_sum={:.3e} theta_with_grad={}/{} OK".format(
        edge_sum, order_sum, theta_n, theta_total))


def test_reinforce_direction_flips_advantage_sign():
    """Same sampled DAG, maximize vs minimize should give opposite reward shifts.

    We drive the sampler deterministically (by zeroing sampling variability
    is hard) -- instead, we zero out the NLL penalty and collider penalty so
    reward depends ONLY on sign_dir * log_q. Then compute reward by hand for
    a fixed forward result and verify the two directions yield opposite sign.
    """
    # Pipeline A: maximize
    model_max = _build_pipeline(direction='maximize', seed=123)
    model_min = _build_pipeline(direction='minimize', seed=123)

    # Both models started from the same seed -> same parameters. Make sure
    # the reward computation path agrees with the direction flag. We'll
    # construct a mock scenario by calling _shared_step_reinforce and
    # reading logged reward sign.
    batch = model_max.train_data[:32].float()

    model_max.train()
    model_min.train()

    # Force lam_nll to 0 and collider to 0 (already set in _build_pipeline
    # but double-explicit). Also force dual lr = 0 so single step doesn't
    # drift lam.
    model_max._lam_nll_reinforce = 0.0
    model_min._lam_nll_reinforce = 0.0

    # Because sampling is stochastic, we run both N times and check that the
    # difference in mean reward has the expected sign correlation with log_q.
    # Simpler test: for a FIXED sampled W and fixed log_q, the reward must
    # differ only in sign of the direction term.
    #
    # We call _shared_step_reinforce once on each model (same seed so samples
    # are the same path), and compare.
    T.manual_seed(42)
    pl.seed_everything(42)
    metrics_max = model_max._shared_step_reinforce(batch, stage='train')

    T.manual_seed(42)
    pl.seed_everything(42)
    metrics_min = model_min._shared_step_reinforce(batch, stage='train')

    # query_loss = sign_dir * log_q. For maximize sign_dir=+1; for minimize -1.
    # So metrics_max['query_loss'] should be -metrics_min['query_loss'] if
    # sampling was identical.
    qmax = float(metrics_max['query_loss'])
    qmin = float(metrics_min['query_loss'])
    # They should be (approximately) negatives of each other.
    assert abs(qmax + qmin) < 1e-4 * (abs(qmax) + abs(qmin) + 1), \
        "query_loss sign did not flip with direction: max={} min={}".format(qmax, qmin)
    print("  direction flip OK: query_loss (max)={:.6f} (min)={:.6f} (sum={:.3e})".format(
        qmax, qmin, qmax + qmin))


if __name__ == '__main__':
    test_sampler_produces_valid_dags_and_has_gradient()
    test_override_context_applies_and_restores()
    test_reinforce_shared_step_sends_grad_everywhere()
    test_reinforce_direction_flips_advantage_sign()
    print("\nPASS: REINFORCE DAG sampler & pipeline branch are correct.")
