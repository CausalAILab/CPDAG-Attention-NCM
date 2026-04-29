"""Verify that on_before_optimizer_step correctly masks gradients for alternating updates.

Hermetic unit test -- does NOT spin up a Lightning Trainer. It constructs a
PAGPipeline, fills every parameter's .grad with ones, then drives
on_before_optimizer_step at each phase of the alternation cycle and asserts:

  * On a W-only step, only `model.mask_module.edge_logits` still has nonzero
    grad; every other parameter has grad zeroed.
  * On a theta-only step, `model.mask_module.edge_logits` has zeroed grad; at
    least one other parameter still has nonzero grad.
  * When alternate_w_every_n_steps == 0 (disabled), NO grad is zeroed
    (joint-update regression guard).

Run with: python -m scripts.test_alternating_opt
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch as T
import pytorch_lightning as pl

from src.pag import PAGPipeline
from src.pag import make_synthetic_binary_table
from src.pag.data import binary_table_probability_table, split_binary_table


EDGE_LOGITS_NAME = 'model.mask_module.edge_logits'


def _fill_grads_with_ones(model):
    """Populate every trainable parameter's .grad with ones."""
    for p in model.parameters():
        if not p.requires_grad:
            continue
        p.grad = T.ones_like(p)


def _grad_nonzero_names(model):
    """Names of parameters whose .grad currently has any nonzero entry."""
    out = set()
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        if p.grad.abs().sum().item() > 0:
            out.add(n)
    return out


def _build_pipeline(alternate_n):
    pl.seed_everything(0)
    data, columns = make_synthetic_binary_table(num_rows=200, graph_name='chain', seed=0)
    train_data, val_data = split_binary_table(data, val_fraction=0.1, seed=0)
    gt_table = binary_table_probability_table(data, columns)

    hp = {
        'batch-size': 64,
        'graph': 'chain',
        'lr': 1e-3,
        'mc-sample-size': 16,
        'validation-sample-count': 0,
        'validation-exact-mc-samples': 0,
        'lambda-dag': 1.0,
        'lambda-l1': 0.0,
        'alternate-w-every-n-steps': alternate_n,
        'query-do-values': {0: 1.0},
        'query-target-values': {1: 1.0},
        'query-direction': 'maximize',
    }
    model = PAGPipeline(
        train_data=train_data,
        val_data=val_data,
        variable_names=columns,
        ground_truth_prob_table=gt_table,
        hyperparams=hp,
    )
    return model


class _StepStub:
    """Injects a fixed value for self.global_step, which the hook reads."""

    def __init__(self, pipeline, step):
        self.pipeline = pipeline
        self.step = step
        self._orig = PAGPipeline.global_step if isinstance(
            PAGPipeline.__dict__.get('global_step'), property) else None

    def __enter__(self):
        # property-shadow on the instance
        self.pipeline.__dict__['_patched_global_step'] = self.step
        # class-level property that checks instance __dict__
        def getter(instance):
            return instance.__dict__.get('_patched_global_step', 0)
        PAGPipeline.global_step = property(getter)
        return self

    def __exit__(self, exc_type, exc, tb):
        # Reset to a plain attribute (Lightning attaches its own on fit anyway)
        try:
            del PAGPipeline.global_step
        except AttributeError:
            pass


def _assert_eq_sets(label, got, want):
    if got != want:
        raise AssertionError(
            "{}: expected {} got {}".format(label, sorted(want), sorted(got)))


def _assert_in(label, name, container):
    if name in container:
        raise AssertionError(
            "{}: expected '{}' NOT in {}, but it was".format(label, name, sorted(container)))


def test_alternating_enabled():
    N = 3
    model = _build_pipeline(alternate_n=N)
    optimizer = model.configure_optimizers()

    edge_logits = getattr(model.model.mask_module, 'edge_logits', None)
    assert edge_logits is not None
    assert any(n == EDGE_LOGITS_NAME for n, _ in model.named_parameters())

    # A non-edge theta parameter to use as a sanity-check reference.
    other_param_name = next(n for n, _ in model.named_parameters() if n != EDGE_LOGITS_NAME)

    # Step 0, 1 -> theta-only; Step 2 -> W-only; Step 3, 4 -> theta-only; Step 5 -> W-only
    expected_w_only = {2, 5}

    for step in range(6):
        _fill_grads_with_ones(model)
        with _StepStub(model, step):
            model.on_before_optimizer_step(optimizer)

        nonzero = _grad_nonzero_names(model)
        if step in expected_w_only:
            _assert_eq_sets("step {} W-only".format(step), nonzero, {EDGE_LOGITS_NAME})
            print("step {} W-only: only {} has nonzero grad OK".format(step, EDGE_LOGITS_NAME))
        else:
            _assert_in("step {} theta-only".format(step), EDGE_LOGITS_NAME, nonzero)
            assert other_param_name in nonzero
            print("step {} theta-only: {} nonzero (no edge_logits) OK".format(
                step, len(nonzero)))


def test_alternating_disabled():
    """When N=0, the hook is a no-op; every param's grad is preserved."""
    model = _build_pipeline(alternate_n=0)
    optimizer = model.configure_optimizers()

    all_trainable = {n for n, p in model.named_parameters() if p.requires_grad}

    for step in range(3):
        _fill_grads_with_ones(model)
        with _StepStub(model, step):
            model.on_before_optimizer_step(optimizer)
        nonzero = _grad_nonzero_names(model)
        _assert_eq_sets("disabled step {}".format(step), nonzero, all_trainable)
    print("disabled (N=0): all {} trainable params retain grad on every step OK".format(
        len(all_trainable)))


def test_w_only_lr_creates_param_groups():
    """If --w-only-lr is set, edge_logits gets its own AdamW param group."""
    model = _build_pipeline(alternate_n=3)
    model.w_only_lr = 5e-4
    optimizer = model.configure_optimizers()
    assert len(optimizer.param_groups) == 2, (
        "expected 2 param groups when w_only_lr is set, got {}".format(len(optimizer.param_groups)))
    # Find the group containing edge_logits:
    edge = model.model.mask_module.edge_logits
    edge_group = next(g for g in optimizer.param_groups if any(p is edge for p in g['params']))
    other_group = next(g for g in optimizer.param_groups if g is not edge_group)
    assert edge_group['lr'] == 5e-4
    assert other_group['lr'] == model.lr
    print("w_only_lr param groups OK (edge lr={}, other lr={})".format(
        edge_group['lr'], other_group['lr']))


if __name__ == '__main__':
    test_alternating_enabled()
    test_alternating_disabled()
    test_w_only_lr_creates_param_groups()
    print("\nPASS: alternating optimization gradient masking is correct.")
