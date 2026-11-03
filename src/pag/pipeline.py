import contextlib
import math

import pytorch_lightning as pl
import torch as T
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
try:
    from pytorch_lightning.utilities.rank_zero import rank_zero_info
except ModuleNotFoundError:
    from pytorch_lightning.utilities.distributed import rank_zero_info
import numpy as np
import pandas as pd

from .data import (BinaryTableDataset, binary_table_probability_table, probability_table_kl,
                    compute_query_bounds, empirical_entropy, per_variable_marginal_kl)
from .graphs import get_graph_config
from .model import PAGModel


class PAGPipeline(pl.LightningModule):
    def __init__(
        self,
        train_data,
        val_data=None,
        variable_names=None,
        ground_truth_prob_table=None,
        ground_truth_query_bounds=None,
        hyperparams=None,
    ):
        super().__init__()
        if hyperparams is None:
            hyperparams = {}

        self.save_hyperparameters(ignore=['train_data', 'val_data', 'ground_truth_prob_table',
                                          'ground_truth_query_bounds'])

        self.train_data = train_data.float()
        self.val_data = None if val_data is None else val_data.float()
        self.variable_names = variable_names or ["v{}".format(i) for i in range(train_data.shape[1])]
        self.graph = hyperparams.get('graph', 'chain')

        # Validate the graph against the registry. Each graph carries its
        # own variable list and allowed-edge layout; here we just confirm
        # the data column count and (uppercase) names line up with what the
        # graph config declares.
        self.graph_config = get_graph_config(self.graph)
        expected_n = self.graph_config.num_variables

        # Per-variable feature dimensions. Accepts a dict {var_name: int}
        # via hyperparams['v-sizes']. None defaults to all-1s, preserving
        # the historical scalar-binary layout.
        v_sizes_hp = hyperparams.get('v-sizes', None)
        if v_sizes_hp is None:
            self.v_sizes = {v: 1 for v in self.graph_config.variable_names}
        else:
            missing = [v for v in self.graph_config.variable_names if v not in v_sizes_hp]
            if missing:
                raise ValueError(
                    "v-sizes missing entries for variables: {}".format(missing))
            self.v_sizes = {v: int(v_sizes_hp[v]) for v in self.graph_config.variable_names}
        if any(s < 1 for s in self.v_sizes.values()):
            raise ValueError("v-sizes entries must be >= 1; got {}.".format(self.v_sizes))
        self.total_feature_dim = sum(self.v_sizes.values())
        self.is_high_dim = any(s > 1 for s in self.v_sizes.values())
        if train_data.shape[1] != self.total_feature_dim:
            raise ValueError(
                "Pipeline for graph '{}' expects total feature dim {} (v-sizes={}), got {} columns.".format(
                    self.graph, self.total_feature_dim, self.v_sizes, train_data.shape[1]))

        normalized_names = [str(name).upper() for name in self.variable_names]
        if normalized_names != list(self.graph_config.variable_names):
            raise ValueError(
                "Pipeline variable names {} do not match graph '{}' which expects {}.".format(
                    self.variable_names, self.graph, self.graph_config.variable_names))
        # Optional override for the ground-truth bound used in validation
        # logging (e.g. the precomputed bounds shipped with paper_bound
        # datasets). When None we fall back to bounds computed from the
        # empirical joint via ``compute_query_bounds``.
        self._ground_truth_query_bounds_override = ground_truth_query_bounds

        self.batch_size = hyperparams.get('batch-size', 256)
        # Dataloader workers: 0 disables multiprocessing (default for
        # historical determinism); >0 enables persistent workers.
        self.num_workers = int(hyperparams.get('num-workers', 4))
        self.lr = hyperparams.get('lr', 1e-3)
        self.post_freeze_lr = hyperparams.get('post-freeze-lr')
        if self.post_freeze_lr is None:
            self.post_freeze_lr = self.lr / 10.0
        self.post_freeze_plateau_factor = hyperparams.get('post-freeze-plateau-factor', 0.5)
        self.post_freeze_plateau_patience = hyperparams.get('post-freeze-plateau-patience', 10)
        self.post_freeze_min_lr = hyperparams.get('post-freeze-min-lr', 1e-6)
        self.weight_decay = hyperparams.get('weight-decay', 1e-4)
        self.mc_sample_size = hyperparams.get('mc-sample-size', 128)
        self.print_loss_every = hyperparams.get('print-loss-every', 10)
        self.validation_sample_count = hyperparams.get('validation-sample-count', 10000)
        self.validation_exact_mc_samples = hyperparams.get('validation-exact-mc-samples', 4096)
        self.validation_depth = hyperparams.get('validation-depth', 3)
        self.print_prob_table_every = hyperparams.get('print-prob-table-every', 1)
        # MAP-decode threshold: an edge is included in the MAP DAG iff its
        # soft probability strictly exceeds this value. Default 0 ("no
        # threshold" -- every edge with nonzero soft prob ends up in the
        # MAP DAG, subject to the topological-order constraint). Pass a
        # positive value (e.g. 0.1) to apply a stricter cutoff.
        self.map_edge_threshold = float(hyperparams.get('map-edge-threshold', 0.0))
        if self.map_edge_threshold < 0:
            raise ValueError("map-edge-threshold must be >= 0.")
        self.lambda_dag = hyperparams.get('lambda-dag', 1.0)
        self.lambda_l1 = hyperparams.get('lambda-l1', 1e-3)
        self.lambda_collider = hyperparams.get('lambda-collider', 0.0)
        self.query_do_values = hyperparams.get('query-do-values', None)
        self.query_target_values = hyperparams.get('query-target-values', None)
        self.query_direction = hyperparams.get('query-direction', 'maximize')
        self.query_mc_samples = hyperparams.get('query-mc-samples', None)
        # --- query log-prob estimator ---
        # See PAGModel.compute_query_log_prob for details. 'auto' picks
        # 'enum' when the free-coord grid is small (default cap 512), else
        # 'sampled'. 'is' is the legacy uniform-IS path (Jensen-biased on
        # log scale).
        self.query_loss_mode = hyperparams.get('query-loss-mode', 'auto')
        if self.query_loss_mode not in ('auto', 'enum', 'sampled', 'is'):
            raise ValueError(
                "query-loss-mode must be 'auto'/'enum'/'sampled'/'is'.")
        self.query_sampled_n = int(hyperparams.get('query-sampled-n', 1024))
        self.query_enum_cap = int(hyperparams.get('query-enum-cap', 512))
        self.query_is_samples = int(hyperparams.get('query-is-samples', 64))
        # --- A1: gradient routing for the query signal (phased) ---
        # 'all'                : query loss flows to every parameter.
        # 'edge-logits-only'   : pre-freeze, gradient is applied ONLY to
        #                        mask_module.edge_logits via a surrogate, so
        #                        query biases structure within the MEC without
        #                        corrupting CPDs. Post-freeze (edge_logits no
        #                        longer learnable) it falls back to 'all',
        #                        letting query traverse the CPD basin to
        #                        explore the model-class bound.
        self.query_grad_route = hyperparams.get('query-grad-route', 'edge-logits-only')
        if self.query_grad_route not in {'all', 'edge-logits-only'}:
            raise ValueError("query-grad-route must be 'all' or 'edge-logits-only'.")
        # --- Lambda strategy per phase ---
        # Each phase independently picks 'dual' (A2 dual ascent) or 'schedule'
        # (fixed log-linear decay). Defaults preserve historical behavior:
        # pre-freeze dual, post-freeze schedule.
        self.pre_freeze_lam_mode = hyperparams.get('pre-freeze-lam-mode', 'dual')
        self.post_freeze_lam_mode = hyperparams.get('post-freeze-lam-mode', 'schedule')
        if self.pre_freeze_lam_mode not in {'dual', 'schedule'}:
            raise ValueError("pre-freeze-lam-mode must be 'dual' or 'schedule'.")
        if self.post_freeze_lam_mode not in {'dual', 'schedule'}:
            raise ValueError("post-freeze-lam-mode must be 'dual' or 'schedule'.")

        # --- A2 dual ascent (used by either phase in 'dual' mode) ---
        #   lambda <- clamp(lambda - eta * (nll - nll_target - slack), 0, cap)
        # Sign note: our loss is `nll + lambda * query_loss`, so lambda
        # scales the query OBJECTIVE, not the constraint. Growing lambda
        # increases query pressure, which tends to corrupt nll. The correct
        # response to a violated constraint (nll too high) is therefore to
        # SHRINK lambda. See _update_dual_lambda for the full derivation.
        # Updated either per-epoch (default) or per-batch. Per-batch lets
        # lambda react at the same timescale as CPD updates -- post-freeze
        # query through the full CPD set moves nll within a single epoch,
        # which a per-epoch dual can't track fast enough. Per-batch updates
        # use an EMA-smoothed NLL to damp per-batch variance.
        self.query_dual_update_freq = hyperparams.get('query-dual-update-freq', 'epoch')
        if self.query_dual_update_freq not in {'epoch', 'batch'}:
            raise ValueError("query-dual-update-freq must be 'epoch' or 'batch'.")
        self.query_dual_nll_ema_alpha = hyperparams.get('query-dual-nll-ema-alpha', 0.9)
        # Pre-freeze dual hyperparameters
        self.query_lam_init = hyperparams.get('query-lam-init', 0.0)
        self.query_lam_lr = hyperparams.get('query-lam-lr', 0.1)
        self.query_lam_cap = hyperparams.get('query-lam-cap', 10.0)
        self.query_lam_floor = float(hyperparams.get('query-lam-floor', 0.0))
        self.query_lam_grow_rate = float(hyperparams.get('query-lam-grow-rate', 0.0))
        # Post-freeze dual hyperparameters. Separate from pre-freeze because
        # post-freeze routes the query gradient through the full CPD parameter
        # set rather than just edge_logits, so the same lambda has much larger
        # leverage and cap/lr usually need to be much smaller.
        self.post_freeze_dual_init = hyperparams.get('post-freeze-dual-init', 0.0)
        self.post_freeze_dual_lr = hyperparams.get('post-freeze-dual-lr', 0.01)
        self.post_freeze_dual_cap = hyperparams.get('post-freeze-dual-cap', 1.0)
        # NLL constraint shared across phases. Target accepts:
        #   * 'auto' -> empirical entropy of train_data + nll-constraint-target-margin.
        #              Theoretical lower bound on NLL for any normalized model;
        #              data-derived, no pretrain needed.
        #   * 'none' / None -> running minimum of observed NLL (drifts down).
        #   * a float       -> use as the fixed reference value.
        self.nll_constraint_slack = hyperparams.get('nll-constraint-slack', 1e-2)
        # Per-phase slack overrides. Default to the shared nll_constraint_slack
        # when unset (value of None is treated as unset). Use different values
        # when you want tighter/looser NLL tolerance in each phase (e.g., small
        # slack pre-freeze to protect structure learning, larger slack
        # post-freeze to give query room to explore CPD bounds).
        pre_slack = hyperparams.get('pre-freeze-nll-constraint-slack', None)
        post_slack = hyperparams.get('post-freeze-nll-constraint-slack', None)
        self.pre_freeze_nll_constraint_slack = (
            self.nll_constraint_slack if pre_slack is None else float(pre_slack))
        self.post_freeze_nll_constraint_slack = (
            self.nll_constraint_slack if post_slack is None else float(post_slack))
        self.nll_constraint_warmup_epochs = hyperparams.get('nll-constraint-warmup-epochs', 0)
        self.nll_constraint_target_margin = hyperparams.get('nll-constraint-target-margin', 0.05)
        self.nll_constraint_target = self._resolve_nll_constraint_target(
            hyperparams.get('nll-constraint-target', 'auto'),
            train_data,
        )
        self._query_lam = max(float(self.query_lam_init), float(self.query_lam_floor))
        self._nll_target_running = None  # tracks running-min nll for current phase
        self._nll_ema = None              # EMA of batch NLL (used in batch mode)

        # --- Pre-freeze schedule hyperparameters (used when mode='schedule') ---
        # Decay clock starts at epoch 0 and runs over decay_epochs.
        self.pre_freeze_query_lam_init = hyperparams.get('pre-freeze-query-lam-init', 5.0)
        self.pre_freeze_query_lam_min = hyperparams.get('pre-freeze-query-lam-min', 0.1)
        self.pre_freeze_query_lam_decay_epochs = hyperparams.get('pre-freeze-query-lam-decay-epochs', 100)
        # --- Post-freeze schedule hyperparameters (used when mode='schedule') ---
        # Decay clock starts at dag_frozen_epoch and runs over decay_epochs.
        self.post_freeze_query_lam_init = hyperparams.get('post-freeze-query-lam-init', 1.0)
        self.post_freeze_query_lam_min = hyperparams.get('post-freeze-query-lam-min', 0.1)
        self.post_freeze_query_lam_decay_epochs = hyperparams.get('post-freeze-query-lam-decay-epochs', 50)
        # --- Alternating optimization (Proposal 1) ---
        # Decouples W (edge_logits) from theta (CPDs) by only updating one at a
        # time. When alternate_w_every_n_steps == N > 0:
        #   * step k is a W-only step if (k+1) % N == 0
        #   * all other steps are theta-only (edge_logits grad zeroed)
        # The combined loss is still used to produce gradients -- we just mask
        # which params actually get updated, via zeroing grads in
        # on_before_optimizer_step. This lets W respond to the query-induced
        # surrogate gradient without competing against theta in the same step,
        # which is the gradient pathology diagnosed in the straight-through
        # investigation.
        #
        # When 0 (default) the optimizer is a plain joint update (historical
        # behavior).
        self.alternate_w_every_n_steps = int(hyperparams.get('alternate-w-every-n-steps', 0))
        # Optional separate LR for edge_logits. None -> same as self.lr.
        w_only_lr = hyperparams.get('w-only-lr', None)
        self.w_only_lr = None if w_only_lr is None else float(w_only_lr)

        # --- REINFORCE-based structure learning (Proposal 2) ---
        # When struct_grad == 'reinforce', we stop relying on the
        # reparameterized sigmoid(edge_logits) for W's gradient. Instead:
        #   * order_logits + edge_logits define a distribution over hard DAGs
        #     via topological-order-first sampling (Plackett-Luce + Bernoulli).
        #   * We sample one hard DAG per training batch, forward theta's NLL
        #     and the query log-prob under that DAG (via the model's override
        #     context), and build a scalar reward
        #         R = sign_dir * log_q(batch)
        #             - lam_nll * max(0, nll - nll_target)
        #             - lam_col * 1[collider at Y under sampled W]
        #     where sign_dir = +1 for 'maximize' and -1 for 'minimize'.
        #   * EMA baseline: b <- alpha*b + (1-alpha)*R. Advantage A = R - b.
        #   * REINFORCE surrogate added to the training loss:
        #         L_struct = -A.detach() * log_prob(W)
        #     so gradient on order_logits / edge_logits comes from the score
        #     function, not from a biased reparameterized surrogate.
        #   * Dual ascent on lam_nll uses the STANDARD sign:
        #         lam_nll <- clamp(lam_nll + lr * (nll - target - slack), 0, cap)
        #     because the reward is scaled directly by lam_nll, so growing it
        #     when nll is too high is the correct constraint-tightening move.
        #     (This is opposite the sign convention used by _update_dual_lambda
        #     above, which scales the OBJECTIVE side of the Lagrangian.)
        self.struct_grad = hyperparams.get('struct-grad', 'reparam')
        if self.struct_grad not in {'reparam', 'reinforce'}:
            raise ValueError("struct-grad must be 'reparam' or 'reinforce'.")
        self.reinforce_num_samples = int(hyperparams.get('reinforce-num-samples', 1))
        if self.reinforce_num_samples < 1:
            raise ValueError("reinforce-num-samples must be >= 1.")
        self.reinforce_baseline_alpha = float(hyperparams.get('reinforce-baseline-alpha', 0.9))
        self.reinforce_nll_dual_init = float(hyperparams.get('reinforce-nll-dual-init', 0.0))
        self.reinforce_nll_dual_lr = float(hyperparams.get('reinforce-nll-dual-lr', 0.05))
        self.reinforce_nll_dual_cap = float(hyperparams.get('reinforce-nll-dual-cap', 10.0))
        self.reinforce_nll_dual_floor = float(hyperparams.get('reinforce-nll-dual-floor', 0.0))
        self.reinforce_collider_weight = float(hyperparams.get('reinforce-collider-weight', 0.0))
        # Pre-freeze entropy bonus on the order distribution. Applied as
        #     loss <- loss - beta(t) * H(softmax(order_logits))
        # where beta(t) = beta_init * max(0, 1 - t / anneal) for anneal > 0,
        # else beta(t) = beta_init. Acts only when struct_grad == 'reinforce',
        # order_logits is a Parameter, and the DAG is not yet frozen. Logged
        # every step as 'reinforce_order_entropy' / 'reinforce_order_entropy_weight'.
        self.order_entropy_bonus = float(hyperparams.get('order-entropy-bonus', 0.0))
        self.order_entropy_anneal_epochs = int(hyperparams.get('order-entropy-anneal-epochs', 0))
        # REINFORCE state -- populated lazily on first training step.
        self._reinforce_baseline = None  # EMA of scalar reward
        self._lam_nll_reinforce = max(float(self.reinforce_nll_dual_init),
                                      float(self.reinforce_nll_dual_floor))

        self.freeze_dag_when_stable = hyperparams.get('freeze-dag-when-stable', False)
        self.freeze_dag_min_epochs = hyperparams.get('freeze-dag-min-epochs', 20)
        self.freeze_dag_window = hyperparams.get('freeze-dag-window', 5)
        # --- New freeze criterion (replaces adjacency-drift check) ---
        # freeze_dag_adj_tol: DEPRECATED. Kept on the object for backward
        #   compatibility with old run scripts; ignored by the new logic.
        # freeze_dag_edge_confidence: minimum per-edge Bernoulli confidence
        #   (max(p, 1-p)) required across all edges (reparam) or all
        #   order-allowed edges (REINFORCE). 0.5 = fully uncertain, 1.0 = fully
        #   saturated. Default 0.9 means every edge has p<0.1 or p>0.9.
        # freeze_dag_order_confidence: REINFORCE only. Minimum
        #   Plackett-Luce mass on the MAP permutation. For N=3 the uniform
        #   distribution has P=1/6; 0.8 means the argmax order carries at
        #   least 80% of the mass over the 6 permutations.
        self.freeze_dag_adj_tol = hyperparams.get('freeze-dag-adj-tol', 1e-3)
        self.freeze_dag_edge_confidence = float(hyperparams.get('freeze-dag-edge-confidence', 0.9))
        self.freeze_dag_order_confidence = float(hyperparams.get('freeze-dag-order-confidence', 0.8))
        self.freeze_dag_penalty_threshold = hyperparams.get('freeze-dag-penalty-threshold', 1e-4)
        self.freeze_dag_max_epochs = hyperparams.get('freeze-dag-max-epochs', None)
        # Option B+: registry-based freeze selection.
        # When True, instead of committing the CURRENT MAP at freeze eligibility,
        # keep a running registry of (MAP_DAG, exact_query_prob, epoch) captured
        # at epochs where ALL freeze gates pass, and commit the one with the
        # best query value. Ties broken in favor of the more recent entry.
        self.query_for_freeze = bool(hyperparams.get('query-for-freeze', False))
        self._freeze_candidate_registry = []  # list of dicts
        # Post-freeze epoch cap: stop training at dag_frozen_epoch + N. None = no cap.
        self.post_freeze_max_epochs = hyperparams.get('post-freeze-max-epochs', None)
        # NLL feasibility gate: refuse to freeze while the current epoch's
        # train NLL exceeds nll_constraint_target + slack. Prevents the
        # REINFORCE sampler (and reparam) from locking onto a structurally
        # incapable DAG (e.g. the empty DAG) that trivially has saturated
        # edge/order confidence but can never satisfy the data-fit constraint.
        # Default None -> fall back to the pre-freeze NLL constraint slack.
        # Set to a large value (e.g. 1e6) or disable the nll target to skip.
        self.freeze_dag_nll_slack = hyperparams.get('freeze-dag-nll-slack', None)
        self.ground_truth_prob_table = ground_truth_prob_table
        self.query_bounds = self._precompute_query_bounds()
        self.best_val_sample_kl = None
        self.best_val_sample_epoch = None
        self.best_sampled_table = None
        self.best_adjacency = None
        self.best_val_exact_kl = None
        self.best_val_exact_epoch = None
        self.best_exact_table = None
        self.best_exact_total_mass = None
        self.best_val_post_freeze_exact_kl = None
        self.best_val_post_freeze_exact_epoch = None
        self.best_post_freeze_exact_table = None
        self.best_post_freeze_exact_total_mass = None
        self.best_post_freeze_exact_adjacency = None
        self.pre_freeze_adjacency = None
        self.dag_frozen = False
        self.dag_frozen_epoch = None
        self._recent_adjacencies = []
        self._recent_epoch_nlls = []  # rolling window of train_nll for NLL gate
        # History of MAP-decoded hard DAGs (per validation epoch). Used by
        # the new freeze-eligibility check, which asks "has the MAP DAG been
        # literally the same for the last `freeze_dag_window` epochs?"
        # instead of the old "has the soft adjacency drifted less than tol?"
        self._recent_map_dags = []
        self._post_freeze_optimizer_reset = False
        self._post_freeze_scheduler = None
        self._validation_events = []

        if self.is_high_dim and self.struct_grad != 'reinforce':
            raise NotImplementedError(
                "v-sizes with any entry > 1 is currently only supported under"
                " struct-grad='reinforce' (got struct-grad='{}'). The reparam"
                " path requires differentiable categorical relaxation work that"
                " has not landed yet.".format(self.struct_grad))

        self.model = PAGModel(
            num_variables=expected_n,
            v_sizes=self.v_sizes,
            graph=self.graph,
            mask_structure=hyperparams.get('mask-structure', 'learnable'),
            latent_dim=hyperparams.get('latent-dim', 8),
            embed_dim=hyperparams.get('embed-dim', 64),
            num_heads=hyperparams.get('num-heads', 4),
            num_layers=hyperparams.get('num-layers', 1),
            ffn_hidden_dim=hyperparams.get('ffn-hidden-dim', 128),
            latent_mlp_hidden_dim=hyperparams.get('latent-mlp-hidden-dim', 128),
            latent_mlp_layers=hyperparams.get('latent-mlp-layers', 2),
            head_hidden_dim=hyperparams.get('head-hidden-dim', 64),
            dag_constraint=hyperparams.get('dag-constraint', 'dagma'),
            dagma_s=hyperparams.get('dagma-s', 2.0),
            dag_constraint_normalize=hyperparams.get('dag-constraint-normalize', False),
            init_edge_logit=hyperparams.get('mask-init-logit', -0.275),
            mask_init_std=hyperparams.get('mask-init-std', 1.0),
            adjacency_normalization=hyperparams.get('adjacency-normalization', 'none'),
            gate_floor=hyperparams.get('gate-floor', 0.05),
            dropout=hyperparams.get('dropout', 0.0),
            latent_prior=hyperparams.get('latent-prior', 'normal'),
            residual=hyperparams.get('residual', True),
            edge_pair_mode=hyperparams.get('edge-pair-mode', 'independent'),
            ar_head=hyperparams.get('ar-head', False),
            parent_adj_mode=hyperparams.get('parent-adj', False),
        )
        self.initial_adjacency = self.model.get_observed_adjacency().detach().cpu().clone()

    def _resolve_nll_constraint_target(self, raw, train_data):
        """Resolve --nll-constraint-target into a float (or None for running min).

        Accepted values:
          * 'auto' -> empirical entropy of train_data + nll_constraint_target_margin
          * 'none', None -> None (running min)
          * float / numeric str -> that value
        """
        if raw is None:
            return None
        if isinstance(raw, str):
            sentinel = raw.strip().lower()
            if sentinel == 'none':
                return None
            if sentinel == 'auto':
                h = empirical_entropy(train_data)
                target = h + float(self.nll_constraint_target_margin)
                rank_zero_info(
                    "nll_constraint_target=auto: empirical_entropy={:.6f}"
                    " + margin={:.6f} -> target={:.6f}".format(
                        h, float(self.nll_constraint_target_margin), target,
                    )
                )
                return target
            return float(raw)
        return float(raw)

    def configure_optimizers(self):
        edge_logits = getattr(self.model.mask_module, 'edge_logits', None)
        # Only split into separate param groups if the user actually asked for
        # a different W LR. Otherwise a single-group AdamW preserves the
        # historical parameter ordering and is simpler to reason about.
        if self.w_only_lr is not None and edge_logits is not None:
            other_params = [
                p for n, p in self.named_parameters()
                if n != 'model.mask_module.edge_logits' and p.requires_grad
            ]
            optimizer = T.optim.AdamW(
                [
                    {'params': other_params, 'lr': self.lr},
                    {'params': [edge_logits], 'lr': self.w_only_lr},
                ],
                weight_decay=self.weight_decay,
            )
        else:
            optimizer = T.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self._post_freeze_scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=self.post_freeze_plateau_factor,
            patience=self.post_freeze_plateau_patience,
            min_lr=self.post_freeze_min_lr,
        )
        return optimizer

    def _is_w_only_step(self):
        """Return True iff the *next* optimizer step should update only W.

        Uses 1-indexed step count so N=10 fires on global_step 9, 19, 29, ...
        which is a familiar 'every 10th step' cadence.
        """
        if self.alternate_w_every_n_steps <= 0:
            return False
        return (int(self.global_step) + 1) % self.alternate_w_every_n_steps == 0

    def _zero_grads_except(self, keep_param):
        """Zero gradients of every parameter in self except `keep_param`."""
        for param in self.parameters():
            if param is keep_param:
                continue
            if param.grad is not None:
                param.grad.detach_()
                param.grad.zero_()

    def _zero_grad_of(self, param):
        if param is None:
            return
        if param.grad is not None:
            param.grad.detach_()
            param.grad.zero_()

    def _log_edge_logit_grads(self):
        """Log per-edge gradient on mask_module.edge_logits to tensorboard.

        Runs between backward and optimizer.step (i.e. BEFORE we mask grads
        for alternating), so `.grad` holds the raw accumulated gradient from
        the current batch regardless of whether this step will actually apply
        it. We log:
          * grad_edge_logit_{edge}_signed : direction of optimization pressure
          * grad_edge_logit_{edge}_abs    : magnitude (is there any signal?)
          * w_only_step                   : 1 if this step will update W, 0
                                            otherwise (lets you filter in
                                            tensorboard which steps actually
                                            moved the weight).
        """
        edge_logits = getattr(self.model.mask_module, 'edge_logits', None)
        if edge_logits is None or edge_logits.grad is None:
            return
        edge_names = [self.graph_config.edge_log_name(k)
                      for k in range(self.graph_config.num_allowed_edges)]
        grads = edge_logits.grad.detach()
        for i, name in enumerate(edge_names):
            self.log(
                'grad_edge_logit_{}_signed'.format(name),
                grads[i],
                prog_bar=False,
                on_step=True,
                on_epoch=True,
            )
            self.log(
                'grad_edge_logit_{}_abs'.format(name),
                grads[i].abs(),
                prog_bar=False,
                on_step=True,
                on_epoch=True,
            )
        # Tag whether this step's grads will actually move W (useful for
        # reading alternating runs in tensorboard).
        self.log(
            'w_only_step',
            float(self._is_w_only_step()),
            prog_bar=False,
            on_step=True,
            on_epoch=True,
        )

    def on_before_optimizer_step(self, optimizer, optimizer_idx=0):
        """Log W's raw gradient, then mask grads to implement alternating updates.

        Order matters: logging happens BEFORE masking so we see the gradient
        W would have received if joint-updated, even on theta-only steps. The
        `w_only_step` scalar tells you which steps actually applied it.

        - If alternating disabled (N<=0): log only; no masking (plain joint).
        - If this is a W-only step: zero all grads except edge_logits.
        - Else (theta-only step): zero edge_logits' grad.

        edge_logits may be frozen post-freeze (requires_grad=False) -- in that
        case masking has no effect (no grad is produced), and the optimizer
        just updates theta normally.
        """
        # 1. Log raw W gradient first (captures the "what W would see" signal).
        self._log_edge_logit_grads()

        # 2. Then mask for alternating.
        if self.alternate_w_every_n_steps <= 0:
            return
        edge_logits = getattr(self.model.mask_module, 'edge_logits', None)
        if edge_logits is None or not edge_logits.requires_grad:
            return
        if self._is_w_only_step():
            self._zero_grads_except(edge_logits)
        else:
            self._zero_grad_of(edge_logits)

    def train_dataloader(self):
        return DataLoader(
            BinaryTableDataset(self.train_data),
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
        )

    def val_dataloader(self):
        if self.val_data is None:
            return None
        return DataLoader(
            BinaryTableDataset(self.val_data),
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
        )

    def _reset_optimizer_for_post_freeze_phase(self):
        if self._post_freeze_optimizer_reset:
            return
        # `self.trainer._trainer.optimizers` is unreliable from inside
        # on_validation_epoch_end across Lightning versions -- use the
        # optimizer reference cached on our ReduceLROnPlateau scheduler,
        # which configure_optimizers set up with a direct reference.
        if self._post_freeze_scheduler is None:
            rank_zero_info(
                "post-freeze optimizer reset skipped: scheduler not configured"
            )
            return
        optimizer = self._post_freeze_scheduler.optimizer
        optimizer.state.clear()
        for param_group in optimizer.param_groups:
            param_group['lr'] = self.post_freeze_lr

        self._post_freeze_optimizer_reset = True
        rank_zero_info(
            "reset optimizer state and switched post-freeze lr to {:.6g}".format(self.post_freeze_lr)
        )

    def _step_post_freeze_scheduler(self, sampled_kl):
        if not self.dag_frozen or self._post_freeze_scheduler is None:
            return

        optimizer = self._post_freeze_scheduler.optimizer
        old_lrs = [param_group['lr'] for param_group in optimizer.param_groups]
        self._post_freeze_scheduler.step(float(sampled_kl))
        new_lrs = [param_group['lr'] for param_group in optimizer.param_groups]
        if any(abs(new_lr - old_lr) > 0.0 for old_lr, new_lr in zip(old_lrs, new_lrs)):
            rank_zero_info(
                "post-freeze plateau scheduler reduced lr from {} to {} after val_sample_kl={:.6f}".format(
                    ", ".join("{:.6g}".format(lr) for lr in old_lrs),
                    ", ".join("{:.6g}".format(lr) for lr in new_lrs),
                    float(sampled_kl),
                )
            )

    def _log_adjacency(self, stage):
        adjacency = self.model.get_observed_adjacency()
        for k, src, dst in self.graph_config.edge_position_tuples():
            self.log(
                '{}_{}'.format(stage, self.graph_config.edge_log_name(k)),
                adjacency[src, dst],
                prog_bar=False,
                on_step=False,
                on_epoch=True,
            )

    def _map_hard_dag(self):
        """MAP-decode the current structure distribution to one hard DAG.

        Returns (W_map, map_order):
          * W_map: (N, N) binary tensor on the mask_module's device, where
            N is the number of variables in the active graph.
          * map_order: length-N list of variable indices (topological order,
                       earliest first).

        Branches:
          * Already hard (frozen / fixed): return the hard adjacency as-is,
            with order derived via _build_confidence_order.
          * REINFORCE mode (struct_grad == 'reinforce' AND order_logits exists):
              order = argsort(order_logits, descending)
              W[src,dst] = 1 iff rank[src] < rank[dst] AND sigmoid(edge_logits[k]) > 0.1
            This is exactly what sample_hard_adjacency would return at zero
            sampling temperature.
          * Reparam: order = _build_confidence_order(); project soft adjacency
            to that order then threshold at 0.1. Matches the old 'what DAG
            does the soft mask actually represent' interpretation.
        """
        mod = self.model.mask_module
        n = self.graph_config.num_variables
        with T.no_grad():
            if mod._uses_hard_observed_adjacency():
                W = mod.get_raw_observed_adjacency().detach().clone()
                order = self.model._build_confidence_order()
                return W, order

            if getattr(mod, 'parent_adj_mode', False):
                # --parent-adj: the learned structure lives in
                # candidate_logits; order_logits / edge_logits are vestigial
                # (never trained), so the generic decode below would return
                # an arbitrary DAG.
                W = mod.map_hard_adjacency_parent_adj()
                order, remaining = [], set(range(n))
                while remaining:
                    ready = sorted(i for i in remaining
                                   if not any(W[j, i] > 0.5 for j in remaining))
                    if not ready:
                        raise ValueError("parent-adj MAP adjacency is not a DAG.")
                    order.extend(ready)
                    remaining.difference_update(ready)
                return W, order

            reinforce_active = (
                self.struct_grad == 'reinforce'
                and getattr(mod, 'order_logits', None) is not None
            )
            if reinforce_active:
                perm = T.argsort(mod.order_logits.detach(), descending=True).tolist()
                rank = [0] * n
                for pos, node in enumerate(perm):
                    rank[node] = pos
                # edge_probs() respects edge_pair_mode: under exclusive2
                # paired probabilities are softmax-derived, singletons are
                # plain sigmoid (same as the old code path for those).
                edge_probs = mod.edge_probs(detach=True)
                W = edge_probs.new_zeros(n, n)
                threshold = self.map_edge_threshold
                for k, src, dst in mod._EDGE_POSITIONS:
                    if rank[src] < rank[dst] and float(edge_probs[k]) > threshold:
                        W[src, dst] = 1.0
                return W, perm

            order = self.model._build_confidence_order()
            soft = mod.get_raw_observed_adjacency().detach()
            projected = mod.project_adjacency_to_order(soft, order)
            W = (projected > self.map_edge_threshold).float()
            return W, list(order)

    def _structure_confidence(self):
        """Summarize how concentrated the structure-learning distribution is.

        Returns dict with:
          map_dag          : (N, N) binary tensor (same as _map_hard_dag[0]).
          map_order        : length-N list[int].
          edge_confidence  : min_k max(p_k, 1-p_k) in [0.5, 1]. 1 = saturated.
                              In REINFORCE, only order-allowed edges are
                              considered (others are vacuously 1 since the
                              topological order rules them out). In reparam,
                              all allowed edges are considered.
          order_confidence : REINFORCE only: P(MAP permutation) under
                              Plackett-Luce, in [1/N!, 1]. None in reparam
                              mode (no distribution over orders).
        """
        mod = self.model.mask_module
        n = self.graph_config.num_variables
        num_edges = self.graph_config.num_allowed_edges
        W, order = self._map_hard_dag()
        with T.no_grad():
            if mod._uses_hard_observed_adjacency():
                return {
                    'map_dag': W, 'map_order': order,
                    'edge_confidence': 1.0, 'order_confidence': 1.0,
                }

            # edge_probs() respects edge_pair_mode. Under 'exclusive2'
            # the per-pair max(p, 1-p) confidence is identical to
            # max(p_fwd, p_rev) since p_rev = 1 - p_fwd, so the existing
            # max(p, 1-p) formula remains correct (and the two edges in a
            # pair carry the same confidence value, which is expected).
            edge_probs = mod.edge_probs(detach=True)
            per_edge_conf = [
                max(float(edge_probs[k]), 1.0 - float(edge_probs[k]))
                for k in range(num_edges)
            ]

            reinforce_active = (
                self.struct_grad == 'reinforce'
                and getattr(mod, 'order_logits', None) is not None
            )
            if reinforce_active:
                rank = [0] * n
                for pos, node in enumerate(order):
                    rank[node] = pos
                allowed = [
                    per_edge_conf[k]
                    for k, src, dst in mod._EDGE_POSITIONS
                    if rank[src] < rank[dst]
                ]
                edge_conf = min(allowed) if allowed else 1.0

                # Exact P(MAP permutation) under Plackett-Luce with scores
                # order_logits: product of softmax(remaining_scores)[chosen]
                # along the sampled positions.
                scores = mod.order_logits.detach()
                mask = T.zeros(scores.shape[0], dtype=T.bool, device=scores.device)
                logp = scores.new_zeros(())
                for node in order:
                    logits = scores.masked_fill(mask, float('-inf'))
                    log_probs = T.log_softmax(logits, dim=0)
                    logp = logp + log_probs[node]
                    mask = mask.clone()
                    mask[node] = True
                order_conf = float(T.exp(logp))

                return {
                    'map_dag': W, 'map_order': order,
                    'edge_confidence': edge_conf,
                    'order_confidence': order_conf,
                }

            edge_conf = min(per_edge_conf)
            return {
                'map_dag': W, 'map_order': order,
                'edge_confidence': edge_conf, 'order_confidence': None,
            }

    def _eval_adjacency_context(self):
        """Return a context manager that installs the right adjacency for eval.

        * REINFORCE (not already hard): installs the MAP DAG as the forward
          adjacency so every validation metric reflects what the sampler
          would converge to at zero temperature. Without this, validation
          runs under sigmoid(edge_logits) -- a soft matrix that is NOT a
          DAG in the sampler's support, and which ignores order_logits
          entirely.
        * Reparam / frozen / fixed: null context (existing behavior).
        """
        if self.struct_grad != 'reinforce':
            return contextlib.nullcontext()
        mod = self.model.mask_module
        if mod._uses_hard_observed_adjacency():
            return contextlib.nullcontext()
        W_map, _ = self._map_hard_dag()
        return mod.with_override_adjacency(W_map)

    def _can_freeze_dag(self):
        return (
            (self.freeze_dag_when_stable or self.freeze_dag_max_epochs is not None)
            and not self.dag_frozen
            and self.model.mask_structure == 'learnable'
            and getattr(self.model.mask_module, 'edge_logits', None) is not None
        )

    def _update_adjacency_history(self, adjacency):
        self._recent_adjacencies.append(adjacency.detach().cpu().clone())
        if len(self._recent_adjacencies) > self.freeze_dag_window:
            self._recent_adjacencies = self._recent_adjacencies[-self.freeze_dag_window:]

    def _update_map_dag_history(self, W_map):
        self._recent_map_dags.append(W_map.detach().cpu().clone())
        if len(self._recent_map_dags) > self.freeze_dag_window:
            self._recent_map_dags = self._recent_map_dags[-self.freeze_dag_window:]

    @staticmethod
    def _dag_fingerprint(W):
        """Hashable tuple-of-ints for a binary adjacency."""
        return tuple(int(v) for v in W.detach().cpu().flatten().tolist())

    def _maybe_record_freeze_candidate(self, map_W, map_order, dag_penalty,
                                       exact_query_prob, epoch_idx):
        """Register current MAP in the freeze candidate registry if it passes
        ALL freeze gates (same logic as _graph_is_stably_eligible). Only called
        when --query-for-freeze is enabled. Requires exact_query_prob != None.
        """
        if not self.query_for_freeze:
            return
        if exact_query_prob is None:
            return
        if not self._graph_is_stably_eligible(dag_penalty, epoch_idx):
            return
        fp = self._dag_fingerprint(map_W)
        new_entry = {
            'fingerprint': fp,
            'W': map_W.detach().cpu().clone(),
            'order': list(map_order),
            'exact_query': float(exact_query_prob),
            'epoch': int(epoch_idx),
        }
        # Dedup by fingerprint: keep only the best-query entry for each
        # distinct DAG (ties -> more recent). Prevents the registry from
        # ballooning when a stable MAP persists for many epochs.
        reverse = (self.query_direction == 'maximize')
        for existing in self._freeze_candidate_registry:
            if existing['fingerprint'] == fp:
                better = (new_entry['exact_query'] > existing['exact_query']) if reverse \
                    else (new_entry['exact_query'] < existing['exact_query'])
                if better or (new_entry['exact_query'] == existing['exact_query']):
                    existing.update(new_entry)
                return
        self._freeze_candidate_registry.append(new_entry)

    def _select_best_freeze_candidate(self):
        """Return the registry entry with the best (min/max) exact_query.
        Ties broken by most recent epoch. Returns None if registry empty.
        """
        if not self._freeze_candidate_registry:
            return None
        reverse = (self.query_direction == 'maximize')
        # Sort by (query, epoch) with query first. For maximize we want
        # descending query; for minimize ascending. Epoch descending always
        # (prefer recent on ties).
        def key(entry):
            q = entry['exact_query']
            return (-q if reverse else q, -entry['epoch'])
        return min(self._freeze_candidate_registry, key=key)

    def _map_dag_stable(self):
        """MAP DAG has been literally the same across the freeze window.

        Replaces the old soft-matrix drift check, which could fire on a
        distribution that had stopped moving but never concentrated on any
        single DAG (e.g. all edges around 0.5). The MAP-equality check is
        discrete: it demands the same argmax-decoded DAG for N epochs in a
        row.
        """
        if len(self._recent_map_dags) < self.freeze_dag_window:
            return False
        ref = self._recent_map_dags[0]
        for W in self._recent_map_dags[1:]:
            if not T.equal(ref, W):
                return False
        return True

    def _adjacency_is_stable(self):
        """Legacy soft-matrix drift check. Retained for debugging but no
        longer gates freezing; the new gate is _map_dag_stable() + the
        confidence floors. Called only from tests / introspection.
        """
        if len(self._recent_adjacencies) < self.freeze_dag_window:
            return False
        max_diff = 0.0
        for idx in range(1, len(self._recent_adjacencies)):
            diff = (self._recent_adjacencies[idx] - self._recent_adjacencies[idx - 1]).abs().max().item()
            max_diff = max(max_diff, diff)
        return max_diff <= self.freeze_dag_adj_tol

    def _freeze_nll_slack_value(self):
        """Resolve the slack used by the NLL feasibility gate.

        Falls back to the POST-freeze constraint slack when no explicit
        freeze-specific slack was provided. Rationale: freezing commits to a
        DAG that the post-freeze phase then has to satisfy at
        post_freeze_nll_constraint_slack. If the model's NLL is only within
        pre-freeze slack (looser) at freeze time, committing is premature --
        the post-freeze phase would immediately start violating its tighter
        constraint and burn dual ascent trying to recover. Using the tighter
        slack here prevents that.
        """
        if self.freeze_dag_nll_slack is not None:
            return float(self.freeze_dag_nll_slack)
        return float(self.post_freeze_nll_constraint_slack)

    def _update_epoch_nll_history(self, nll_value):
        """Record this epoch's train NLL for the feasibility-window gate."""
        if nll_value is None:
            return
        self._recent_epoch_nlls.append(float(nll_value))
        if len(self._recent_epoch_nlls) > self.freeze_dag_window:
            self._recent_epoch_nlls = self._recent_epoch_nlls[-self.freeze_dag_window:]

    def _nll_feasibility_ok(self):
        """Is the model's NLL close enough to the target to freeze?

        Requires the ENTIRE rolling window of epoch NLLs (freeze_dag_window
        long) to satisfy nll <= target + slack. Single-epoch dips don't
        qualify -- the empty-DAG NLL estimator has per-epoch noise and can
        transiently dip below the ceiling even when its true floor is above.

        Gate returns True when any of:
          * No NLL target configured -> gate is a no-op.
          * Fewer than window epochs logged yet -> don't block the initial
            warmup; other gates (min_epochs, MAP stability) still guard.
          * max(window) <= target + slack.

        Returns (ok: bool, detail: (nll_now, ceiling) | None).
        """
        target = self._nll_constraint_target_value()
        if target is None:
            return True, None
        # Prefer most-recent epoch value for the diagnostic; fall back to
        # live callback_metrics if the history hasn't been populated yet
        # this validation step.
        nll_now = None
        if self._recent_epoch_nlls:
            nll_now = self._recent_epoch_nlls[-1]
        else:
            nll_now = self._read_epoch_nll()
        if nll_now is None:
            return True, None
        slack = self._freeze_nll_slack_value()
        ceiling = target + slack

        # Need a full window of nlls to decide.
        if len(self._recent_epoch_nlls) < self.freeze_dag_window:
            return True, (nll_now, ceiling)
        worst = max(self._recent_epoch_nlls)
        return (worst <= ceiling), (nll_now, ceiling)

    def _graph_is_stably_eligible(self, dag_penalty, epoch_idx):
        """New freeze-eligibility logic (replaces adjacency-drift check).

        Gates (ALL must pass):
          1. Min epochs: epoch >= freeze_dag_min_epochs.
          2. MAP stability: the MAP DAG has been identical across the last
             freeze_dag_window epochs.
          3. Edge confidence: every edge (reparam) or every order-allowed
             edge (REINFORCE) has Bernoulli confidence max(p,1-p) >=
             freeze_dag_edge_confidence.
          4. Order confidence (REINFORCE only): P(MAP permutation under
             Plackett-Luce) >= freeze_dag_order_confidence.
          5. DAG penalty (reparam only, REINFORCE skipped): soft dag_penalty
             at or below freeze_dag_penalty_threshold. Skipped for REINFORCE
             because samples are DAGs by construction and the soft mask
             doesn't represent what will actually be used post-freeze.
          6. NLL feasibility: current train NLL <= nll_target + slack. Blocks
             freezing to structurally incapable DAGs (e.g. empty DAG) that
             trivially satisfy the confidence gates but cannot fit the data.
        """
        if epoch_idx + 1 < self.freeze_dag_min_epochs:
            return False
        if not self._map_dag_stable():
            return False

        conf = self._structure_confidence()
        if conf['edge_confidence'] < self.freeze_dag_edge_confidence:
            return False
        if conf['order_confidence'] is not None:
            if conf['order_confidence'] < self.freeze_dag_order_confidence:
                return False

        # Reparam-only: soft adjacency must actually approximate a DAG.
        if self.struct_grad != 'reinforce':
            if float(dag_penalty.detach().cpu()) > self.freeze_dag_penalty_threshold:
                return False

        # NLL feasibility (both modes): the committed DAG must be able to
        # explain the data to within slack of the target. Without this,
        # stable-and-confident-but-empty DAGs freeze successfully and then
        # sit forever above the NLL floor.
        ok, _ = self._nll_feasibility_ok()
        if not ok:
            return False
        return True

    def _maybe_freeze_dag(self, adjacency, dag_penalty, epoch_idx=None, history_already_updated=False):
        if not self._can_freeze_dag():
            return

        if epoch_idx is None:
            epoch_idx = int(self.current_epoch)
        if not history_already_updated:
            self._update_adjacency_history(adjacency)

        hit_deadline = (
            self.freeze_dag_max_epochs is not None
            and epoch_idx + 1 >= self.freeze_dag_max_epochs
        )
        naturally_eligible = self._graph_is_stably_eligible(dag_penalty, epoch_idx)

        if not naturally_eligible and not hit_deadline:
            # Diagnostic: surface the NLL gate when every other gate has
            # passed but NLL feasibility is the one blocker. This is the
            # common "empty DAG is stable and confident" trap.
            feasible, feas_detail = self._nll_feasibility_ok()
            if (not feasible
                    and feas_detail is not None
                    and self._map_dag_stable()
                    and epoch_idx + 1 >= self.freeze_dag_min_epochs):
                conf_now = self._structure_confidence()
                edge_ok = conf_now['edge_confidence'] >= self.freeze_dag_edge_confidence
                order_ok = (conf_now['order_confidence'] is None
                            or conf_now['order_confidence']
                            >= self.freeze_dag_order_confidence)
                if edge_ok and order_ok:
                    nll_now_diag, nll_ceiling_diag = feas_detail
                    self._validation_events.append(
                        "freeze_blocked_by_nll: epoch={} nll={:.4f} > target+slack={:.4f}"
                        " (MAP stable & confidence gates pass; waiting for NLL"
                        " to come down before committing)".format(
                            epoch_idx, nll_now_diag, nll_ceiling_diag,
                        )
                    )
            return

        self.pre_freeze_adjacency = adjacency.detach().cpu().clone()

        # Snapshot confidence BEFORE committing the MAP DAG -- once we freeze,
        # _structure_confidence trivially returns 1.0 (hard adjacency), which
        # drops the pre-freeze signal from the freeze_event log line.
        pre_freeze_conf = self._structure_confidence()

        # Commit to the MAP-decoded DAG (what the learned distribution was
        # converging to). For REINFORCE we freeze to the hard binary DAG
        # directly, bypassing the soft projection that freeze_to_order uses
        # -- the MAP decode already selected the argmax edges.
        #
        # Option B+ (--query-for-freeze): override the current MAP with the
        # best-query entry seen in the registry. Registry entries only exist
        # for epochs where ALL freeze gates passed at capture time, so we have
        # historical evidence the candidate was once a confident, NLL-feasible
        # MAP of the sampler. If the registry is empty (common when freeze is
        # forced by deadline with no natural eligibility ever hit), fall back
        # to the current MAP.
        W_map, freeze_order = self._map_hard_dag()
        candidate_source = "current_map"
        if self.query_for_freeze:
            best = self._select_best_freeze_candidate()
            if best is not None:
                W_map = best['W'].to(self.device)
                freeze_order = list(best['order'])
                candidate_source = (
                    "registry(query={:.6f}, epoch={})"
                    .format(best['exact_query'], best['epoch'])
                )
            else:
                candidate_source = "registry_empty->current_map"
        self._validation_events.append(
            "freeze_commit_source: {}".format(candidate_source)
        )
        if self.struct_grad == 'reinforce':
            self.model.mask_module.freeze_to_hard_adjacency(W_map)
        else:
            self.model.mask_module.freeze_to_order(freeze_order)
        self.model.mask_module.edge_logits.requires_grad_(False)
        # REINFORCE also has order_logits -- freeze it too so post-freeze
        # gradient can't drift the sampling distribution (moot since
        # sample_hard_adjacency short-circuits under hard adjacency, but
        # keeping it frozen is cleaner and matches edge_logits).
        order_logits = getattr(self.model.mask_module, 'order_logits', None)
        if order_logits is not None:
            order_logits.requires_grad_(False)
        self.dag_frozen = True
        self.dag_frozen_epoch = int(epoch_idx)
        # Post-freeze state reset:
        # * Phased A1: structure is committed; _build_query_term falls back
        #   to 'all' routing so query gradient traverses the CPD basin.
        # * Reset the running NLL target -- projecting to the hard DAG is a
        #   discontinuity; the post-freeze NLL distribution starts fresh.
        # * Reset the EMA used by per-batch dual.
        # * Reset _query_lam to the post-freeze starting value:
        #     post-freeze in dual mode -> post_freeze_dual_init
        #     post-freeze in schedule mode -> 0 (schedule reads from _current_lambda_query)
        self._nll_target_running = None
        self._nll_ema = None
        self._recent_epoch_nlls = []
        if self.post_freeze_lam_mode == 'dual':
            self._query_lam = max(float(self.post_freeze_dual_init),
                                  float(self.query_lam_floor))
        else:
            self._query_lam = 0.0
        self._reset_optimizer_for_post_freeze_phase()

        conf = pre_freeze_conf
        if hit_deadline and not naturally_eligible:
            reason = (
                "hit freeze-dag-max-epochs={} deadline"
                " (edge_conf={:.3f} order_conf={} dag_penalty={:.6f})".format(
                    self.freeze_dag_max_epochs,
                    conf['edge_confidence'],
                    ('n/a' if conf['order_confidence'] is None
                     else "{:.3f}".format(conf['order_confidence'])),
                    float(dag_penalty.detach().cpu()),
                )
            )
        else:
            reason = (
                "MAP DAG stable across {} epochs and confidence gate passed"
                " (edge_conf={:.3f}>={:.3f}, order_conf={}, dag_penalty={:.6f})".format(
                    self.freeze_dag_window,
                    conf['edge_confidence'], self.freeze_dag_edge_confidence,
                    ('n/a' if conf['order_confidence'] is None
                     else "{:.3f}>={:.3f}".format(
                         conf['order_confidence'], self.freeze_dag_order_confidence)),
                    float(dag_penalty.detach().cpu()),
                )
            )
        self._validation_events.append(
            "freeze_event: dag frozen at epoch={} with order={} because {}".format(
                self.dag_frozen_epoch,
                ", ".join(self.variable_names[idx] for idx in freeze_order),
                reason,
            )
        )

    def _print_validation_summary(
        self,
        epoch_idx,
        adjacency,
        sampled_table,
        sampled_kl,
        exact_table=None,
        exact_kl=None,
        exact_cross_entropy=None,
        exact_total_mass=None,
        exact_query_prob=None,
        sampled_query_prob=None,
        sampled_bounds=None,
        exact_bounds=None,
        val_query_loss=None,
    ):
        update_order = self.model._build_confidence_order()
        order_names = [self.variable_names[idx] for idx in update_order]
        lines = [
            "=== validation epoch {} summary ===".format(int(epoch_idx)),
            "dag_frozen={} dag_frozen_epoch={}".format(
                bool(self.dag_frozen),
                self.dag_frozen_epoch,
            ),
            "sampling_order={}".format(", ".join(order_names)),
        ]
        # Print the MAP-decoded topological order explicitly. The adjacency
        # shown below is decoded under this order, not `sampling_order`
        # (which is _build_confidence_order, a reparam-branch heuristic from
        # soft dependency scores -- not what the REINFORCE sampler actually
        # commits to). They often differ in REINFORCE mode.
        try:
            _, map_order = self._map_hard_dag()
            map_order_names = [self.variable_names[idx] for idx in map_order]
            lines.append("map_order={} (topo order used to decode adjacency)".format(
                ", ".join(map_order_names)))
        except Exception:
            pass
        lines.append("adjacency:\n{}".format(adjacency))
        # Print raw sampling params so we can diagnose why the sampler is
        # pushing edges toward 0 (empty DAG) or toward 1 (wrong edges). The
        # MAP decode is the argmax of these; seeing the full logits + their
        # sigmoids + (for REINFORCE) the Plackett-Luce marginals explains
        # why the decoded DAG is what it is.
        mm = getattr(self.model, 'mask_module', None)
        edge_logits = getattr(mm, 'edge_logits', None) if mm is not None else None
        if edge_logits is not None:
            # Edge names come from the active GraphConfig so this works for
            # any registered graph (chain has 4, backdoor has 6, etc.).
            edge_names = tuple(
                self.graph_config.edge_label(k)
                for k in range(self.graph_config.num_allowed_edges)
            )
            el = edge_logits.detach().cpu().tolist()
            probs = T.sigmoid(edge_logits.detach().cpu()).tolist()
            lines.append(
                "edge_logits: " + "  ".join(
                    "{}={:+.3f}(p={:.3f})".format(n, l, p)
                    for n, l, p in zip(edge_names, el, probs)
                )
            )
        order_logits = getattr(mm, 'order_logits', None) if mm is not None else None
        if order_logits is not None:
            ol = order_logits.detach().cpu().tolist()
            order_sm = T.softmax(order_logits.detach().cpu(), dim=0).tolist()
            lines.append(
                "order_logits: " + "  ".join(
                    "{}={:+.3f}(p={:.3f})".format(n, l, p)
                    for n, l, p in zip(self.variable_names, ol, order_sm)
                )
            )
        # NLL-constraint diagnostics. The freeze NLL feasibility gate and the
        # NLL dual both pivot on (train_nll vs target + slack); print them so
        # it is obvious per-epoch whether we are above or below the ceiling
        # and how much headroom the feasibility gate still has.
        try:
            nll_target_val = self._nll_constraint_target_value()
        except Exception:
            nll_target_val = None
        nll_now = None
        try:
            if self._recent_epoch_nlls:
                nll_now = float(self._recent_epoch_nlls[-1])
            else:
                nll_now = self._read_epoch_nll()
        except Exception:
            nll_now = None
        if (nll_now is not None) or (nll_target_val is not None):
            parts = []
            if nll_now is not None:
                parts.append("train_nll={:.4f}".format(float(nll_now)))
            if nll_target_val is not None:
                parts.append("target={:.4f}".format(float(nll_target_val)))
                slack = self._freeze_nll_slack_value()
                ceiling = float(nll_target_val) + float(slack)
                parts.append("freeze_ceiling={:.4f}(slack={:.3f})".format(
                    ceiling, float(slack)))
                if nll_now is not None:
                    parts.append("violation={:+.4f}".format(
                        float(nll_now) - ceiling))
            if self._recent_epoch_nlls:
                parts.append("window_worst={:.4f}(n={})".format(
                    float(max(self._recent_epoch_nlls)),
                    len(self._recent_epoch_nlls)))
            try:
                feasible, _ = self._nll_feasibility_ok()
                parts.append("freeze_nll_feasible={}".format(bool(feasible)))
            except Exception:
                pass
            lines.append("nll: " + "  ".join(parts))
        if self._validation_events:
            lines.extend(self._validation_events)
        lines.append("sampled_kl={:.6f}".format(float(sampled_kl)))
        if exact_kl is not None:
            lines.append(
                "exact_kl={:.6f} exact_cross_entropy={:.6f} exact_total_mass={:.6f}".format(
                    float(exact_kl),
                    float(exact_cross_entropy),
                    float(exact_total_mass),
                )
            )
        has_query = any(v is not None for v in [
            exact_query_prob, sampled_query_prob, sampled_bounds, exact_bounds])
        if has_query:
            parts = []
            if sampled_query_prob is not None:
                parts.append("sampled={:.6f}".format(sampled_query_prob))
            if exact_query_prob is not None:
                parts.append("exact={:.6f}".format(exact_query_prob))
            bk = 'upper' if self.query_direction == 'maximize' else 'lower'
            bk_from = bk + '_from'
            blabel = 'max' if bk == 'upper' else 'min'
            if sampled_bounds is not None:
                parts.append("sampled_table_{}={:.6f}(={})".format(
                    blabel, sampled_bounds[bk], sampled_bounds[bk_from]))
            if exact_bounds is not None:
                parts.append("exact_table_{}={:.6f}(={})".format(
                    blabel, exact_bounds[bk], exact_bounds[bk_from]))
            if self.query_bounds is not None:
                parts.append("gt_min={:.6f}(={})".format(
                    self.query_bounds['lower'], self.query_bounds['lower_from']))
                parts.append("gt_max={:.6f}(={})".format(
                    self.query_bounds['upper'], self.query_bounds['upper_from']))
            if val_query_loss is not None:
                parts.append("query_loss={:.6f}".format(val_query_loss))
            lines.append("query_prob: {}".format("  ".join(parts)))
            # Candidate probabilities for the bound. The bound is the
            # min/max over these; printing all three (or two for chain)
            # makes it obvious which candidate is currently tight and
            # how much slack the others provide. We emit the same triple
            # from three sources -- the ground-truth joint (population
            # truth via metadata or 1M-MC), and the model's own exact /
            # sampled joints -- so the gap between them is visible.
            def _fmt_candidates(bounds_dict):
                if bounds_dict is None:
                    return ''
                cand_parts = []
                p_marg = bounds_dict.get('p_marginal')
                p_cond = bounds_dict.get('p_conditional')
                p_adj = bounds_dict.get('p_adjusted')
                if p_marg is not None:
                    cand_parts.append("P(Y)={:.6f}".format(float(p_marg)))
                if p_cond is not None:
                    cand_parts.append("P(Y|X)={:.6f}".format(float(p_cond)))
                if p_adj is not None:
                    cand_parts.append("P_adjusted={:.6f}".format(float(p_adj)))
                # Multi-adjustment graphs (square, four_clique) expose one
                # adjusted estimate per entry under p_adjusted_by_var; the
                # key is the variable name for single-var adjustments
                # ('Z'/'W') or the underscored joint key for joint
                # adjustments ('Z_W'). Print them in declaration order so
                # the per-epoch log makes the candidate spread obvious.
                by_var = bounds_dict.get('p_adjusted_by_var') or {}
                for k, v in by_var.items():
                    if v is None:
                        continue
                    cand_parts.append("P_adj[{}]={:.6f}".format(k, float(v)))
                return "  ".join(cand_parts)

            gt_line = _fmt_candidates(self.query_bounds)
            if gt_line:
                lines.append("gt_candidates:           {}".format(gt_line))
            exact_line = _fmt_candidates(exact_bounds)
            if exact_line:
                lines.append("model_exact_candidates:  {}".format(exact_line))
            sampled_line = _fmt_candidates(sampled_bounds)
            if sampled_line:
                lines.append("model_sampled_candidates:{}".format(
                    " " + sampled_line))
        if self.print_prob_table_every and (epoch_idx % self.print_prob_table_every == 0):
            lines.append("true probability table:\n{}".format(self.ground_truth_prob_table.to_string(index=False)))
            lines.append("sampled probability table:\n{}".format(sampled_table.to_string(index=False)))
            if exact_table is not None:
                lines.append("exact normalized probability table:\n{}".format(exact_table.to_string(index=False)))
        rank_zero_info("\n".join(lines))
        self._validation_events.clear()

    def _exact_probability_table(self):
        assignments, probs, _, total_mass = self.model.normalized_state_distribution(
            mc_samples=self.validation_exact_mc_samples,
            device=self.device,
        )
        table = pd.DataFrame(
            assignments.detach().cpu().numpy().astype(int),
            columns=[str(col) for col in self.variable_names],
        )
        table['P(V)'] = probs.detach().cpu().numpy()
        return table, float(total_mass.detach().cpu())

    @staticmethod
    def _probability_table_cross_entropy(truth_table, model_table, eps=1e-7):
        cols = list(truth_table.columns[:-1])
        joined = truth_table.merge(model_table, how='left', on=cols, suffixes=['_t', '_m']).fillna(eps)
        p_t = joined['P(V)_t'].to_numpy()
        p_m = joined['P(V)_m'].clip(lower=eps).to_numpy()
        return float(-(p_t * np.log(p_m)).sum())

    def _precompute_query_bounds(self):
        if self.query_do_values is None or self.query_target_values is None:
            return None
        # Caller-supplied override (e.g. precomputed bounds shipped with
        # paper_bound datasets) wins over recomputing from a finite-sample
        # joint, since the override is the canonical population-level truth
        # for that DGP.
        if self._ground_truth_query_bounds_override is not None:
            bounds = dict(self._ground_truth_query_bounds_override)
            cand_parts = []
            for key, label in (('p_marginal', 'p_marginal'),
                               ('p_conditional', 'p_conditional'),
                               ('p_adjusted', 'p_adjusted')):
                val = bounds.get(key)
                if val is not None:
                    cand_parts.append("{}={:.6f}".format(label, float(val)))
            for k, v in (bounds.get('p_adjusted_by_var') or {}).items():
                if v is None:
                    continue
                cand_parts.append("p_adjusted[{}]={:.6f}".format(k, float(v)))
            cand_line = ("  " + "  ".join(cand_parts) + "\n") if cand_parts else ""
            rank_zero_info(
                "Query bounds from metadata override:\n"
                "{cand}"
                "  lower={lower:.6f} (= {lower_from})\n"
                "  upper={upper:.6f} (= {upper_from})".format(cand=cand_line, **bounds)
            )
            return bounds
        if self.ground_truth_prob_table is None:
            return None
        do_names = {self.variable_names[idx]: val for idx, val in self.query_do_values.items()}
        q_names = {self.variable_names[idx]: val for idx, val in self.query_target_values.items()}
        bounds = compute_query_bounds(
            self.ground_truth_prob_table,
            do_vars=do_names,
            query_vars=q_names,
            variable_names=self.variable_names,
            graph=self.graph,
        )
        # Format depends on whether the active graph has a backdoor adjustment
        # candidate or not. Print the universal fields, then any graph-specific
        # candidate probabilities (currently just p_adjusted).
        msg_lines = [
            "Query bounds from data:",
            "  p_marginal={p_marginal:.6f}  p_conditional={p_conditional:.6f}".format(**bounds),
        ]
        if 'p_adjusted' in bounds and bounds['p_adjusted'] is not None:
            msg_lines.append("  p_adjusted={:.6f}".format(bounds['p_adjusted']))
        for k, v in (bounds.get('p_adjusted_by_var') or {}).items():
            if v is not None:
                msg_lines.append("  p_adjusted[{}]={:.6f}".format(k, float(v)))
        msg_lines.append(
            "  lower={lower:.6f} (= {lower_from})\n"
            "  upper={upper:.6f} (= {upper_from})".format(**bounds)
        )
        rank_zero_info("\n".join(msg_lines))
        return bounds

    @T.no_grad()
    def _eval_model_query_prob(self):
        if self.query_do_values is None or self.query_target_values is None:
            return None
        mc = self.query_mc_samples if self.query_mc_samples else self.validation_exact_mc_samples
        log_p = self.model.compute_query_log_prob(
            do_values=self.query_do_values,
            query_values=self.query_target_values,
            mc_samples=mc,
            device=self.device,
            mode=self.query_loss_mode,
            sampled_n=self.query_sampled_n,
            enum_cap=self.query_enum_cap,
            is_samples=self.query_is_samples,
        )
        return float(T.exp(log_p).cpu())

    def _compute_query_bounds_from_table(self, prob_table):
        if self.query_do_values is None or self.query_target_values is None:
            return None
        do_names = {self.variable_names[idx]: val for idx, val in self.query_do_values.items()}
        q_names = {self.variable_names[idx]: val for idx, val in self.query_target_values.items()}
        return compute_query_bounds(prob_table, do_names, q_names, self.variable_names,
                                    graph=self.graph)

    @T.no_grad()
    def _sample_interventional_query_prob(self):
        """Estimate P(query | do(...)) by interventional ancestral sampling."""
        if self.query_do_values is None or self.query_target_values is None:
            return None
        samples = self.model.sample_interventional(
            sample_count=self.validation_sample_count,
            do_values=self.query_do_values,
            device=self.device,
        )
        match = T.ones(samples.shape[0], dtype=T.bool, device=samples.device)
        for idx, val in self.query_target_values.items():
            # Variable index -> column offset: they differ as soon as a
            # high-dim variable precedes the target (e.g. genes: I_1 before R).
            col = self.model.var_slices[idx].start
            match = match & (samples[:, col] == val)
        return float(match.float().mean().cpu())

    @staticmethod
    def _log_linear_decay(lam_max, lam_min, decay_epochs, epochs_in_phase):
        """Return lambda value at `epochs_in_phase` of a log-linear decay
        from lam_max -> lam_min over `decay_epochs` epochs."""
        if lam_max <= 0:
            return 0.0
        lam_min = max(lam_min, 0.0)
        decay_epochs = max(int(decay_epochs), 1)
        epochs_in_phase = max(int(epochs_in_phase), 0)
        ratio = min(epochs_in_phase, decay_epochs) / decay_epochs
        log_max = float(np.log(max(lam_max, 1e-12)))
        log_min = float(np.log(max(lam_min, 1e-12)))
        return float(np.exp(log_max - ratio * (log_max - log_min)))

    def _current_lambda_query(self):
        """Current weight on the query loss term.

        Branches on phase (pre/post freeze) and mode (dual/schedule):
          * dual:     returns self._query_lam, updated by _update_dual_lambda.
          * schedule: log-linear decay from init -> min over decay_epochs,
                      with the decay clock measured from epoch 0 (pre-freeze)
                      or dag_frozen_epoch (post-freeze).
        """
        if not self.dag_frozen:
            if self.pre_freeze_lam_mode == 'dual':
                return float(self._query_lam)
            return self._log_linear_decay(
                self.pre_freeze_query_lam_init,
                self.pre_freeze_query_lam_min,
                self.pre_freeze_query_lam_decay_epochs,
                int(self.current_epoch),
            )
        # post-freeze
        if self.post_freeze_lam_mode == 'dual':
            return float(self._query_lam)
        return self._log_linear_decay(
            self.post_freeze_query_lam_init,
            self.post_freeze_query_lam_min,
            self.post_freeze_query_lam_decay_epochs,
            int(self.current_epoch) - int(self.dag_frozen_epoch or 0),
        )

    def _query_signal_configured(self):
        return self.query_do_values is not None and self.query_target_values is not None

    def _compute_query_log_prob_signed(self):
        """Return sign * log P(query | do(...)) with full autograd graph.

        Sign is +1 for 'minimize' and -1 for 'maximize', so a gradient-descent
        step on this scalar *reduces* the query probability under 'minimize'
        and *increases* it under 'maximize'.
        """
        mc = self.query_mc_samples if self.query_mc_samples else self.mc_sample_size
        log_query_prob = self.model.compute_query_log_prob(
            do_values=self.query_do_values,
            query_values=self.query_target_values,
            mc_samples=mc,
            device=self.device,
            mode=self.query_loss_mode,
            sampled_n=self.query_sampled_n,
            enum_cap=self.query_enum_cap,
            is_samples=self.query_is_samples,
        )
        sign = -1.0 if self.query_direction == 'maximize' else 1.0
        return sign * log_query_prob

    def _compute_query_loss(self):
        """Scalar (sign * log P(query|do(...))) for validation logging.

        Training uses _build_query_term, which routes the gradient based on
        query_grad_route. This helper only returns the scalar value (no
        gradient routing) and is intended for read-only contexts.
        """
        if not self._query_signal_configured():
            return T.zeros((), device=self.device)
        # Skip the (expensive) enumeration if the current coefficient is zero.
        if self._current_lambda_query() == 0.0:
            return T.zeros((), device=self.device)
        return self._compute_query_log_prob_signed()

    def _compute_query_monitor_loss(self):
        """Read-only query monitor independent of lambda-query gating.

        Validation summaries should still show the signed query log-prob in
        REINFORCE runs, where query pressure comes through the reward rather
        than through lambda_query * query_term. Unlike _compute_query_loss(),
        this helper does not zero the value when lambda_query is 0.
        """
        if not self._query_signal_configured():
            return T.zeros((), device=self.device)
        return self._compute_query_log_prob_signed()

    def _edge_logits_param(self):
        """Return edge_logits if it is a trainable parameter, else None."""
        edge_logits = getattr(self.model.mask_module, 'edge_logits', None)
        if edge_logits is None:
            return None
        if not edge_logits.requires_grad:
            return None
        return edge_logits

    def _build_query_term(self, stage, lambda_query):
        """Compute (loss_term_for_backward, scalar_for_logging) for the query.

        A1 is *phased* on top of this routing choice:

        * Pre-freeze ('edge-logits-only'): gradient is applied only to
          mask_module.edge_logits via a surrogate
              loss_term = (edge_logits * g.detach()).sum()
          where g = d(query_scalar)/d(edge_logits). This biases structure
          selection without letting query corrupt CPDs -- the regime where
          picking the wrong MEC member is most costly.
        * Post-freeze ('edge-logits-only' but edge_logits is frozen): A1
          automatically falls back to 'all' routing. Structure is committed;
          the query channel is intentionally re-opened so it can traverse
          the NLL-flat basin of CPD settings and reach the true model-class
          bound. A2 keeps NLL within target + slack during this phase.
        * 'all' routing: gradient flows everywhere regardless of phase.

        Validation runs under torch.no_grad; we return zero for the backward
        term and the raw scalar for logging.
        """
        zero = T.zeros((), device=self.device)
        if not self._query_signal_configured() or lambda_query == 0.0:
            return zero, zero

        is_train = stage == 'train'

        if not is_train:
            # Validation: compute scalar for logging only.
            with T.no_grad():
                scalar = self._compute_query_log_prob_signed()
            return zero, scalar

        use_edge_only = (
            self.query_grad_route == 'edge-logits-only'
            and self._edge_logits_param() is not None
        )

        if use_edge_only:
            edge_logits = self._edge_logits_param()
            scalar = self._compute_query_log_prob_signed()
            (edge_grad,) = T.autograd.grad(
                scalar, edge_logits,
                retain_graph=False, create_graph=False, allow_unused=False,
            )
            surrogate = (edge_logits * edge_grad.detach()).sum()
            return surrogate, scalar.detach()

        scalar = self._compute_query_log_prob_signed()
        return scalar, scalar

    def _nll_constraint_target_value(self):
        """Return the float NLL target currently in use (for both dual paths).

        Mirrors the logic in _update_dual_lambda: if nll-constraint-target is
        'auto' or a fixed float, that's the target; otherwise fall back to
        the running min (_nll_target_running). Returns None if we have no
        reference yet -- callers must treat this as 'no constraint active'.
        """
        if self.nll_constraint_target is not None:
            return float(self.nll_constraint_target)
        if self._nll_target_running is not None:
            return float(self._nll_target_running)
        return None

    def _update_reinforce_nll_dual(self, nll_value):
        """Standard-sign dual ascent for the REINFORCE NLL constraint.

        Unlike _update_dual_lambda (which scales the objective, so grows when
        constraint has slack and shrinks when violated), here lam_nll scales
        the penalty term inside the REINFORCE reward:
            R = ... - lam_nll * max(0, nll - target - slack)
        so the standard Lagrangian rule applies: violation (nll too high) ->
        grow lam_nll to tighten the constraint. Slack available -> shrink.

        Per-batch update, mirrors the existing per-batch dual cadence for the
        reparameterized path.
        """
        target = self._nll_constraint_target_value()
        if target is None:
            return
        slack = self._current_phase_nll_slack()
        violation = nll_value - (target + slack)
        old = self._lam_nll_reinforce
        new = old + self.reinforce_nll_dual_lr * violation
        new = float(max(self.reinforce_nll_dual_floor,
                        min(self.reinforce_nll_dual_cap, new)))
        self._lam_nll_reinforce = new

    def _collider_indicator(self, adjacency):
        """Hard-DAG mirror of :meth:`MaskModule.collider_penalty`.

        Counts collider violations under the sampled binary ``adjacency``:
          * ``+ adj[p1, mid] * adj[p2, mid]`` per forbidden triple
            (1 if the forbidden collider is realized).
          * ``+ (1 - adj[p1, mid] * adj[p2, mid])`` per required triple
            (1 if the required collider is missing).

        Returns a detached scalar tensor on ``adjacency``'s device. Graphs
        that declare no patterns (e.g. backdoor / four_clique) always
        return 0, so the ``reinforce_collider_weight`` term drops out.
        """
        forbidden = self.graph_config.collider_index_patterns()
        required = self.graph_config.required_collider_index_patterns()
        if not forbidden and not required:
            return adjacency.new_zeros(()).detach()
        total = adjacency.new_zeros(())
        for p1, mid, p2 in forbidden:
            total = total + adjacency[p1, mid] * adjacency[p2, mid]
        for p1, mid, p2 in required:
            total = total + (1.0 - adjacency[p1, mid] * adjacency[p2, mid])
        return total.detach()

    def _shared_step_reinforce(self, batch, stage):
        """REINFORCE branch of _shared_step.

        Flow:
          1. Compute soft-adjacency regularizers (dag_penalty / l1 /
             soft-collider) BEFORE sampling -- they give edge_logits a
             direct, low-variance signal independent of the score-function
             estimator. They are short-circuited to 0 when the adjacency is
             hard (post-freeze), matching the module's existing behavior.
          2. Sample one hard DAG W_hard. log_prob_W carries gradient to
             order_logits (always) and to edge_logits for sampled edges.
          3. Forward theta's NLL and log_q under W_hard via override context.
             Gradient flows to theta params (linear layers / heads / latent
             MLP) but NOT to edge_logits/order_logits -- they're detached in
             the override.
          4. Build scalar reward (all components detached):
               R = sign_dir * log_q
                   - lam_nll * max(0, nll - target - slack)
                   - lam_col * 1[collider at Y under W_hard]
             sign_dir = +1 for maximize, -1 for minimize.
          5. EMA baseline, advantage A = R - b.
          6. Total loss = nll_hard + reg + (-A * log_prob_W).

        Validation (stage != 'train') uses the soft-adjacency forward path,
        same as the reparam branch, so val metrics remain comparable.
        """
        is_train = stage == 'train'
        if not is_train:
            # Validation: forward under the MAP-decoded hard DAG so every
            # metric reflects the sampler's zero-temperature commitment.
            # (No REINFORCE surrogate during validation -- no gradient flows
            # anyway under no_grad; soft-adjacency regularizers would bias
            # the logged val_{dag,l1,collider}_penalty away from what the
            # chosen DAG actually looks like.)
            with self._eval_adjacency_context():
                return self._shared_step_reparam(batch, stage)

        # 1. Regularizers on the soft sampling distribution.
        dag_penalty = self.model.dag_penalty()
        l1_penalty = self.model.l1_penalty()
        collider_penalty_soft = self.model.collider_penalty()

        # 2. Sample hard DAG.
        W_hard, log_prob_W, perm = self.model.mask_module.sample_hard_adjacency()

        # 3. Forward under the sampled DAG.
        with self.model.mask_module.with_override_adjacency(W_hard.detach()):
            log_prob = self.model.marginal_log_prob(batch.float(), self.mc_sample_size)
            nll = -log_prob.mean()
            if self._query_signal_configured():
                mc = self.query_mc_samples if self.query_mc_samples else self.mc_sample_size
                log_query = self.model.compute_query_log_prob(
                    do_values=self.query_do_values,
                    query_values=self.query_target_values,
                    mc_samples=mc,
                    device=self.device,
                    mode=self.query_loss_mode,
                    sampled_n=self.query_sampled_n,
                    enum_cap=self.query_enum_cap,
                    is_samples=self.query_is_samples,
                )
            else:
                log_query = T.zeros((), device=self.device)

        # 4. Build reward (all detached so no grad leaks into R).
        sign_dir = 1.0 if self.query_direction == 'maximize' else -1.0
        nll_det = float(nll.detach().cpu())
        log_q_det = float(log_query.detach().cpu()) if self._query_signal_configured() else 0.0
        # Query weight comes from _current_lambda_query(), which respects
        # --pre-freeze-lam-mode / --post-freeze-lam-mode (dual or schedule).
        # Setting init == min in schedule mode gives a constant weight.
        lambda_query = float(self._current_lambda_query())
        # NLL constraint term: zero until we have a target.
        target = self._nll_constraint_target_value()
        if target is None:
            nll_excess = 0.0
        else:
            slack = self._current_phase_nll_slack()
            nll_excess = max(0.0, nll_det - target - slack)
        collider_flag = float(self._collider_indicator(W_hard).cpu())
        reward = (lambda_query * sign_dir * log_q_det
                  - self._lam_nll_reinforce * nll_excess
                  - self.reinforce_collider_weight * collider_flag)

        # 5. EMA baseline + advantage.
        alpha = self.reinforce_baseline_alpha
        if self._reinforce_baseline is None:
            self._reinforce_baseline = reward
        else:
            self._reinforce_baseline = alpha * self._reinforce_baseline + (1.0 - alpha) * reward
        advantage = reward - self._reinforce_baseline

        # 6. REINFORCE surrogate + regularizers + theta NLL.
        # l_struct = -advantage * log_prob_W (negate because we MINIMIZE loss).
        # Use a tensor advantage so it stays on the correct device.
        adv_tensor = log_prob_W.new_tensor(float(advantage))
        l_struct = -(adv_tensor * log_prob_W)

        # Use the same naming as the reparam branch for `query_term` / logging.
        # In REINFORCE, query pressure is delivered through log_prob_W, not
        # through a separate lambda_query * query_term. So the 'query_term'
        # here is purely for monitoring.
        query_loss_scalar = (sign_dir * log_query).detach() if self._query_signal_configured() else T.zeros((), device=self.device)

        # Order-entropy bonus on softmax(order_logits). Encourages the
        # topological-order sampler to keep visiting alternatives in pre-freeze;
        # decays to 0 by --order-entropy-anneal-epochs so it does not fight
        # the freeze gates. No-op when the DAG is frozen, when the bonus is
        # disabled, or when order_logits is not a learnable Parameter.
        order_logits = getattr(self.model.mask_module, 'order_logits', None)
        order_entropy_active = (
            self.order_entropy_bonus > 0.0
            and not self.dag_frozen
            and order_logits is not None
            and order_logits.requires_grad
        )
        if order_entropy_active:
            anneal = self.order_entropy_anneal_epochs
            epoch = int(self.current_epoch)
            decay = max(0.0, 1.0 - epoch / float(anneal)) if anneal > 0 else 1.0
            order_entropy_weight = float(self.order_entropy_bonus) * float(decay)
            log_probs = T.log_softmax(order_logits, dim=0)
            probs = T.softmax(order_logits, dim=0)
            order_entropy = -(probs * log_probs).sum()
            order_entropy_term = order_entropy_weight * order_entropy
        else:
            order_entropy_weight = 0.0
            order_entropy = T.zeros((), device=self.device)
            order_entropy_term = T.zeros((), device=self.device)

        loss = (nll
                + self.lambda_dag * dag_penalty
                + self.lambda_l1 * l1_penalty
                + self.lambda_collider * collider_penalty_soft
                + l_struct
                - order_entropy_term)

        # Dual ascent on lam_nll (standard sign, per-batch).
        self._update_reinforce_nll_dual(nll_det)

        # Logging.
        self.log('{}_loss'.format(stage), loss, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_mean_log_prob'.format(stage), log_prob.mean(), prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_nll'.format(stage), nll, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_dag_penalty'.format(stage), dag_penalty, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_l1_penalty'.format(stage), l1_penalty, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_collider_penalty'.format(stage), collider_penalty_soft, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_query_loss'.format(stage), query_loss_scalar, prog_bar=False, on_step=is_train, on_epoch=True)
        # REINFORCE-specific diagnostics.
        self.log('reinforce_reward', float(reward), prog_bar=False, on_step=True, on_epoch=True)
        self.log('reinforce_baseline', float(self._reinforce_baseline), prog_bar=False, on_step=True, on_epoch=True)
        self.log('reinforce_advantage', float(advantage), prog_bar=False, on_step=True, on_epoch=True)
        self.log('reinforce_log_prob_W', log_prob_W.detach(), prog_bar=False, on_step=True, on_epoch=True)
        self.log('reinforce_lam_nll', float(self._lam_nll_reinforce), prog_bar=False, on_step=True, on_epoch=True)
        self.log('reinforce_lam_query', lambda_query, prog_bar=False, on_step=True, on_epoch=True)
        self.log('reinforce_nll_excess', float(nll_excess), prog_bar=False, on_step=True, on_epoch=True)
        self.log('reinforce_collider_flag', float(collider_flag), prog_bar=False, on_step=True, on_epoch=True)
        self.log('reinforce_order_entropy', float(order_entropy.detach()), prog_bar=False, on_step=True, on_epoch=True)
        self.log('reinforce_order_entropy_weight', float(order_entropy_weight), prog_bar=False, on_step=True, on_epoch=True)
        # One {0,1}-valued log per allowed directed edge. Epoch-aggregated,
        # this is the empirical sampling frequency of each edge under the
        # current policy. Generalizes across graphs (chain/backdoor/square/
        # four_clique/...) by iterating over graph_config.allowed_edges and
        # reusing the same ``{src}_to_{dst}`` naming as the soft-edge logs.
        for k, src, dst in self.graph_config.edge_position_tuples():
            self.log(
                'reinforce_sampled_w_{}'.format(self.graph_config.edge_log_name(k)),
                float(W_hard[src, dst].cpu()),
                prog_bar=False, on_step=True, on_epoch=True,
            )
        self.log('dag_frozen', float(self.dag_frozen), prog_bar=False, on_step=False, on_epoch=True)
        self._log_adjacency(stage)

        return {
            'loss': loss,
            'mean_log_prob': log_prob.mean(),
            'nll': nll,
            'dag_penalty': dag_penalty,
            'l1_penalty': l1_penalty,
            'collider_penalty': collider_penalty_soft,
            'query_loss': query_loss_scalar,
            # Keep the public metric aligned with the reparam branch and the
            # CLI flags: this is the query-loss weight, not the REINFORCE NLL
            # dual variable.
            'lambda_query': lambda_query,
        }

    def _shared_step(self, batch, stage):
        """Dispatch to the reparameterized or REINFORCE branch."""
        if self.struct_grad == 'reinforce':
            return self._shared_step_reinforce(batch, stage)
        return self._shared_step_reparam(batch, stage)

    def _shared_step_reparam(self, batch, stage):
        """Reparameterized (original) branch. Pulled out to expose via
        _shared_step_reinforce's validation path."""
        log_prob = self.model.marginal_log_prob(batch.float(), self.mc_sample_size)
        nll = -log_prob.mean()
        dag_penalty = self.model.dag_penalty()
        l1_penalty = self.model.l1_penalty()
        collider_penalty = self.model.collider_penalty()
        lambda_query = self._current_lambda_query()

        query_term, query_loss_scalar = self._build_query_term(stage, lambda_query)
        loss = (nll + self.lambda_dag * dag_penalty
                + self.lambda_l1 * l1_penalty
                + self.lambda_collider * collider_penalty
                + lambda_query * query_term)

        is_train = stage == 'train'
        self.log('{}_loss'.format(stage), loss, prog_bar=(stage != 'train'), on_step=is_train, on_epoch=True)
        self.log('{}_mean_log_prob'.format(stage), log_prob.mean(), prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_nll'.format(stage), nll, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_dag_penalty'.format(stage), dag_penalty, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_l1_penalty'.format(stage), l1_penalty, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_collider_penalty'.format(stage), collider_penalty, prog_bar=False, on_step=is_train, on_epoch=True)
        # Logged query_loss is always the raw signed log-prob scalar, regardless
        # of how its gradient was routed. This keeps the metric comparable
        # across 'all' and 'edge-logits-only' modes.
        self.log('{}_query_loss'.format(stage), query_loss_scalar, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('{}_lambda_query'.format(stage), lambda_query, prog_bar=False, on_step=is_train, on_epoch=True)
        self.log('dag_frozen', float(self.dag_frozen), prog_bar=False, on_step=False, on_epoch=True)
        self._log_adjacency(stage)
        return {
            'loss': loss,
            'mean_log_prob': log_prob.mean(),
            'nll': nll,
            'dag_penalty': dag_penalty,
            'l1_penalty': l1_penalty,
            'collider_penalty': collider_penalty,
            'query_loss': query_loss_scalar,
            'lambda_query': lambda_query,
        }

    def training_step(self, batch, batch_idx):
        metrics = self._shared_step(batch, 'train')

        # Per-batch dual update: react at the same timescale as CPD updates.
        if self.query_dual_update_freq == 'batch' and self._current_phase_dual_active():
            nll_smoothed = self._update_nll_ema(float(metrics['nll'].detach().cpu()))
            self._update_dual_lambda(nll_smoothed, source='batch')
            # Log latest lambda so per-step plots are useful.
            self.log('query_lam_dual_step', float(self._query_lam),
                     on_step=True, on_epoch=False)

        if self.print_loss_every and batch_idx % self.print_loss_every == 0:
            lambda_nll = (
                float(self._lam_nll_reinforce)
                if self.struct_grad == 'reinforce'
                else float('nan')
            )
            rank_zero_info(
                "epoch={} batch={} train_loss={:.6f} mean_log_prob={:.6f} nll={:.6f}"
                " dag_penalty={:.6f} l1_penalty={:.6f} collider={:.6f}"
                " query_loss={:.6f} lambda_q={:.6f} lambda_nll={:.6f}".format(
                    int(self.current_epoch),
                    int(batch_idx),
                    float(metrics['loss'].detach().cpu()),
                    float(metrics['mean_log_prob'].detach().cpu()),
                    float(metrics['nll'].detach().cpu()),
                    float(metrics['dag_penalty'].detach().cpu()),
                    float(metrics['l1_penalty'].detach().cpu()),
                    float(metrics['collider_penalty'].detach().cpu()),
                    float(metrics['query_loss'].detach().cpu()),
                    float(metrics['lambda_query']),
                    lambda_nll,
                )
            )
        return metrics['loss']

    def validation_step(self, batch, batch_idx):
        metrics = self._shared_step(batch, 'val')
        return metrics['loss']

    def _read_epoch_nll(self):
        """Pull the epoch-averaged training NLL out of Lightning metrics.

        Lightning logs 'train_nll' with on_step=True, on_epoch=True, which
        surfaces either 'train_nll_epoch' or 'train_nll' in callback_metrics
        depending on version. Return None if neither is populated yet.
        """
        metrics = getattr(self.trainer, 'callback_metrics', {}) or {}
        for key in ('train_nll_epoch', 'train_nll'):
            if key in metrics:
                try:
                    return float(metrics[key])
                except (TypeError, ValueError):
                    continue
        return None

    def _current_phase_dual_active(self):
        """Whether the current phase uses dual mode."""
        if self.dag_frozen:
            return self.post_freeze_lam_mode == 'dual'
        return self.pre_freeze_lam_mode == 'dual'

    def _current_phase_dual_params(self):
        """Return (lr, cap) for the current phase's dual ascent."""
        if self.dag_frozen:
            return self.post_freeze_dual_lr, self.post_freeze_dual_cap
        return self.query_lam_lr, self.query_lam_cap

    def _current_phase_nll_slack(self):
        """Return the NLL constraint slack for the current phase."""
        if self.dag_frozen:
            return self.post_freeze_nll_constraint_slack
        return self.pre_freeze_nll_constraint_slack

    def _update_dual_lambda(self, nll_value, *, source):
        """Apply one dual ascent step to self._query_lam using nll_value.

        `source` is 'epoch' or 'batch' and only affects logging frequency;
        callers gate by self.query_dual_update_freq.

        Update rule:
            target     = nll_constraint_target or running min
            violation  = nll_value - (target + slack)
            lambda    <- clamp(lambda - lr * violation, 0, cap)

        Sign convention: in our training loss we have
            loss = nll + lambda * query_loss
        so lambda multiplies the OBJECTIVE (query), not the constraint (nll).
        Larger lambda -> more query corruption of nll, so growing lambda when
        nll is already too high would be positive feedback. Correct response:
          * nll <= target + slack  (slack available): GROW lambda to spend
            the slack on query pressure.
          * nll >  target + slack  (constraint broken): SHRINK lambda to
            let nll recover.
        This is the opposite sign of the standard "L = f + lambda * g"
        Lagrangian because our loss has lambda on the wrong side of that
        equivalence.
        """
        if not self._query_signal_configured() or not self._current_phase_dual_active():
            return

        # Pre-freeze warmup: hold lambda at init while NLL settles.
        if (not self.dag_frozen
                and int(self.current_epoch) < self.nll_constraint_warmup_epochs):
            return

        if self.nll_constraint_target is None:
            if self._nll_target_running is None or nll_value < self._nll_target_running:
                self._nll_target_running = nll_value
            target = self._nll_target_running
        else:
            target = float(self.nll_constraint_target)

        slack = self._current_phase_nll_slack()
        violation = nll_value - (target + slack)
        lr, cap = self._current_phase_dual_params()
        old_lam = self._query_lam
        if violation <= 0.0:
            # Feasible: grow lambda. Linear step is lr * |violation|, which
            # vanishes as NLL approaches target and is bounded above by
            # lr * slack even in the best case. That makes --query-lam-cap
            # effectively unreachable. When query_lam_grow_rate > 0 we
            # switch to geometric growth: lam <- lam * (1 + grow_rate),
            # which is independent of |violation| magnitude and reaches
            # cap in ~ln(cap/init)/ln(1+grow_rate) updates.
            if self.query_lam_grow_rate > 0.0:
                new_lam = old_lam * (1.0 + self.query_lam_grow_rate)
            else:
                new_lam = old_lam + lr * (-violation)
        else:
            # Infeasible: shrink linearly in the violation (unchanged).
            new_lam = old_lam - lr * violation
        new_lam = float(max(self.query_lam_floor, min(cap, new_lam)))
        self._query_lam = new_lam

        # Per-batch dual fires many times per epoch -- only log on epoch boundary.
        if source == 'epoch':
            phase = 'post-freeze' if self.dag_frozen else 'pre-freeze'
            rank_zero_info(
                "dual_update[{}/{}]: epoch={} nll={:.6f} target={:.6f}"
                " slack={:.6g} violation={:+.6f} lambda_query: {:.6f} -> {:.6f}".format(
                    phase, self.query_dual_update_freq,
                    int(self.current_epoch), nll_value, target,
                    slack, violation, old_lam, self._query_lam,
                )
            )
            self.log('query_lam_dual', float(self._query_lam),
                     on_step=False, on_epoch=True)
            self.log('nll_constraint_target', float(target),
                     on_step=False, on_epoch=True)
            self.log('nll_constraint_violation', float(violation),
                     on_step=False, on_epoch=True)

    def _update_nll_ema(self, nll_value):
        """EMA-smooth per-batch NLL for the per-batch dual update."""
        alpha = self.query_dual_nll_ema_alpha
        if self._nll_ema is None:
            self._nll_ema = nll_value
        else:
            self._nll_ema = alpha * self._nll_ema + (1.0 - alpha) * nll_value
        return self._nll_ema

    def on_train_epoch_end(self):
        """Per-epoch dual update path.

        Only fires when query_dual_update_freq == 'epoch' AND the current
        phase is in 'dual' mode. The per-batch path is invoked from
        training_step.
        """
        if self.query_dual_update_freq != 'epoch':
            return
        nll_val = self._read_epoch_nll()
        if nll_val is None:
            return
        self._update_dual_lambda(nll_val, source='epoch')

    def on_validation_epoch_end(self):
        # Install the MAP-decode override (REINFORCE only; nullcontext in
        # reparam). All forward passes inside this method -- sample_chain,
        # _exact_probability_table, _eval_model_query_prob, etc. -- run under
        # the same hard DAG that the current epoch's sampler would converge
        # to. Without this, REINFORCE validation metrics were being computed
        # on sigmoid(edge_logits), which is not a DAG in the sampler's support
        # and ignores order_logits entirely.
        with self._eval_adjacency_context():
            self._on_validation_epoch_end_body()

    def _on_validation_epoch_end_body(self):
        epoch_idx = int(self.current_epoch)
        # Always track the MAP DAG history for the new freeze eligibility
        # check, independent of whether we're actually close to freezing --
        # otherwise the window is unpopulated when we become eligible.
        map_W, map_order = self._map_hard_dag()
        self._update_map_dag_history(map_W)
        # Record this epoch's train NLL for the rolling-window feasibility
        # gate. Must run EVERY validation epoch, not just when we're close to
        # freezing, so the window is populated before eligibility is checked.
        self._update_epoch_nll_history(self._read_epoch_nll())

        if self._can_freeze_dag() or self.dag_frozen:
            adjacency = self.model.get_observed_adjacency().detach().cpu()
            dag_penalty = self.model.dag_penalty()
            self._update_adjacency_history(adjacency)
            # Option B+: before attempting to freeze, capture a candidate for
            # this epoch if all gates pass. Requires exact_query_prob, which
            # is normally computed later; compute it early here (cheap, uses
            # the MAP-override already installed by _eval_adjacency_context).
            if self.query_for_freeze and not self.dag_frozen:
                early_exact_query = self._eval_model_query_prob()
                self._maybe_record_freeze_candidate(
                    map_W, map_order, dag_penalty, early_exact_query, epoch_idx,
                )
            self._maybe_freeze_dag(adjacency, dag_penalty, epoch_idx=epoch_idx, history_already_updated=True)

        # Post-freeze epoch cap: stop training N epochs after freeze.
        if (self.dag_frozen
                and self.post_freeze_max_epochs is not None
                and self.dag_frozen_epoch is not None
                and (epoch_idx - int(self.dag_frozen_epoch)) >= int(self.post_freeze_max_epochs)
                and self.trainer is not None):
            self._validation_events.append(
                "post_freeze_max_epochs_hit: freeze_epoch={} current={} budget={} -> stopping"
                .format(self.dag_frozen_epoch, epoch_idx, self.post_freeze_max_epochs)
            )
            self.trainer.should_stop = True

        if self.validation_sample_count <= 0:
            if self._validation_events:
                rank_zero_info(
                    "=== validation epoch {} summary ===\n{}".format(
                        epoch_idx,
                        "\n".join(self._validation_events),
                    )
                )
                self._validation_events.clear()
            return

        # Large-graph branch: skip the empirical-joint-table KL (which
        # would be 2^N entries -- meaningless for barley) and log
        # per-variable marginal KL instead. Activated when the pipeline
        # has no ``ground_truth_prob_table`` (set to None for large /
        # parent_adj graphs in pag_main).
        if self.ground_truth_prob_table is None:
            try:
                sampled = self.model.sample_observational(
                    sample_count=self.validation_sample_count,
                    depth=self.validation_depth,
                    device=self.device,
                )
            except (NotImplementedError, ValueError) as exc:
                # Some sample paths still don't support every config (e.g.
                # parent_adj sample_observational depends on _build_confidence_order
                # which uses the soft adjacency; harmless to skip).
                self._validation_events.append(
                    "skipped sampling validation: {}".format(exc))
                if self._validation_events:
                    rank_zero_info("=== validation epoch {} summary ===\n{}".format(
                        epoch_idx, "\n".join(self._validation_events)))
                    self._validation_events.clear()
                return
            kl = per_variable_marginal_kl(self.train_data, sampled.detach())
            self.log('val_per_var_kl_mean', kl['mean'],
                     prog_bar=True, on_step=False, on_epoch=True)
            self.log('val_per_var_kl_max', kl['max'],
                     prog_bar=False, on_step=False, on_epoch=True)
            # NOTE: per-var marginal KL is a logged DIAGNOSTIC; it is NOT
            # used as a model-selection metric (the user wants val_nll
            # for that). It catches gross marginal-fit failures but is
            # blind to joint-correlation mismatches.
            # Query estimate under the committed DAG. Only meaningful once
            # frozen: before that the stored adjacency is not a sampled DAG.
            # (Checked on the mask buffer, which follows a loaded checkpoint.)
            if self.model.mask_module._uses_hard_observed_adjacency():
                sampled_query_prob = self._sample_interventional_query_prob()
                if sampled_query_prob is not None:
                    self.log('val_sampled_query_prob', sampled_query_prob,
                             prog_bar=False, on_step=False, on_epoch=True)
                    self._validation_events.append(
                        "sampled_query_prob={:.6f}".format(sampled_query_prob))
            if self.query_bounds is not None:
                self.log('val_gt_query_min', self.query_bounds['lower'],
                         prog_bar=False, on_step=False, on_epoch=True)
                self.log('val_gt_query_max', self.query_bounds['upper'],
                         prog_bar=False, on_step=False, on_epoch=True)
            if self._validation_events:
                rank_zero_info("=== validation epoch {} summary ===\n{}".format(
                    epoch_idx, "\n".join(self._validation_events)))
                self._validation_events.clear()
            return
        # Validation sampler runs the observational generative process for
        # the active graph: it always emits one row per variable in topo
        # order. ``validation_depth`` historically meant 'chain depth' but in
        # the multi-graph world it just has to equal num_variables.
        if self.validation_depth != self.graph_config.num_variables:
            raise ValueError(
                "validation_depth={} does not match graph '{}' which has {} variables.".format(
                    self.validation_depth,
                    self.graph,
                    self.graph_config.num_variables,
                ))

        sampled = self.model.sample_observational(
            sample_count=self.validation_sample_count,
            depth=self.validation_depth,
            device=self.device,
        )
        sampled_table = binary_table_probability_table(
            sampled, self.variable_names,
            v_sizes=self.v_sizes if self.is_high_dim else None)
        sampled_kl = probability_table_kl(self.ground_truth_prob_table, sampled_table)
        adjacency = self.model.get_observed_adjacency().detach().cpu()

        if self.best_val_sample_kl is None or sampled_kl < self.best_val_sample_kl:
            self.best_val_sample_kl = float(sampled_kl)
            self.best_val_sample_epoch = int(self.current_epoch)
            self.best_sampled_table = sampled_table.copy()
            self.best_adjacency = adjacency.clone()

        self.log('val_sample_kl', sampled_kl, prog_bar=True, on_step=False, on_epoch=True)
        post_freeze_sample_kl = sampled_kl if self.dag_frozen else float('inf')
        self.log('val_post_freeze_sample_kl', post_freeze_sample_kl, prog_bar=False, on_step=False, on_epoch=True)
        self._step_post_freeze_scheduler(sampled_kl)

        # Log MAP-decode diagnostics so the freeze gates are observable in
        # tensorboard / logs.
        conf = self._structure_confidence()
        self.log('map_edge_confidence', float(conf['edge_confidence']),
                 prog_bar=False, on_step=False, on_epoch=True)
        if conf['order_confidence'] is not None:
            self.log('map_order_confidence', float(conf['order_confidence']),
                     prog_bar=False, on_step=False, on_epoch=True)
        W_map = conf['map_dag']
        # Log MAP-decoded edge presence per allowed edge in the active graph.
        for k, src, dst in self.graph_config.edge_position_tuples():
            self.log(
                'map_edge_{}'.format(self.graph_config.edge_log_name(k)),
                float(W_map[src, dst].cpu()),
                prog_bar=False, on_step=False, on_epoch=True,
            )
        self.log('map_dag_stable', float(self._map_dag_stable()),
                 prog_bar=False, on_step=False, on_epoch=True)
        # NLL feasibility gate diagnostic (both modes). 1.0 means the current
        # model's NLL is within slack of nll_target, so freeze is NOT blocked
        # on this gate. 0.0 means freeze is currently being blocked by NLL.
        feasible, feas_detail = self._nll_feasibility_ok()
        self.log('freeze_nll_feasible', float(bool(feasible)),
                 prog_bar=False, on_step=False, on_epoch=True)
        if feas_detail is not None:
            nll_now_diag, nll_ceiling_diag = feas_detail
            self.log('freeze_nll_current', float(nll_now_diag),
                     prog_bar=False, on_step=False, on_epoch=True)
            self.log('freeze_nll_ceiling', float(nll_ceiling_diag),
                     prog_bar=False, on_step=False, on_epoch=True)
        if self.validation_exact_mc_samples > 0 and not self.is_high_dim:
            exact_table, exact_total_mass = self._exact_probability_table()
            exact_kl = probability_table_kl(self.ground_truth_prob_table, exact_table)
            exact_cross_entropy = self._probability_table_cross_entropy(self.ground_truth_prob_table, exact_table)

            if self.best_val_exact_kl is None or exact_kl < self.best_val_exact_kl:
                self.best_val_exact_kl = float(exact_kl)
                self.best_val_exact_epoch = int(self.current_epoch)
                self.best_exact_table = exact_table.copy()
                self.best_exact_total_mass = float(exact_total_mass)

            self.log('val_exact_kl', exact_kl, prog_bar=False, on_step=False, on_epoch=True)
            self.log('val_exact_total_mass', exact_total_mass, prog_bar=False, on_step=False, on_epoch=True)
            self.log('val_exact_cross_entropy', exact_cross_entropy, prog_bar=False, on_step=False, on_epoch=True)
            post_freeze_exact_kl = exact_kl if self.dag_frozen else float('inf')
            self.log('val_post_freeze_exact_kl', post_freeze_exact_kl, prog_bar=False, on_step=False, on_epoch=True)

            if self.dag_frozen and (
                self.best_val_post_freeze_exact_kl is None
                or exact_kl < self.best_val_post_freeze_exact_kl
            ):
                self.best_val_post_freeze_exact_kl = float(exact_kl)
                self.best_val_post_freeze_exact_epoch = int(self.current_epoch)
                self.best_post_freeze_exact_table = exact_table.copy()
                self.best_post_freeze_exact_total_mass = float(exact_total_mass)
                self.best_post_freeze_exact_adjacency = adjacency.clone()
        with T.no_grad():
            val_query_loss = self._compute_query_monitor_loss()
        exact_query_prob = self._eval_model_query_prob()
        sampled_query_prob = self._sample_interventional_query_prob()
        # compute_query_bounds groups the empirical table by per-variable
        # columns; at high-dim the table is keyed on per-coordinate names
        # (X, Y, Z_0, ..., Z_{d-1}) and the formula isn't well-defined for
        # a d-vector "Z" anyway. Skip the model-side bound diagnostic in
        # that case -- the GT bound override from the dataset metadata is
        # still logged separately.
        if self.is_high_dim:
            sampled_bounds = None
            exact_bounds = None
        else:
            sampled_bounds = self._compute_query_bounds_from_table(sampled_table)
            exact_bounds = None
            if self.validation_exact_mc_samples > 0 and exact_table is not None:
                exact_bounds = self._compute_query_bounds_from_table(exact_table)

        self.log('val_query_loss_monitor', val_query_loss,
                 prog_bar=False, on_step=False, on_epoch=True)
        if exact_query_prob is not None:
            self.log('val_exact_query_prob', exact_query_prob, prog_bar=False, on_step=False, on_epoch=True)
        if sampled_query_prob is not None:
            self.log('val_sampled_query_prob', sampled_query_prob, prog_bar=False, on_step=False, on_epoch=True)
        bk = 'upper' if self.query_direction == 'maximize' else 'lower'
        blabel = 'max' if bk == 'upper' else 'min'
        if sampled_bounds is not None:
            self.log('val_sampled_query_{}'.format(blabel), sampled_bounds[bk],
                     prog_bar=False, on_step=False, on_epoch=True)
        if exact_bounds is not None:
            self.log('val_exact_table_query_{}'.format(blabel), exact_bounds[bk],
                     prog_bar=False, on_step=False, on_epoch=True)
        if self.query_bounds is not None:
            self.log('val_gt_query_min', self.query_bounds['lower'],
                     prog_bar=False, on_step=False, on_epoch=True)
            self.log('val_gt_query_max', self.query_bounds['upper'],
                     prog_bar=False, on_step=False, on_epoch=True)

        self._print_validation_summary(
            epoch_idx=epoch_idx,
            adjacency=adjacency,
            sampled_table=sampled_table,
            sampled_kl=sampled_kl,
            exact_table=exact_table if self.validation_exact_mc_samples > 0 else None,
            exact_kl=exact_kl if self.validation_exact_mc_samples > 0 else None,
            exact_cross_entropy=exact_cross_entropy if self.validation_exact_mc_samples > 0 else None,
            exact_total_mass=exact_total_mass if self.validation_exact_mc_samples > 0 else None,
            exact_query_prob=exact_query_prob,
            sampled_query_prob=sampled_query_prob,
            sampled_bounds=sampled_bounds,
            exact_bounds=exact_bounds,
            val_query_loss=float(val_query_loss.detach().cpu()),
        )

    def get_best_kl_summary(self):
        if self.best_val_sample_kl is None:
            return None

        true_table = self.ground_truth_prob_table
        if isinstance(true_table, pd.DataFrame):
            true_table_records = true_table.to_dict(orient='records')
        else:
            true_table_records = true_table

        return {
            'best_kl': float(self.best_val_sample_kl),
            'best_kl_epoch': int(self.best_val_sample_epoch),
            'estimated_table': self.best_sampled_table.to_dict(orient='records'),
            'true_table': true_table_records,
            'adjacency_matrix': self.best_adjacency.tolist(),
            'best_exact_kl': None if self.best_val_exact_kl is None else float(self.best_val_exact_kl),
            'best_exact_kl_epoch': None if self.best_val_exact_epoch is None else int(self.best_val_exact_epoch),
            'best_exact_total_mass': self.best_exact_total_mass,
            'exact_estimated_table': None if self.best_exact_table is None else self.best_exact_table.to_dict(orient='records'),
            'best_post_freeze_exact_kl': None if self.best_val_post_freeze_exact_kl is None else float(self.best_val_post_freeze_exact_kl),
            'best_post_freeze_exact_kl_epoch': None if self.best_val_post_freeze_exact_epoch is None else int(self.best_val_post_freeze_exact_epoch),
            'best_post_freeze_exact_total_mass': self.best_post_freeze_exact_total_mass,
            'post_freeze_exact_estimated_table': None if self.best_post_freeze_exact_table is None else self.best_post_freeze_exact_table.to_dict(orient='records'),
            'post_freeze_exact_adjacency_matrix': None if self.best_post_freeze_exact_adjacency is None else self.best_post_freeze_exact_adjacency.tolist(),
            'pre_freeze_adjacency_matrix': None if self.pre_freeze_adjacency is None else self.pre_freeze_adjacency.tolist(),
            'query_bounds': self.query_bounds,
        }
