import argparse
import json
import os

import pytorch_lightning as pl
import torch as T
try:
    from pytorch_lightning.utilities.rank_zero import rank_zero_info
except ModuleNotFoundError:
    from pytorch_lightning.utilities.distributed import rank_zero_info

from src.lightning_compat import configure_trainer_gpu_by_index
from src.pag import PAGPipeline, load_binary_table, load_paper_bound_dataset, make_synthetic_binary_table
from src.pag.data import (binary_table_probability_table, load_paper_bound_ground_truth,
                          split_binary_table)
from src.pag.graphs import get_graph_config, supported_graph_names


def parse_args():
    parser = argparse.ArgumentParser(description="Train the PAG likelihood model on binary tabular data.")
    parser.add_argument('name', help="name of the experiment")

    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument('--data-path', help="path to a binary table in csv, npy, npz, pt, or pth format")
    source_group.add_argument('--synthetic-rows', type=int, default=10000, help="number of synthetic rows to generate")

    parser.add_argument('--graph', default='chain', choices=supported_graph_names(),
                        help="PAG structure to use; supported: " + ", ".join(supported_graph_names()))
    parser.add_argument('--trial', default='1',
                        help="either a trial count (e.g. 3 -> runs 0,1,2) or a comma-separated list of trial indices")
    parser.add_argument('--rerun', '-r', type=int, default=1,
                        help="number of independent reruns to execute for each trial")
    parser.add_argument('--on-error', choices=['raise', 'continue'], default='raise',
                        help=("Behavior when a single (trial, rerun) fails with an exception"
                              " (e.g. NaN loss). 'raise' (default) aborts the sweep. 'continue'"
                              " moves the failed run's output dir to out/<name>/<graph>/errors/"
                              " along with a traceback, then proceeds to the next run. Useful"
                              " for overnight sweeps where a single bad init shouldn't kill"
                              " the whole job."))
    parser.add_argument('--skip-existing', action='store_true', default=False,
                        help="skip trial/rerun combinations whose output directory already exists")
    parser.add_argument('--load-paper-bound-dataset', action='store_true', default=False,
                        help=("load the dataset matching --graph, --synthetic-rows, "
                              "--paper-bound-dataset-dim, and --trial from dat/paper_bound_datasets"))
    parser.add_argument('--paper-bound-dataset-dim', type=int, default=None,
                        help=("dim component used to match dat/paper_bound_datasets folder names."
                              " Defaults to --dim when unset."))
    parser.add_argument('--dim', type=int, default=1,
                        help=("per-variable feature dimension d. Variables X and Y stay scalar"
                              " (binary treatment / outcome); every other variable is treated as a"
                              " d-coordinate binary vector. d=1 reproduces the historical scalar-binary"
                              " behavior. d>1 currently requires --struct-grad reinforce."))
    parser.add_argument('--paper-bound-dataset-root', default=None,
                        help="optional root directory for pre-generated paper-bound datasets")
    parser.add_argument('--load-checkpoint', default=None,
                        help=("Path to a .ckpt file. If set, the model weights"
                              " (CPDs + candidate_logits + edge_logits +"
                              " everything in the state_dict) are loaded into"
                              " the freshly-built model BEFORE trainer.fit()."
                              " Trainer state (epoch counter, optimizer, LR"
                              " scheduler) is NOT restored -- training restarts"
                              " from epoch 0 with these as initial weights."
                              " Useful for: skip pre-freeze and go directly to"
                              " post-freeze with a previously-trained structure;"
                              " warm-start a min-direction run from a max run;"
                              " etc. Compare to Lightning's ckpt_path= which"
                              " resumes the trainer state (not what we want here)."))
    parser.add_argument('--check-val-every-n-epoch', type=int, default=1,
                        help=("Run validation (and per-var-KL diagnostic /"
                              " ModelCheckpoint / EarlyStopping evaluation)"
                              " every N training epochs. Default 1 = every"
                              " epoch. Increase (e.g. 5) on slow large graphs"
                              " like barley to skip per-epoch val overhead."
                              " Note: freeze-when-stable, lambda-dual updates,"
                              " and sample-KL all live on the validation hook,"
                              " so they also fire at this cadence."))
    parser.add_argument('--log-every-n-steps', type=int, default=1,
                        help=("Lightning trainer log_every_n_steps. Higher"
                              " values reduce tensorboard write volume."))
    parser.add_argument('--train-subsample', type=int, default=None,
                        help=("Optional cap on training rows AFTER loading."
                              " Truncates the loaded data to its first N rows"
                              " (deterministic; no shuffle). Useful when the only"
                              " on-disk dataset variant has more rows than the"
                              " run needs (e.g. barley-multi ships 1M rows; cap"
                              " to 100k for faster epochs)."))
    parser.add_argument('--num-vars', type=int, default=3, help="number of variables for synthetic data")
    parser.add_argument('--synthetic-seed', type=int, default=0, help="seed for synthetic data generation")
    parser.add_argument('--synthetic-c2-scale', type=float, default=1.0,
                        help=("c2_scale exponent passed to CTM during synthetic data generation."
                              " Higher values produce more region count per latent and richer joint"
                              " distributions. Ignored when --load-paper-bound-dataset is set."))
    parser.add_argument('--synthetic-regions', type=int, default=20,
                        help=("base region count passed to CTM during synthetic data generation."
                              " Ignored when --load-paper-bound-dataset is set."))
    parser.add_argument('--synthetic-min-state-prob', type=float, default=0.01,
                        help=("reject any sampled DGP whose minimum joint-state probability"
                              " P(V=v) is below this threshold (full-support filter)."
                              " Set to 0 to disable. Ignored when --load-paper-bound-dataset is set."))
    parser.add_argument('--synthetic-min-query-bound-gap', type=float, default=0.1,
                        help=("reject DGPs whose GT bound interval upper-lower is below this"
                              " threshold. Set to 0 to disable. Ignored when --load-paper-bound-dataset is set."))
    parser.add_argument('--synthetic-min-pairwise-candidate-gap', type=float, default=0.0,
                        help=("reject DGPs where any two GT bound candidates"
                              " ({P(target), P(target|do), and for backdoor the adjusted estimate})"
                              " are closer than this threshold. Uniform pairwise filter."
                              " For finer control on backdoor see --synthetic-min-cond-adjusted-gap"
                              " and --synthetic-min-marginal-separation. Set to 0 to disable."
                              " Ignored when --load-paper-bound-dataset is set."))
    parser.add_argument('--synthetic-min-cond-adjusted-gap', type=float, default=0.0,
                        help=("backdoor only: reject DGPs where |P(target | do_var) - p_adjusted|"
                              " is below this threshold. This pair is structurally close because"
                              " p_adjusted is a re-weighting of the conditional, so meaningful"
                              " confounding requires a higher threshold here than for the marginal."
                              " Set to 0 to disable. Ignored when --load-paper-bound-dataset is set."))
    parser.add_argument('--synthetic-min-marginal-separation', type=float, default=0.0,
                        help=("reject DGPs where the marginal P(target) is within this threshold of"
                              " any other GT bound candidate (P(target|do) and, for backdoor,"
                              " p_adjusted). Set to 0 to disable. Ignored when"
                              " --load-paper-bound-dataset is set."))
    parser.add_argument('--synthetic-max-resample-attempts', type=int, default=100,
                        help=("maximum number of seeds to try when generating synthetic data that"
                              " satisfies the --synthetic-min-* filters. Raises RuntimeError if"
                              " no seed in range(N) yields a satisfying sample."
                              " Ignored when --load-paper-bound-dataset is set."))
    parser.add_argument('--val-frac', type=float, default=0.1, help="validation split fraction")
    parser.add_argument('--validation-sample-count', type=int, default=10000,
                        help="number of rows to sample for validation-time probability tables")
    parser.add_argument('--validation-exact-mc-samples', type=int, default=4096,
                        help="Monte Carlo samples used to score and normalize all 2^d assignments during validation; use 0 to disable")
    parser.add_argument('--validation-depth', type=int, default=None,
                        help=("number of same-U refinement steps during validation sampling."
                              " Defaults to the number of variables in --graph."))
    parser.add_argument('--print-prob-table-every', type=int, default=1,
                        help="print sampled probability tables every N validation epochs; use 0 to disable")

    parser.add_argument('--batch-size', type=int, default=256, help="training batch size")
    parser.add_argument('--lr', type=float, default=1e-3, help="learning rate")
    parser.add_argument('--post-freeze-lr', type=float,
                        help="learning rate to switch to immediately after DAG freezing; defaults to lr / 10")
    parser.add_argument('--post-freeze-plateau-factor', type=float, default=0.5,
                        help="ReduceLROnPlateau factor applied to post-freeze lr when post-freeze KL stalls")
    parser.add_argument('--post-freeze-plateau-patience', type=int, default=10,
                        help="number of post-freeze validation epochs with no KL improvement before reducing lr")
    parser.add_argument('--post-freeze-min-lr', type=float, default=1e-6,
                        help="minimum lr allowed for the post-freeze plateau scheduler")
    parser.add_argument('--weight-decay', type=float, default=1e-4, help="weight decay")
    parser.add_argument('--mc-sample-size', type=int, default=128, help="number of latent samples per row")
    parser.add_argument('--latent-dim', type=int, default=8, help="dimensionality of each latent token")
    parser.add_argument('--embed-dim', type=int, default=64, help="token embedding dimension")
    parser.add_argument('--num-heads', type=int, default=2, help="number of attention heads")
    parser.add_argument('--num-layers', type=int, default=1, help="number of attention blocks")
    parser.add_argument('--ffn-hidden-dim', type=int, default=128, help="hidden dimension in the transformer FFN")
    parser.add_argument('--latent-mlp-hidden-dim', type=int, default=128, help="hidden size of each phi_u MLP")
    parser.add_argument('--latent-mlp-layers', type=int, default=2, help="number of layers in each phi_u MLP")
    parser.add_argument('--head-hidden-dim', type=int, default=64, help="hidden size of each output head")
    parser.add_argument('--mask-structure', default='learnable',
                        choices=['learnable', 'fixed', 'fixed-chain'],
                        help=("'learnable' = trainable observed adjacency; 'fixed' pins the"
                              " adjacency to the canonical DAG of the active --graph (e.g."
                              " X->Y->Z for chain, Z->X, Z->Y, X->Y for backdoor); 'fixed-chain'"
                              " is the legacy alias for 'fixed'."))
    parser.add_argument('--dag-constraint', default='dagma', choices=['dagma', 'notears'],
                        help="acyclicity constraint: 'dagma' (log-det) or 'notears' (matrix exp trace)")
    parser.add_argument('--dagma-s', type=float, default=2.0,
                        help="positive scalar used in the log-determinant DAG penalty (dagma only)")
    parser.add_argument('--dag-constraint-normalize', action='store_true',
                        help=("divide the acyclicity penalty by sum(W o W) + eps so it depends on the "
                              "*shape* (which edges exist) rather than the *scale* of W. Without this, "
                              "the optimizer can trivially reduce the penalty by shrinking every edge "
                              "toward zero, which is a degenerate minimum (the empty DAG)."))
    parser.add_argument('--mask-init-logit', type=float, default=0,
                        help="initial raw adjacency logit used before the sigmoid edge map is applied")
    parser.add_argument('--mask-init-std', type=float, default=0.0,
                        help="standard deviation of Gaussian noise added to the initial adjacency logits")
    parser.add_argument('--adjacency-normalization', default='none', choices=['none', 'sum'],
                        help="optional normalization for W; 'sum' divides the adjacency by the sum of all entries")
    parser.add_argument('--gate-floor', type=float, default=0.05,
                        help="delta in g = delta + (1 - delta) * sigmoid(a) for post-softmax graph gating")
    parser.add_argument('--edge-pair-mode', default='independent',
                        choices=['independent', 'exclusive2'],
                        help=("how to compute per-edge probabilities."
                              " 'independent' (default): p_k ="
                              " sigmoid(edge_logits[k]) per edge, no"
                              " constraint between paired directions or"
                              " between paired/singleton edges (legacy"
                              " behavior). 'exclusive2': encodes the"
                              " prior 'every entry in allowed_edges is a"
                              " slot where an edge MUST exist; the only"
                              " learnable thing is direction (when both"
                              " are allowed)'. Concretely: for each"
                              " bidirectional pair (s->d, d->s),"
                              " p(s->d) = sigmoid(logit_fwd - logit_rev)"
                              " and p(d->s) = 1 - p(s->d) (sum to 1);"
                              " for each singleton edge (no reverse in"
                              " allowed_edges), p_k = 1.0 deterministically"
                              " -- the singleton is structurally pinned"
                              " present and its logit becomes vestigial"
                              " (no gradient through edge_probs);"
                              " additionally, for each required collider"
                              " (p1, mid, p2) declared on the graph, BOTH"
                              " p1->mid and p2->mid are pinned to p=1 and"
                              " any paired reverse direction (mid->p1,"
                              " mid->p2) is pinned to p=0, making the soft"
                              " --lambda-collider penalty redundant for the"
                              " required-collider portion."))
    parser.add_argument('--parent-adj', action='store_true', default=False,
                        help=("Enable the parent-adjacency mask sampler. Requires the"
                              " graph to declare a ParentAdjConfig (e.g. 'barley').  Per"
                              " step:  for each intervention variable x in the graph's"
                              " intervention_vars, a parent set Pa(x) is sampled from a"
                              " learnable Categorical over the per-x candidate list; the"
                              " orientations Pa(x) -> x and x -> non-Pa(x) neighbours"
                              " are applied inside x's chain component, then Meek's rules"
                              " close the PDAG, and Dor-Tarsi (lowest-index sink)"
                              " fills any remaining undirected edges. Non-intervention"
                              " components are pre-extended once at config build time."
                              " The structural log-prob driving REINFORCE is the sum"
                              " over x of log P(sampled Pa(x) | candidate_logits[x])."))
    parser.add_argument('--ar-head', action='store_true', default=False,
                        help=("use a MADE-style autoregressive output head for"
                              " variables with v_size > 1. Each coord k of a"
                              " high-dim variable conditions on coords < k via a"
                              " small per-coord MLP, so the joint over the"
                              " variable's d coords given (latent, parents) is no"
                              " longer constrained to be independent Bernoulli."
                              " Scalar variables (v_size==1) keep the existing"
                              " Linear head and dim=1 behavior is unchanged."))
    parser.add_argument('--map-edge-threshold', type=float, default=0.0,
                        help=("MAP-decode soft-prob threshold: an edge enters the"
                              " MAP DAG iff its soft probability is strictly greater"
                              " than this value (subject to the topological-order"
                              " constraint). Default 0 -- every edge with nonzero soft"
                              " prob ends up in the MAP DAG (no threshold). Pass a"
                              " positive value (e.g. 0.1) to apply a stricter cutoff."))
    parser.add_argument('--lambda-dag', type=float, default=3,
                        help="coefficient for the DAG penalty")
    parser.add_argument('--lambda-l1', type=float, default=0.0,
                        help="coefficient for the observed-adjacency L1 penalty")
    parser.add_argument('--lambda-collider', type=float, default=0.0,
                        help="coefficient for the collider penalty (penalizes both X->Y and Z->Y)")
    parser.add_argument('--query-do', type=str, default=None,
                        help="intervention specification as var=val pairs, e.g. 'X=1' or 'X=1,Z=0'")
    parser.add_argument('--query-target', type=str, default=None,
                        help="query target as var=val pairs, e.g. 'Y=1'")
    parser.add_argument('--query-direction', type=str, default='both',
                        choices=['maximize', 'minimize', 'both'],
                        help="'maximize' or 'minimize' P(query|do(...)), or 'both' to run two models and merge results")
    parser.add_argument('--query-mc-samples', type=int, default=1000,
                        help="MC samples for query loss (defaults to --mc-sample-size if unset)")
    parser.add_argument('--query-loss-mode', default='auto',
                        choices=['auto', 'enum', 'sampled', 'is'],
                        help=("Estimator for log P(query | do(...)). 'enum' enumerates"
                              " every free-variable bit (exact, no Jensen bias; only"
                              " feasible for small free-coord counts). 'sampled' draws"
                              " --query-sampled-n ancestral rollouts and takes the log"
                              " of the empirical query frequency (low bias even at"
                              " barley scale, non-differentiable). 'is' is the legacy"
                              " uniform-IS hybrid (Jensen-biased on the log scale)."
                              " 'auto' picks 'enum' when 2^free_total_coord <="
                              " --query-enum-cap, else 'sampled'."))
    parser.add_argument('--query-sampled-n', type=int, default=1024,
                        help=("Number of ancestral rollouts when --query-loss-mode is"
                              " 'sampled' (or 'auto' falls back to it)."))
    parser.add_argument('--query-enum-cap', type=int, default=512,
                        help=("'auto' picks 'enum' iff 2^free_total_coord <= this cap;"
                              " else falls back to 'sampled'. Default 512 = up to 9"
                              " free coords (chain dim=8 has 8 -> enum)."))
    parser.add_argument('--query-is-samples', type=int, default=64,
                        help=("Number of uniform-IS samples for the legacy 'is' mode."))
    parser.add_argument('--query-grad-route', default='edge-logits-only',
                        choices=['all', 'edge-logits-only'],
                        help=("'edge-logits-only' (A1) restricts the query gradient to mask_module.edge_logits"
                              " so the data-fitting CPDs are never corrupted by the query bias;"
                              " 'all' lets it flow through every parameter (legacy behavior)."))
    parser.add_argument('--query-lam-init', type=float, default=0.0,
                        help="initial value of the dual variable lambda_query (A2)")
    parser.add_argument('--query-lam-lr', type=float, default=0.1,
                        help="step size for the dual update on lambda_query (A2)")
    parser.add_argument('--query-lam-cap', type=float, default=10.0,
                        help="upper bound on the dual variable lambda_query (A2)")
    parser.add_argument('--query-lam-floor', type=float, default=0.0,
                        help=("lower bound on the dual variable lambda_query (A2). Default 0"
                              " is the standard Lagrangian. A small floor (e.g. 0.01) keeps"
                              " minimum query pressure alive even when the NLL constraint is"
                              " violating -- useful when query optimality is the primary goal"
                              " and you want the sampler to always receive some query signal."))
    parser.add_argument('--query-lam-grow-rate', type=float, default=0.0,
                        help=("Geometric growth rate for lambda_query on the feasible side."
                              " When >0, the GROW branch uses lam <- lam * (1 + grow_rate)"
                              " instead of the linear lr*|violation| step. This decouples"
                              " growth magnitude from the violation (which is bounded by slack"
                              " on the feasible side and so makes --query-lam-cap unreachable"
                              " in practice). Shrink (infeasible branch) remains linear in the"
                              " violation, so fast recovery is preserved. Default 0 = pure"
                              " linear update (legacy behavior)."))
    parser.add_argument('--nll-constraint-target', type=str, default='auto',
                        help=("NLL constraint target. 'auto' (default) computes the empirical Shannon"
                              " entropy of the training data and adds --nll-constraint-target-margin"
                              " (data-derived, no pretrain). 'none' uses the running minimum NLL"
                              " (drifts down). A numeric string (e.g. '1.65') uses that fixed value."))
    parser.add_argument('--nll-constraint-target-margin', type=float, default=0.05,
                        help="added to empirical entropy when --nll-constraint-target=auto")
    parser.add_argument('--nll-constraint-slack', type=float, default=1e-2,
                        help=("default slack epsilon in the NLL constraint nll <= target + slack."
                              " Overridden per phase by --pre-freeze-nll-constraint-slack /"
                              " --post-freeze-nll-constraint-slack when those are set."))
    parser.add_argument('--pre-freeze-nll-constraint-slack', type=float, default=None,
                        help=("slack epsilon used pre-freeze; falls back to --nll-constraint-slack"
                              " if unset"))
    parser.add_argument('--post-freeze-nll-constraint-slack', type=float, default=None,
                        help=("slack epsilon used post-freeze; falls back to --nll-constraint-slack"
                              " if unset"))
    parser.add_argument('--nll-constraint-warmup-epochs', type=int, default=0,
                        help="number of epochs to hold lambda_query at its init while NLL settles")
    # --- Mode flags: each phase picks dual or schedule, independently ---
    parser.add_argument('--pre-freeze-lam-mode', default='dual',
                        choices=['dual', 'schedule'],
                        help="how lambda_query is driven pre-freeze: 'dual' (A2) or 'schedule' (fixed log-linear decay)")
    parser.add_argument('--post-freeze-lam-mode', default='schedule',
                        choices=['dual', 'schedule'],
                        help="how lambda_query is driven post-freeze: 'dual' (A2) or 'schedule' (fixed log-linear decay)")
    parser.add_argument('--query-dual-update-freq', default='epoch',
                        choices=['epoch', 'batch'],
                        help="frequency of dual ascent updates: 'epoch' (default) or 'batch' (uses EMA-smoothed nll)")
    parser.add_argument('--query-dual-nll-ema-alpha', type=float, default=0.9,
                        help="EMA smoothing factor for per-batch nll used in batch-mode dual ascent")
    # --- Post-freeze dual ascent hyperparameters (used when post-freeze-lam-mode=dual) ---
    parser.add_argument('--post-freeze-dual-init', type=float, default=0.0,
                        help="starting lambda_query for post-freeze dual ascent (typically 0)")
    parser.add_argument('--post-freeze-dual-lr', type=float, default=0.01,
                        help="dual ascent step size for post-freeze (typically smaller than pre-freeze)")
    parser.add_argument('--post-freeze-dual-cap', type=float, default=1.0,
                        help="upper bound on lambda_query during post-freeze dual ascent")
    # --- Pre-freeze schedule hyperparameters (used when pre-freeze-lam-mode=schedule) ---
    parser.add_argument('--pre-freeze-query-lam-init', type=float, default=5.0,
                        help="starting lambda_query at epoch 0 (pre-freeze fixed schedule)")
    parser.add_argument('--pre-freeze-query-lam-min', type=float, default=0.1,
                        help="floor lambda_query after the pre-freeze decay schedule completes")
    parser.add_argument('--pre-freeze-query-lam-decay-epochs', type=int, default=100,
                        help="epochs over which pre-freeze lambda_query decays from init to min")
    # --- Post-freeze schedule hyperparameters (used when post-freeze-lam-mode=schedule) ---
    parser.add_argument('--post-freeze-query-lam-init', type=float, default=1.0,
                        help="starting lambda_query immediately after DAG freeze (fixed schedule)")
    parser.add_argument('--post-freeze-query-lam-min', type=float, default=0.1,
                        help="floor lambda_query after the post-freeze decay schedule completes")
    parser.add_argument('--post-freeze-query-lam-decay-epochs', type=int, default=50,
                        help="epochs over which post-freeze lambda_query decays from init to min")
    # --- Alternating W / theta optimization (Proposal 1) ---
    parser.add_argument('--alternate-w-every-n-steps', type=int, default=0,
                        help=("Alternating optimization: every Nth training step, update ONLY"
                              " edge_logits (W); all other steps update ONLY theta (CPDs)."
                              " 0 disables the alternation and runs a plain joint update"
                              " (historical behavior). Use this to decouple W from theta when"
                              " the joint gradient pathology dominates."))
    parser.add_argument('--w-only-lr', type=float, default=None,
                        help=("Learning rate applied to edge_logits. When set, edge_logits"
                              " gets its own AdamW param group with this lr; all other params"
                              " continue to use --lr. Unset -> same lr as --lr for everything."))
    # --- REINFORCE-based structure learning (Proposal 2) ---
    parser.add_argument('--struct-grad', default='reparam', choices=['reparam', 'reinforce'],
                        help=("How W gets its gradient. 'reparam' (default): gradient flows"
                              " through sigmoid(edge_logits) in the forward pass, optionally"
                              " surrogated via --query-grad-route. 'reinforce': sample a hard"
                              " DAG per batch via topological-order-first Plackett-Luce +"
                              " Bernoulli; gradient to structure comes from the score-function"
                              " estimator -advantage * log_prob(W). The reparam path is NOT"
                              " used for W in this mode (soft-adjacency regularizers DAG/L1/"
                              "collider still apply)."))
    parser.add_argument('--reinforce-num-samples', type=int, default=1,
                        help="Number of hard-DAG samples per training step (currently only 1 is supported end-to-end).")
    parser.add_argument('--reinforce-baseline-alpha', type=float, default=0.9,
                        help="EMA coefficient for the REINFORCE baseline: b <- alpha*b + (1-alpha)*R.")
    parser.add_argument('--reinforce-nll-dual-init', type=float, default=0.0,
                        help="Initial lam_nll for the REINFORCE NLL-constraint dual (standard-sign lagrangian).")
    parser.add_argument('--reinforce-nll-dual-lr', type=float, default=0.05,
                        help=("Learning rate for lam_nll dual ascent. Note this is the STANDARD"
                              " sign: lam_nll grows when NLL > target+slack (reward penalizes"
                              " high-NLL samples harder) and shrinks when slack is available."))
    parser.add_argument('--reinforce-nll-dual-cap', type=float, default=10.0,
                        help="Upper clamp for lam_nll.")
    parser.add_argument('--reinforce-nll-dual-floor', type=float, default=0.0,
                        help=("Lower clamp for lam_nll. The penalty term is lam_nll *"
                              " max(0, nll - target - slack), so this floor is gated by the"
                              " hinge -- adds zero pressure when NLL is feasible and acts as"
                              " an instant restoring force when NLL overshoots. Recommended"
                              " small value (e.g. 0.1) to eliminate the dual-ramp-up lag"
                              " after transient NLL spikes."))
    parser.add_argument('--reinforce-collider-weight', type=float, default=0.0,
                        help=("Hard-DAG collider penalty weight inside the reward:"
                              " R -= weight * 1[collider X->Y<-Z in sampled W]. 0 disables it."
                              " Unlike --lambda-collider (which penalizes the soft sigmoid"
                              " product), this biases the sampling distribution via REINFORCE"
                              " rather than via a direct edge_logits gradient."))
    parser.add_argument('--order-entropy-bonus', type=float, default=0.0,
                        help=("Pre-freeze REINFORCE-only: weight beta of an entropy bonus on the"
                              " softmax(order_logits) distribution, added to the loss as"
                              " -beta(t) * H(softmax(order_logits)). Encourages the topological-order"
                              " sampler to keep visiting alternative permutations early in training,"
                              " preventing premature collapse onto a wrong order (e.g. the"
                              " marginal-mode trap on backdoor graphs with confounding bias)."
                              " 0.0 disables. Typical 0.3-1.0. The bonus is applied in the same"
                              " surrogate-loss path as the REINFORCE structural gradient and decays"
                              " linearly per --order-entropy-anneal-epochs so it does not fight the"
                              " freeze gates. Frozen-DAG steps are skipped (order_logits is"
                              " requires_grad=False there)."))
    parser.add_argument('--order-entropy-anneal-epochs', type=int, default=0,
                        help=("Linear-decay horizon for --order-entropy-bonus. The effective weight"
                              " at epoch t is beta * max(0, 1 - t/anneal). 0 disables decay (constant"
                              " weight). Recommended to match --freeze-dag-min-epochs so entropy"
                              " hits 0 exactly when freeze gates may start firing."))
    parser.add_argument('--freeze-dag-when-stable', action='store_true',
                        help="freeze the learned DAG once adjacency changes are small and dag_penalty is below threshold")
    parser.add_argument('--freeze-dag-min-epochs', type=int, default=20,
                        help="minimum epoch count before DAG freezing is allowed")
    parser.add_argument('--freeze-dag-window', type=int, default=5,
                        help=("Number of recent validation epochs required to share the same"
                              " MAP-decoded DAG before freezing (new stability criterion)."))
    parser.add_argument('--freeze-dag-adj-tol', type=float, default=1e-3,
                        help=("DEPRECATED: no longer used. Kept for backward compatibility with"
                              " old run scripts. The new freeze criterion uses MAP-DAG equality"
                              " across the window instead of soft-matrix entrywise drift."))
    parser.add_argument('--freeze-dag-edge-confidence', type=float, default=0.9,
                        help=("Minimum per-edge Bernoulli confidence (max(sigmoid(edge_logits),"
                              " 1-sigmoid(edge_logits))) required to freeze. Evaluated over every"
                              " edge in reparam mode; only order-allowed edges in REINFORCE mode."
                              " 0.5 = fully uncertain, 1.0 = fully saturated."))
    parser.add_argument('--freeze-dag-order-confidence', type=float, default=0.8,
                        help=("REINFORCE only: minimum Plackett-Luce mass P(MAP permutation) on"
                              " the argmax topological order required to freeze. Ignored in"
                              " reparam mode (no learned order distribution). For N=3 the uniform"
                              " baseline is 1/6 \u2248 0.17."))
    parser.add_argument('--freeze-dag-penalty-threshold', type=float, default=1e-4,
                        help=("Reparam-only gate: freeze only when soft dag_penalty <= threshold."
                              " Skipped in REINFORCE mode (samples are DAGs by construction)."))
    parser.add_argument('--freeze-dag-max-epochs', type=int, default=None,
                        help="force-freeze the DAG at this epoch if it hasn't frozen naturally yet")
    parser.add_argument('--freeze-dag-nll-slack', type=float, default=None,
                        help=("NLL feasibility gate on freezing: refuse to freeze while"
                              " current epoch's train_nll > nll_target + slack."
                              " Default (None) falls back to --post-freeze-nll-constraint-slack"
                              " (TIGHT) so the committed DAG must already satisfy the"
                              " constraint the post-freeze phase will enforce."
                              " Prevents locking onto empty / structurally-incapable DAGs"
                              " that trivially saturate the edge/order confidence gates"
                              " but cannot meet the data-fit constraint."
                              " Set to a large value (e.g. 1e6) to disable the gate."))
    parser.add_argument('--query-for-freeze', action='store_true',
                        help=("Option B+: instead of committing the CURRENT MAP at freeze time,"
                              " maintain a registry of NLL-feasible MAP DAGs seen during training"
                              " and commit the one with the best query value (min/max depending"
                              " on --query-direction). Registry entries are captured only at"
                              " epochs where ALL freeze gates (1-5 + NLL feasibility) pass."
                              " Tiebreaks prefer more recent entries."))
    parser.add_argument('--post-freeze-max-epochs', type=int, default=None,
                        help=("Cap the number of epochs spent post-freeze. Training stops at"
                              " dag_frozen_epoch + post_freeze_max_epochs. Independent of"
                              " --max-epochs, so you can set a generous pre-freeze budget"
                              " and a tight post-freeze one (useful when post-freeze is mostly"
                              " CPD polishing, not structural discovery). Default None = no cap."))
    parser.add_argument('--latent-prior', default='normal', choices=['normal', 'uniform'],
                        help="latent prior used for Monte Carlo marginalization")
    parser.add_argument('--dropout', type=float, default=0.0, help="dropout applied inside attention blocks")
    parser.add_argument('--no-residual', action='store_true',
                        help="disable residual connections inside attention blocks")
    parser.add_argument('--print-loss-every', type=int, default=10,
                        help="print train loss and mean log-prob every N batches; use 0 to disable")

    parser.add_argument('--max-epochs', type=int, default=600, help="maximum number of training epochs")
    parser.add_argument('--patience', type=int, default=100, help="early stopping patience")
    parser.add_argument('--gradient-clip-val', type=float, default=5.0,
                        help="global gradient clipping value; use 0 to disable clipping")
    parser.add_argument('--gradient-clip-algorithm', default='norm', choices=['norm', 'value'],
                        help="gradient clipping algorithm passed to the trainer")
    parser.add_argument('--gpu', type=int, help="GPU id to use")
    parser.add_argument('--seed', type=int, default=0, help="random seed")
    parser.add_argument('--num-workers', type=int, default=0, help="reserved for future data-loading extensions")
    parser.add_argument('--fast-dev-run', action='store_true', help="run one training and validation batch")
    parser.add_argument('--verbose', action='store_true', help="print dataset and model details")
    return parser.parse_args()


def _parse_var_val_pairs(spec, variable_names):
    """Parse 'X=1,Z=0' into {0: 1.0, 2: 0.0} using variable_names for index lookup."""
    if spec is None:
        return None
    name_to_idx = {str(n).upper(): i for i, n in enumerate(variable_names)}
    result = {}
    for pair in spec.split(','):
        pair = pair.strip()
        if '=' not in pair:
            raise ValueError("Invalid var=val pair: '{}'".format(pair))
        var, val = pair.split('=', 1)
        var = var.strip().upper()
        if var not in name_to_idx:
            raise ValueError("Unknown variable '{}'. Expected one of {}.".format(var, list(name_to_idx.keys())))
        result[name_to_idx[var]] = float(val.strip())
    return result


def _parse_named_var_val_pairs(spec):
    if spec is None:
        return None
    result = {}
    for pair in spec.split(','):
        pair = pair.strip()
        if '=' not in pair:
            raise ValueError("Invalid var=val pair: '{}'".format(pair))
        var, val = pair.split('=', 1)
        result[var.strip().upper()] = float(val.strip())
    return result


def _v_sizes_from_dim(graph_name, dim):
    """Convention: X and Y stay scalar (1), every other variable is d-dim.

    Mirrors the convention used to generate the high-dim datasets shipped
    in dat/high-dim/ (square's W is also d-dim, even though the legacy
    data.py:271 path treated W as scalar).
    """
    cfg = get_graph_config(graph_name)
    if cfg.high_dim_variables is not None:
        # Graph declares its own d-dim variables (e.g. genes: I_1, I_2).
        return {v: int(dim) if v in cfg.high_dim_variables else 1
                for v in cfg.variable_names}
    return {v: 1 if v in {'X', 'Y'} else int(dim) for v in cfg.variable_names}


def build_hyperparams(args):
    return {
        'batch-size': args.batch_size,
        'graph': args.graph,
        'v-sizes': _v_sizes_from_dim(args.graph, args.dim),
        'lr': args.lr,
        'post-freeze-lr': args.post_freeze_lr,
        'post-freeze-plateau-factor': args.post_freeze_plateau_factor,
        'post-freeze-plateau-patience': args.post_freeze_plateau_patience,
        'post-freeze-min-lr': args.post_freeze_min_lr,
        'weight-decay': args.weight_decay,
        'mc-sample-size': args.mc_sample_size,
        'latent-dim': args.latent_dim,
        'embed-dim': args.embed_dim,
        'num-heads': args.num_heads,
        'num-layers': args.num_layers,
        'ffn-hidden-dim': args.ffn_hidden_dim,
        'latent-mlp-hidden-dim': args.latent_mlp_hidden_dim,
        'latent-mlp-layers': args.latent_mlp_layers,
        'head-hidden-dim': args.head_hidden_dim,
        'mask-structure': args.mask_structure,
        'dag-constraint': args.dag_constraint,
        'dagma-s': args.dagma_s,
        'dag-constraint-normalize': args.dag_constraint_normalize,
        'mask-init-logit': args.mask_init_logit,
        'mask-init-std': args.mask_init_std,
        'adjacency-normalization': args.adjacency_normalization,
        'gate-floor': args.gate_floor,
        'edge-pair-mode': args.edge_pair_mode,
        'ar-head': args.ar_head,
        'parent-adj': args.parent_adj,
        'map-edge-threshold': args.map_edge_threshold,
        'lambda-dag': args.lambda_dag,
        'lambda-l1': args.lambda_l1,
        'lambda-collider': args.lambda_collider,
        'query-direction': args.query_direction,
        'query-mc-samples': args.query_mc_samples,
        'query-loss-mode': args.query_loss_mode,
        'query-sampled-n': args.query_sampled_n,
        'query-enum-cap': args.query_enum_cap,
        'query-is-samples': args.query_is_samples,
        'query-grad-route': args.query_grad_route,
        'query-lam-init': args.query_lam_init,
        'query-lam-lr': args.query_lam_lr,
        'query-lam-cap': args.query_lam_cap,
        'query-lam-floor': args.query_lam_floor,
        'query-lam-grow-rate': args.query_lam_grow_rate,
        'nll-constraint-target': args.nll_constraint_target,
        'nll-constraint-target-margin': args.nll_constraint_target_margin,
        'nll-constraint-slack': args.nll_constraint_slack,
        'pre-freeze-nll-constraint-slack': args.pre_freeze_nll_constraint_slack,
        'post-freeze-nll-constraint-slack': args.post_freeze_nll_constraint_slack,
        'nll-constraint-warmup-epochs': args.nll_constraint_warmup_epochs,
        'pre-freeze-lam-mode': args.pre_freeze_lam_mode,
        'post-freeze-lam-mode': args.post_freeze_lam_mode,
        'query-dual-update-freq': args.query_dual_update_freq,
        'query-dual-nll-ema-alpha': args.query_dual_nll_ema_alpha,
        'post-freeze-dual-init': args.post_freeze_dual_init,
        'post-freeze-dual-lr': args.post_freeze_dual_lr,
        'post-freeze-dual-cap': args.post_freeze_dual_cap,
        'pre-freeze-query-lam-init': args.pre_freeze_query_lam_init,
        'pre-freeze-query-lam-min': args.pre_freeze_query_lam_min,
        'pre-freeze-query-lam-decay-epochs': args.pre_freeze_query_lam_decay_epochs,
        'post-freeze-query-lam-init': args.post_freeze_query_lam_init,
        'post-freeze-query-lam-min': args.post_freeze_query_lam_min,
        'post-freeze-query-lam-decay-epochs': args.post_freeze_query_lam_decay_epochs,
        'alternate-w-every-n-steps': args.alternate_w_every_n_steps,
        'w-only-lr': args.w_only_lr,
        'struct-grad': args.struct_grad,
        'reinforce-num-samples': args.reinforce_num_samples,
        'reinforce-baseline-alpha': args.reinforce_baseline_alpha,
        'reinforce-nll-dual-init': args.reinforce_nll_dual_init,
        'reinforce-nll-dual-lr': args.reinforce_nll_dual_lr,
        'reinforce-nll-dual-cap': args.reinforce_nll_dual_cap,
        'reinforce-nll-dual-floor': args.reinforce_nll_dual_floor,
        'reinforce-collider-weight': args.reinforce_collider_weight,
        'order-entropy-bonus': args.order_entropy_bonus,
        'order-entropy-anneal-epochs': args.order_entropy_anneal_epochs,
        'freeze-dag-when-stable': args.freeze_dag_when_stable,
        'freeze-dag-min-epochs': args.freeze_dag_min_epochs,
        'freeze-dag-window': args.freeze_dag_window,
        'freeze-dag-adj-tol': args.freeze_dag_adj_tol,
        'freeze-dag-edge-confidence': args.freeze_dag_edge_confidence,
        'freeze-dag-order-confidence': args.freeze_dag_order_confidence,
        'freeze-dag-penalty-threshold': args.freeze_dag_penalty_threshold,
        'freeze-dag-max-epochs': args.freeze_dag_max_epochs,
        'freeze-dag-nll-slack': args.freeze_dag_nll_slack,
        'query-for-freeze': args.query_for_freeze,
        'post-freeze-max-epochs': args.post_freeze_max_epochs,
        'latent-prior': args.latent_prior,
        'dropout': args.dropout,
        'residual': not args.no_residual,
        'print-loss-every': args.print_loss_every,
        'validation-sample-count': args.validation_sample_count,
        'validation-exact-mc-samples': args.validation_exact_mc_samples,
        'validation-depth': args.validation_depth,
        'print-prob-table-every': args.print_prob_table_every,
        'num-workers': args.num_workers,
        'gradient-clip-val': args.gradient_clip_val,
        'gradient-clip-algorithm': args.gradient_clip_algorithm,
        'rerun': args.rerun,
    }


def get_trial_indices(args):
    trial_arg = str(args.trial).strip()
    normalized_arg = trial_arg.strip('[]').strip()
    if ',' in normalized_arg:
        parts = [part.strip() for part in normalized_arg.split(',') if part.strip()]
        if not parts:
            raise ValueError("--trial list must contain at least one index.")
        indices = [int(part) for part in parts]
        if any(idx < 0 for idx in indices):
            raise ValueError("--trial list indices must be non-negative.")
        return indices

    if trial_arg.startswith('[') and trial_arg.endswith(']'):
        if not normalized_arg:
            raise ValueError("--trial list must contain at least one index.")
        trial_index = int(normalized_arg)
        if trial_index < 0:
            raise ValueError("--trial list indices must be non-negative.")
        return [trial_index]

    trial_count = int(normalized_arg)
    if trial_count < 1:
        raise ValueError("--trial must be at least 1.")
    return list(range(trial_count))


def get_run_seed(args, trial_idx, rerun_idx):
    return args.seed + trial_idx * args.rerun + rerun_idx


def get_data_seed(args, trial_idx):
    return args.synthetic_seed + trial_idx


def get_run_name(args, trial_idx, rerun_idx):
    residual_tag = 'noresidual' if args.no_residual else 'residual'
    post_freeze_lr = args.post_freeze_lr if args.post_freeze_lr is not None else args.lr / 10.0
    return '{}-{}-r={}-layers={}-mask-structure={}-dagma_s={}-lambda_dag={}-lambda_l1={}-clip_val={}-mask_init={}-gate_floor={}-post_freeze_lr={}-plateau_factor={}-plateau_patience={}-{}'.format(
        args.graph,
        trial_idx,
        rerun_idx,
        args.num_layers,
        args.mask_structure,
        args.dagma_s,
        args.lambda_dag,
        args.lambda_l1,
        args.gradient_clip_val,
        args.mask_init_logit,
        args.gate_floor,
        post_freeze_lr,
        args.post_freeze_plateau_factor,
        args.post_freeze_plateau_patience,
        residual_tag,
    )


def merge_experiment_reports(exp_dir):
    merged_runs = []
    if not os.path.isdir(exp_dir):
        return merged_runs

    for run_name in sorted(os.listdir(exp_dir)):
        run_dir = os.path.join(exp_dir, run_name)
        if not os.path.isdir(run_dir):
            continue

        results_path = os.path.join(run_dir, 'results.json')
        hyperparams_path = os.path.join(run_dir, 'hyperparams.json')
        best_kl_path = os.path.join(run_dir, 'best_kl_summary.json')

        if not os.path.exists(results_path):
            continue

        with open(results_path, 'r') as fp:
            results = json.load(fp)

        hyperparams = None
        if os.path.exists(hyperparams_path):
            with open(hyperparams_path, 'r') as fp:
                hyperparams = json.load(fp)

        best_kl_summary = None
        if os.path.exists(best_kl_path):
            with open(best_kl_path, 'r') as fp:
                best_kl_summary = json.load(fp)

        merged_runs.append({
            'run_name': run_name,
            'trial': results.get('trial'),
            'rerun': results.get('rerun'),
            'results': results,
            'hyperparams': hyperparams,
            'best_kl_summary': best_kl_summary,
        })

    with open(os.path.join(exp_dir, 'merged_metrics.json'), 'w') as fp:
        json.dump({'runs': merged_runs}, fp, indent=2)

    return merged_runs


def load_dataset(args, trial_idx):
    """Load (or generate) the binary training table for ``args.graph``.

    Returns a tuple ``(data, variable_names, ground_truth_query_bounds)``
    where ``ground_truth_query_bounds`` is either ``None`` (caller falls
    back to recomputing from the empirical joint) or a dict in the
    ``compute_query_bounds`` schema loaded directly from the dataset's
    metadata file. We prefer the metadata version because it carries the
    population-level bound for the DGP rather than a finite-sample
    estimate.
    """
    graph_config = get_graph_config(args.graph)
    if args.validation_depth is None:
        args.validation_depth = graph_config.num_variables
    if args.validation_depth != graph_config.num_variables:
        raise ValueError(
            "--validation-depth {} does not match graph '{}' which has {} variables.".format(
                args.validation_depth, args.graph, graph_config.num_variables))

    # --paper-bound-dataset-dim defaults to --dim. If both are set explicitly
    # they must agree -- otherwise the model would be built with one feature
    # layout and the data would be loaded for another.
    if args.paper_bound_dataset_dim is None:
        args.paper_bound_dataset_dim = int(args.dim)
    elif int(args.paper_bound_dataset_dim) != int(args.dim):
        raise ValueError(
            "--paper-bound-dataset-dim={} disagrees with --dim={}; either"
            " omit one or set both to the same value.".format(
                args.paper_bound_dataset_dim, args.dim))

    if args.load_paper_bound_dataset:
        if args.data_path is not None:
            raise ValueError("--load-paper-bound-dataset cannot be combined with --data-path.")
        data, variable_names = load_paper_bound_dataset(
            args.synthetic_rows,
            args.graph,
            trial_idx,
            dim=args.paper_bound_dataset_dim,
            root=args.paper_bound_dataset_root,
        )
        if args.train_subsample is not None and args.train_subsample > 0:
            cap = int(args.train_subsample)
            if cap < data.shape[0]:
                rank_zero_info(
                    "[--train-subsample] truncating loaded data {} rows -> {} rows".format(
                        data.shape[0], cap))
                data = data[:cap]
        # Pull precomputed ground-truth bounds out of the dataset's metadata
        # so the pipeline does not have to re-estimate them from the joint.
        do_dict = _parse_named_var_val_pairs(args.query_do)
        q_dict = _parse_named_var_val_pairs(args.query_target)
        gt_bounds = None
        if do_dict and q_dict:
            try:
                gt_bounds = load_paper_bound_ground_truth(
                    args.synthetic_rows,
                    args.graph,
                    trial_idx,
                    dim=args.paper_bound_dataset_dim,
                    root=args.paper_bound_dataset_root,
                    do_vars=do_dict,
                    query_vars=q_dict,
                )
            except (FileNotFoundError, KeyError, ValueError) as exc:
                rank_zero_info(
                    "Could not load metadata bounds for graph={} trial={}: {}."
                    " Falling back to empirical-joint recomputation.".format(
                        args.graph, trial_idx, exc))
                gt_bounds = None
        return data, variable_names, gt_bounds

    if args.data_path is not None:
        data, variable_names = load_binary_table(args.data_path)
        return data, variable_names, None

    data, variable_names = make_synthetic_binary_table(
        args.synthetic_rows,
        args.graph,
        seed=get_data_seed(args, trial_idx),
        regions=args.synthetic_regions,
        c2_scale=args.synthetic_c2_scale,
        min_state_prob=args.synthetic_min_state_prob,
        min_query_bound_gap=args.synthetic_min_query_bound_gap,
        min_pairwise_candidate_gap=args.synthetic_min_pairwise_candidate_gap,
        min_cond_adjusted_gap=args.synthetic_min_cond_adjusted_gap,
        min_marginal_separation=args.synthetic_min_marginal_separation,
        max_resample_attempts=args.synthetic_max_resample_attempts,
        bound_gap_do_vars=_parse_named_var_val_pairs(args.query_do),
        bound_gap_query_vars=_parse_named_var_val_pairs(args.query_target),
    )
    return data, variable_names, None


def make_trainer(output_dir, monitor, max_epochs, patience, gpu, fast_dev_run,
                 gradient_clip_val, gradient_clip_algorithm,
                 check_val_every_n_epoch=1, log_every_n_steps=1,
                 post_freeze_monitor='val_post_freeze_exact_kl'):
    class PostFreezeExactCheckpoint(pl.Callback):
        def __init__(self, dirpath, monitor='val_post_freeze_exact_kl', filename='best-post-freeze-exact.ckpt'):
            super().__init__()
            self.monitor = monitor
            self.best_model_score = None
            self.best_model_path = ''
            self._target_path = os.path.join(dirpath, filename)

        def _maybe_save(self, trainer, pl_module):
            if getattr(trainer, 'sanity_checking', False):
                return
            current = trainer.callback_metrics.get(self.monitor)
            if current is None or not getattr(pl_module, 'dag_frozen', False):
                return
            if isinstance(current, T.Tensor):
                if current.numel() != 1 or not T.isfinite(current):
                    return
                current_value = float(current.detach().cpu())
            else:
                current_value = float(current)
                if not T.isfinite(T.tensor(current_value)):
                    return

            if self.best_model_score is None or current_value < self.best_model_score:
                trainer.save_checkpoint(self._target_path)
                self.best_model_score = current_value
                self.best_model_path = self._target_path
                rank_zero_info(
                    "saved post-freeze exact checkpoint to {} with {}={:.6f}".format(
                        self._target_path,
                        self.monitor,
                        current_value,
                    )
                )

        def on_validation_end(self, trainer, pl_module):
            self._maybe_save(trainer, pl_module)

    class PostFreezeEarlyStopping(pl.Callback):
        """Early stopping that only activates after the DAG is frozen."""

        def __init__(self, monitor, patience, mode='min'):
            super().__init__()
            self.monitor = monitor
            self.patience = patience
            self.mode = mode
            self.best_score = None
            self.wait_count = 0

        def _is_improvement(self, current):
            if self.best_score is None:
                return True
            if self.mode == 'min':
                return current < self.best_score
            return current > self.best_score

        def on_validation_end(self, trainer, pl_module):
            if not getattr(pl_module, 'dag_frozen', False):
                return
            current = trainer.callback_metrics.get(self.monitor)
            if current is None:
                return
            if isinstance(current, T.Tensor):
                current = float(current.detach().cpu())
            if not T.isfinite(T.tensor(current)):
                return
            if self._is_improvement(current):
                self.best_score = current
                self.wait_count = 0
            else:
                self.wait_count += 1
                if self.wait_count >= self.patience:
                    trainer.should_stop = True

    best_monitor = 'val_post_freeze_exact_kl' if monitor == 'val_sample_kl' else monitor
    checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=os.path.join(output_dir, 'checkpoints'),
        filename='best',
        monitor=best_monitor,
        mode='min',
        save_top_k=1,
    )
    post_freeze_exact_checkpoint = None
    callbacks = [checkpoint]
    if monitor != 'train_loss':
        post_freeze_exact_checkpoint = PostFreezeExactCheckpoint(
            dirpath=os.path.join(output_dir, 'checkpoints'),
            monitor=post_freeze_monitor,
        )
        callbacks.append(post_freeze_exact_checkpoint)

    if not fast_dev_run:
        if monitor == 'train_loss':
            callbacks.append(pl.callbacks.EarlyStopping(
                monitor=monitor,
                patience=patience,
                mode='min',
                check_on_train_epoch_end=True,
            ))
        else:
            callbacks.append(PostFreezeEarlyStopping(
                monitor='val_exact_kl',
                patience=patience,
                mode='min',
            ))

    trainer_kwargs = {
        'callbacks': callbacks,
        'default_root_dir': output_dir,
        'logger': pl.loggers.TensorBoardLogger(os.path.join(output_dir, 'logs')),
        'log_every_n_steps': int(log_every_n_steps),
        'check_val_every_n_epoch': int(check_val_every_n_epoch),
        'max_epochs': max_epochs,
        'fast_dev_run': fast_dev_run,
    }
    if gradient_clip_val > 0:
        trainer_kwargs['gradient_clip_val'] = gradient_clip_val
        trainer_kwargs['gradient_clip_algorithm'] = gradient_clip_algorithm
    if gpu is not None:
        configure_trainer_gpu_by_index(trainer_kwargs, gpu)

    return pl.Trainer(**trainer_kwargs), checkpoint, post_freeze_exact_checkpoint


def _run_single_direction(args, direction, train_data, val_data, variable_names,
                          ground_truth_prob_table, ground_truth_query_bounds,
                          output_dir, trial_idx, rerun_idx,
                          trial_position, total_trials):
    """Train and evaluate a single model with a given query direction.

    Returns a dict of results collected from training.
    """
    run_seed = get_run_seed(args, trial_idx, rerun_idx)
    pl.seed_everything(run_seed)

    hyperparams = build_hyperparams(args)
    hyperparams['trial'] = int(trial_idx)
    hyperparams['rerun_index'] = int(rerun_idx)
    hyperparams['num-trials'] = int(total_trials)
    hyperparams['query-do-values'] = _parse_var_val_pairs(args.query_do, variable_names)
    hyperparams['query-target-values'] = _parse_var_val_pairs(args.query_target, variable_names)
    hyperparams['query-direction'] = direction

    sub_dir = os.path.join(output_dir, direction) if args.query_direction == 'both' else output_dir
    os.makedirs(sub_dir, exist_ok=True)

    model = PAGPipeline(
        train_data=train_data,
        val_data=val_data,
        variable_names=variable_names,
        ground_truth_prob_table=ground_truth_prob_table,
        ground_truth_query_bounds=ground_truth_query_bounds,
        hyperparams=hyperparams,
    )

    # Monitor for ModelCheckpoint / EarlyStopping:
    #   * --parent-adj : NLL is the only meaningful selection metric (KL on
    #                    a 2^N joint is meaningless; per-var marginal KL
    #                    is logged as a diagnostic only). Use val_nll
    #                    (lower-is-better).
    #   * --dim > 1    : same -- empirical-joint KL paths are skipped at
    #                    high-dim, so use val_nll.
    #   * default      : val_sample_kl (or train_loss when val_data
    #                    missing) -- the historical small-graph behavior.
    if args.parent_adj or args.dim > 1:
        monitor = 'val_nll' if val_data is not None else 'train_nll'
    else:
        monitor = 'val_sample_kl' if val_data is not None else 'train_loss'
    trainer, checkpoint, post_freeze_exact_checkpoint = make_trainer(
        output_dir=sub_dir,
        monitor=monitor,
        max_epochs=args.max_epochs,
        patience=args.patience,
        gpu=args.gpu,
        fast_dev_run=args.fast_dev_run,
        gradient_clip_val=args.gradient_clip_val,
        gradient_clip_algorithm=args.gradient_clip_algorithm,
        check_val_every_n_epoch=args.check_val_every_n_epoch,
        log_every_n_steps=args.log_every_n_steps,
        # Without the joint table there is no exact KL, so the post-freeze
        # checkpoint tracks the same metric as best.ckpt.
        post_freeze_monitor=(monitor if ground_truth_prob_table is None
                             else 'val_post_freeze_exact_kl'),
    )

    print("=== Trial {} rerun {} direction={} ({}/{}) ===".format(
        trial_idx, rerun_idx, direction, trial_position + 1, total_trials * args.rerun))
    if ground_truth_prob_table is not None:
        print("Ground truth probability table:\n{}".format(ground_truth_prob_table.to_string(index=False)))
    else:
        print("Ground truth probability table: skipped (high-dim run, dim={}).".format(args.dim))

    if args.load_checkpoint is not None:
        load_path = os.path.abspath(args.load_checkpoint)
        if not os.path.isfile(load_path):
            raise FileNotFoundError(
                "--load-checkpoint path does not exist: {}".format(load_path))
        rank_zero_info("[--load-checkpoint] loading weights from: {}".format(load_path))
        state = T.load(load_path, map_location='cpu', weights_only=False)
        sd = state['state_dict'] if isinstance(state, dict) and 'state_dict' in state else state
        # Filter to only keys whose shapes match the current model.
        # PyTorch's strict=False ignores missing/unexpected keys but STILL
        # raises on shape mismatch. We pre-filter so a different-arch
        # checkpoint loads only the architecture-independent tensors
        # (candidate_logits, edge_logits, hard masks) and leaves the
        # rest at random init.
        own_sd = model.state_dict()
        compatible = {}
        skipped_shape = []
        for k, v in sd.items():
            if k in own_sd and own_sd[k].shape == v.shape:
                compatible[k] = v
            elif k in own_sd:
                skipped_shape.append((k, tuple(v.shape), tuple(own_sd[k].shape)))
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        rank_zero_info(
            "[--load-checkpoint] loaded {} / {} ckpt tensors;"
            " {} shape-mismatched (kept random init);"
            " {} missing in ckpt; {} unexpected".format(
                len(compatible), len(sd), len(skipped_shape),
                len(missing), len(unexpected)))
        if skipped_shape:
            preview = ", ".join("{} (ckpt {} vs model {})".format(*t)
                                 for t in skipped_shape[:3])
            rank_zero_info("[--load-checkpoint] sample shape-mismatch: {}".format(preview))

    trainer.fit(model)

    best_path = checkpoint.best_model_path
    best_post_freeze_exact_path = ''
    best_post_freeze_exact_score = None
    if post_freeze_exact_checkpoint is not None:
        best_post_freeze_exact_path = post_freeze_exact_checkpoint.best_model_path
        best_post_freeze_exact_score = post_freeze_exact_checkpoint.best_model_score

    query_metric_keys = [
        'val_exact_query_prob', 'val_sampled_query_prob',
        'val_sampled_query_max', 'val_sampled_query_min',
        'val_exact_table_query_max', 'val_exact_table_query_min',
        'val_gt_query_max', 'val_gt_query_min',
    ]

    def _extract_metric(key):
        val = trainer.callback_metrics.get(key)
        if val is None:
            return None
        return float(val.detach().cpu()) if hasattr(val, 'detach') else float(val)

    def _save_internal_state():
        return {
            'best_val_sample_kl': model.best_val_sample_kl,
            'best_val_sample_epoch': model.best_val_sample_epoch,
            'best_sampled_table': None if model.best_sampled_table is None else model.best_sampled_table.copy(),
            'best_adjacency': None if model.best_adjacency is None else model.best_adjacency.clone(),
        }

    def _restore_internal_state(saved):
        model.best_val_sample_kl = saved['best_val_sample_kl']
        model.best_val_sample_epoch = saved['best_val_sample_epoch']
        model.best_sampled_table = saved['best_sampled_table']
        model.best_adjacency = saved['best_adjacency']

    def _load_and_validate(ckpt_path, label):
        state = T.load(ckpt_path, map_location='cpu')
        model.load_state_dict(state['state_dict'])
        print("Loaded {} adjacency matrix:\n{}".format(label, model.model.get_observed_adjacency().detach().cpu()))
        saved = _save_internal_state()
        val_metrics = None
        if val_data is not None:
            outputs = trainer.validate(model=model, dataloaders=model.val_dataloader(), verbose=False)
            if outputs:
                val_metrics = outputs[0]
        metrics = {key: _extract_metric(key) for key in query_metric_keys}
        metrics['val_sample_kl'] = _extract_metric('val_sample_kl')
        metrics['val_exact_kl'] = _extract_metric('val_exact_kl')
        metrics['val_exact_total_mass'] = _extract_metric('val_exact_total_mass')
        metrics['val_exact_cross_entropy'] = _extract_metric('val_exact_cross_entropy')
        metrics['val_post_freeze_exact_kl'] = _extract_metric('val_post_freeze_exact_kl')
        metrics['val_loss'] = _extract_metric('val_loss')
        _restore_internal_state(saved)
        return val_metrics, metrics

    # --- finalvalidation_result.json from best.ckpt ---
    final_val_metrics = None
    # Without the joint table best.ckpt is picked on NLL over ALL epochs and
    # may predate the freeze, i.e. hold no committed DAG to evaluate the
    # query under. Report the best post-freeze checkpoint in that case.
    if ground_truth_prob_table is None and best_post_freeze_exact_path:
        best_path = best_post_freeze_exact_path
    if best_path:
        final_val_metrics, final_query_metrics = _load_and_validate(
            best_path, os.path.basename(best_path))
    else:
        final_query_metrics = {key: None for key in query_metric_keys}
        for k in ['val_sample_kl', 'val_exact_kl', 'val_exact_total_mass',
                   'val_exact_cross_entropy', 'val_post_freeze_exact_kl', 'val_loss']:
            final_query_metrics[k] = None

    train_loss = trainer.callback_metrics.get('train_loss')
    final_results = {
        'train_rows': int(train_data.shape[0]),
        'val_rows': 0 if val_data is None else int(val_data.shape[0]),
        'graph': args.graph,
        'trial': int(trial_idx),
        'rerun': int(rerun_idx),
        'num_reruns': int(args.rerun),
        'num_trials': int(total_trials),
        'seed': int(get_run_seed(args, trial_idx, rerun_idx)),
        'data_seed': int(get_data_seed(args, trial_idx)),
        'num_variables': int(train_data.shape[1]),
        'variable_names': variable_names,
        'ground_truth_prob_table': (None if ground_truth_prob_table is None
                                    else ground_truth_prob_table.to_dict(orient='records')),
        'query_direction': direction,
        'initial_adjacency_matrix': model.initial_adjacency.tolist(),
        'best_checkpoint': best_path,
        'best_post_freeze_exact_checkpoint': best_post_freeze_exact_path or None,
        'best_post_freeze_exact_score': best_post_freeze_exact_score,
        'dag_frozen_epoch': (int(model.dag_frozen_epoch)
                             if model.dag_frozen_epoch is not None else None),
        'loaded_best_adjacency_matrix': model.model.get_observed_adjacency().detach().cpu().tolist(),
        'final_train_loss': None if train_loss is None else float(train_loss.detach().cpu()),
        'final_val_loss': final_query_metrics.get('val_loss'),
        'final_val_sample_kl': final_query_metrics.get('val_sample_kl'),
        'final_val_exact_kl': final_query_metrics.get('val_exact_kl'),
        'final_val_exact_total_mass': final_query_metrics.get('val_exact_total_mass'),
        'final_val_exact_cross_entropy': final_query_metrics.get('val_exact_cross_entropy'),
        'final_val_post_freeze_exact_kl': final_query_metrics.get('val_post_freeze_exact_kl'),
    }
    for key in query_metric_keys:
        final_results[key] = final_query_metrics.get(key)

    with open(os.path.join(sub_dir, 'finalvalidation_result.json'), 'w') as fp:
        json.dump(final_results, fp, indent=2)
    with open(os.path.join(sub_dir, 'hyperparams.json'), 'w') as fp:
        json.dump(hyperparams, fp, indent=2)

    # --- best_result.json from best-post-freeze-exact.ckpt ---
    best_result = model.get_best_kl_summary()
    if best_result is not None:
        best_result['dag_frozen_epoch'] = (int(model.dag_frozen_epoch)
                                           if model.dag_frozen_epoch is not None else None)
    if best_result is not None and best_post_freeze_exact_path:
        best_val_metrics, best_query_metrics = _load_and_validate(
            best_post_freeze_exact_path, 'best-post-freeze-exact.ckpt')
        if best_val_metrics is not None:
            best_result['best_val_loss'] = float(best_val_metrics['val_loss'])
            best_result['best_val_nll'] = float(best_val_metrics['val_nll'])
            best_result['best_val_dag_penalty'] = float(best_val_metrics['val_dag_penalty'])
            if 'val_exact_kl' in best_val_metrics:
                best_result['best_val_exact_kl'] = float(best_val_metrics['val_exact_kl'])
            if 'val_exact_total_mass' in best_val_metrics:
                best_result['best_val_exact_total_mass'] = float(best_val_metrics['val_exact_total_mass'])
            if 'val_exact_cross_entropy' in best_val_metrics:
                best_result['best_val_exact_cross_entropy'] = float(best_val_metrics['val_exact_cross_entropy'])
        for key in query_metric_keys:
            best_result[key] = best_query_metrics.get(key)
        best_result['best_checkpoint_used'] = best_post_freeze_exact_path
        with open(os.path.join(sub_dir, 'best_result.json'), 'w') as fp:
            json.dump(best_result, fp, indent=2)

    return final_results, best_result


def run_trial(args, trial_idx, rerun_idx, trial_position, total_trials):
    output_dir = os.path.join('out', args.name, args.graph, 'trial={}'.format(trial_idx), str(rerun_idx))
    if args.skip_existing and os.path.exists(os.path.join(output_dir, 'finalvalidation_result.json')):
        print("Skipping trial={} rerun={} (already exists: {})".format(trial_idx, rerun_idx, output_dir))
        return

    run_seed = get_run_seed(args, trial_idx, rerun_idx)
    data_seed = get_data_seed(args, trial_idx)

    # Seed the global RNG with data_seed while we build the synthetic dataset.
    # CTM's region structure uses its own numpy RandomState, but the exogenous
    # U samples go through torch's global RNG. Pinning the global RNG to
    # data_seed (which is constant across reruns of a trial) guarantees every
    # rerun sees the identical underlying dataset; otherwise the data-resample
    # loop can land on a completely different DGP across reruns.
    pl.seed_everything(data_seed)
    data, variable_names, ground_truth_query_bounds = load_dataset(args, trial_idx)

    # Switch to run_seed for everything downstream: train/val split, model
    # weight init, batch shuffling, REINFORCE sampling, etc. This keeps reruns
    # stochastically distinct while the underlying data stays fixed per trial.
    pl.seed_everything(run_seed)
    train_data, val_data = split_binary_table(data, val_fraction=args.val_frac, seed=run_seed)
    # At high-dim the table is keyed on per-coord column names (X, Y,
    # Z_0, ..., Z_{d-1}) so it can hold a (samples, total_feature_dim)
    # binary tensor. The same v_sizes is later passed when the validation
    # path turns model samples into a comparable empirical table.
    v_sizes_for_data = _v_sizes_from_dim(args.graph, args.dim)
    # Skip the empirical-joint table for large graphs (e.g. barley with 48
    # binary vars -> 2^48 states) and for --parent-adj graphs, where the
    # joint table is meaningless and validation switches to per-variable
    # marginal KL instead. Threshold at 12 coords (4096 states) keeps it
    # cheap at chain/backdoor/square/four_clique while skipping barley.
    total_coords_for_data = sum(v_sizes_for_data.values())
    if args.parent_adj or total_coords_for_data > 12:
        ground_truth_prob_table = None
    else:
        ground_truth_prob_table = binary_table_probability_table(
            data, variable_names, v_sizes=v_sizes_for_data)

    os.makedirs(output_dir, exist_ok=True)
    T.save({
        'data': data.cpu(),
        'train_data': train_data.cpu(),
        'val_data': None if val_data is None else val_data.cpu(),
        'columns': variable_names,
        'graph': args.graph,
        'trial': int(trial_idx),
        'rerun': int(rerun_idx),
        'seed': int(run_seed),
        'data_seed': int(data_seed),
    }, os.path.join(output_dir, 'data.pt'))

    if args.verbose:
        print("Training rows:", train_data.shape[0])
        print("Validation rows:", 0 if val_data is None else val_data.shape[0])
        print("Variables:", variable_names)
        print("Run seed:", run_seed)
        print("Data seed:", data_seed)

    if args.query_direction == 'both':
        directions = ['maximize', 'minimize']
    else:
        directions = [args.query_direction]

    all_final = {}
    all_best = {}
    for direction in directions:
        final_results, best_result = _run_single_direction(
            args, direction, train_data, val_data, variable_names,
            ground_truth_prob_table, ground_truth_query_bounds,
            output_dir, trial_idx, rerun_idx,
            trial_position, total_trials,
        )
        if args.query_direction == 'both':
            prefix = 'max' if direction == 'maximize' else 'min'
            for k, v in final_results.items():
                all_final['{}_{}'.format(prefix, k)] = v
            if best_result is not None:
                for k, v in best_result.items():
                    all_best['{}_{}'.format(prefix, k)] = v
        else:
            all_final = final_results
            all_best = best_result if best_result is not None else {}

    with open(os.path.join(output_dir, 'finalvalidation_result.json'), 'w') as fp:
        json.dump(all_final, fp, indent=2)
    if all_best:
        with open(os.path.join(output_dir, 'best_result.json'), 'w') as fp:
            json.dump(all_best, fp, indent=2)


def _quarantine_failed_run(args, trial_idx, rerun_idx, exc_text):
    """Move the failed run's output dir under errors/ and write a traceback."""
    import shutil
    import time
    src_dir = os.path.join('out', args.name, args.graph,
                           'trial={}'.format(trial_idx), str(rerun_idx))
    err_root = os.path.join('out', args.name, args.graph, 'errors')
    os.makedirs(err_root, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    dst_dir = os.path.join(err_root,
                           'trial={}_rerun={}_{}'.format(trial_idx, rerun_idx, stamp))
    if os.path.isdir(src_dir):
        try:
            shutil.move(src_dir, dst_dir)
        except Exception as move_exc:
            os.makedirs(dst_dir, exist_ok=True)
            with open(os.path.join(dst_dir, 'move_error.txt'), 'w') as fp:
                fp.write(str(move_exc))
    else:
        os.makedirs(dst_dir, exist_ok=True)
    with open(os.path.join(dst_dir, 'traceback.txt'), 'w') as fp:
        fp.write(exc_text)
    rank_zero_info("on-error=continue: quarantined failed run to {}".format(dst_dir))


def main():
    import traceback
    args = parse_args()
    if args.rerun < 1:
        raise ValueError("--rerun must be at least 1.")
    # Deterministic data routing: barley uses the joint-intervention
    # dataset shipped under dat/barley-multi (do={sort=0, saatid=0},
    # outcome=protein=1). The barley GraphConfig declares both 'sort' and
    # 'saatid' as intervention vars, so the single-intervention barley
    # folder (dat/paper_bound_datasets/.../graph=barley-...) does not
    # match. Force the root override here when --paper-bound-dataset-root
    # is unset so callers don't have to remember the path.
    if (args.load_paper_bound_dataset
            and args.graph == 'barley'
            and args.paper_bound_dataset_root is None):
        barley_root = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', 'dat', 'barley-multi'))
        if not os.path.isdir(barley_root):
            raise FileNotFoundError(
                "barley graph requires dat/barley-multi (joint do=sort,saatid"
                " dataset). Symlink /local/eb/yushupan/pag-ncm-markovian-dat/"
                "barley-multi -> dat/barley-multi or pass"
                " --paper-bound-dataset-root explicitly. Looked at: {}".format(
                    barley_root))
        args.paper_bound_dataset_root = barley_root
        rank_zero_info(
            "[barley] auto-routing --paper-bound-dataset-root -> {}".format(
                barley_root))
    # --parent-adj samples Pa(x) only for the graph's intervention_vars, so
    # the query must intervene on exactly those (e.g. 'genes_dox' pairs
    # with --query-do X=...); any other do-variable would be evaluated
    # under an arbitrary fixed orientation.
    if args.parent_adj and args.query_do:
        pa_cfg = get_graph_config(args.graph).parent_adj_config
        do_names = set(_parse_named_var_val_pairs(args.query_do))
        if pa_cfg is not None and do_names != set(pa_cfg.intervention_vars):
            raise ValueError(
                "--query-do intervenes on {} but graph '{}' samples parent sets"
                " for {}.".format(sorted(do_names), args.graph,
                                  list(pa_cfg.intervention_vars)))
    trial_indices = get_trial_indices(args)
    total_trials = len(trial_indices)
    failed = []
    for trial_position, trial_idx in enumerate(trial_indices):
        for rerun_idx in range(args.rerun):
            try:
                run_trial(args, trial_idx, rerun_idx,
                          trial_position * args.rerun + rerun_idx, total_trials)
            except Exception:
                if args.on_error == 'raise':
                    raise
                tb = traceback.format_exc()
                rank_zero_info(
                    "on-error=continue: trial={} rerun={} failed; moving output to errors/ and continuing.\n{}".format(
                        trial_idx, rerun_idx, tb))
                _quarantine_failed_run(args, trial_idx, rerun_idx, tb)
                failed.append((trial_idx, rerun_idx))
    if failed:
        rank_zero_info("on-error=continue summary: {} run(s) failed: {}".format(
            len(failed), failed))



if __name__ == '__main__':
    main()
