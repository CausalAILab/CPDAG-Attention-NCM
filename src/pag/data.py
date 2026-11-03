import json
import os

import numpy as np
import pandas as pd
import torch as T
from torch.utils.data import Dataset

from src.ds.causal_graph import CausalGraph
from src.scm.ctm import CTM

from .graphs import get_graph_config, is_supported_graph


def _validate_binary_tensor(data: T.Tensor, path=None):
    if data.ndim != 2:
        raise ValueError("Expected a 2D binary table, got shape {} from {}.".format(tuple(data.shape), path))
    if data.numel() == 0:
        raise ValueError("Binary table is empty{}.".format("" if path is None else " at {}".format(path)))
    if not T.all((data == 0) | (data == 1)):
        raise ValueError("Binary table must only contain 0/1 values{}.".format(
            "" if path is None else " at {}".format(path)))


def _to_binary_tensor(data):
    if isinstance(data, T.Tensor):
        tensor = data.clone().detach()
    else:
        tensor = T.as_tensor(data)

    if tensor.dtype == T.bool:
        tensor = tensor.long()
    elif tensor.dtype.is_floating_point:
        tensor = tensor.round().long()
    else:
        tensor = tensor.long()

    return tensor


def _full_support_probability_table(data, columns):
    tensor = _to_binary_tensor(data).cpu()
    _validate_binary_tensor(tensor)
    if tensor.shape[1] != len(columns):
        raise ValueError("data has {} columns, expected {}.".format(
            tensor.shape[1], len(columns)))

    n_vars = tensor.shape[1]
    bit_values = T.tensor([0, 1])
    combos = T.cartesian_prod(*([bit_values] * n_vars)).reshape(-1, n_vars).long()
    weights = T.tensor([2 ** (n_vars - 1 - i) for i in range(n_vars)], dtype=T.long)
    combo_ids = (combos * weights).sum(dim=1)
    sample_ids = (tensor.long() * weights).sum(dim=1)
    counts = T.bincount(sample_ids, minlength=2 ** n_vars).float()
    probs = counts / counts.sum()

    df = pd.DataFrame(combos.numpy(), columns=[str(col) for col in columns])
    df['P(V)'] = probs.numpy()
    df['_combo_id'] = combo_ids.numpy()
    return df.sort_values('_combo_id').drop(columns=['_combo_id']).reset_index(drop=True)


def _torch_load(path):
    try:
        return T.load(path, weights_only=True)
    except TypeError:
        return T.load(path)


def _default_query(columns):
    """Default ``do(X)`` / query ``Y`` pair when none is specified."""
    name_to_idx = {str(c).upper(): i for i, c in enumerate(columns)}
    if 'X' in name_to_idx and 'Y' in name_to_idx:
        return {'X': 1.0}, {'Y': 1.0}
    return {str(columns[0]): 1.0}, {str(columns[-1]): 1.0}


def _query_bound_gap(prob_table, columns, do_vars=None, query_vars=None, graph='chain'):
    if do_vars is None and query_vars is None:
        do_vars, query_vars = _default_query(columns)
    elif do_vars is None or query_vars is None:
        raise ValueError("bound-gap filtering requires both do_vars and query_vars, or neither.")

    bounds = compute_query_bounds(
        prob_table,
        do_vars=do_vars,
        query_vars=query_vars,
        variable_names=columns,
        graph=graph,
    )
    return bounds['upper'] - bounds['lower'], bounds


def _bound_candidate_values(bounds):
    """Return the candidate values used to form the GT bound interval.

    For chain (``bound_kind='conditional'``) there are two candidates
    (P(target) and P(target | do_var)); for backdoor (``bound_kind=
    'backdoor_adjustment'``) there is also the back-door adjusted estimate.
    For square (``bound_kind='multi_backdoor_adjustment'``) the candidate
    set is {P(target | do_var)} ∪ {p_adjusted_<VAR> for each adjustment
    variable}; the marginal P(target) is excluded by spec, but if it is
    still present in ``bounds`` we include it for filter convenience (the
    filters compute pairwise gaps over whatever candidates exist).
    """
    candidates = []
    if bounds.get('p_marginal') is not None:
        candidates.append(float(bounds['p_marginal']))
    if bounds.get('p_conditional') is not None:
        candidates.append(float(bounds['p_conditional']))
    if bounds.get('p_adjusted') is not None:
        candidates.append(float(bounds['p_adjusted']))
    by_var = bounds.get('p_adjusted_by_var')
    if isinstance(by_var, dict):
        for v in by_var.values():
            if v is not None:
                candidates.append(float(v))
    return candidates


def _min_pairwise_gap(values):
    if len(values) < 2:
        return float('inf')
    gap = float('inf')
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            d = abs(values[i] - values[j])
            if d < gap:
                gap = d
    return gap


def _load_pt_like(path):
    loaded = _torch_load(path)
    if isinstance(loaded, dict):
        if 'data' in loaded:
            data = loaded['data']
            columns = loaded.get('columns')
        else:
            first_key = next(iter(loaded))
            data = loaded[first_key]
            columns = loaded.get('columns')
    else:
        data = loaded
        columns = None
    return data, columns


def load_binary_table(path):
    ext = os.path.splitext(path)[1].lower()
    columns = None

    if ext == '.csv':
        df = pd.read_csv(path)
        columns = list(df.columns)
        data = df.to_numpy()
    elif ext == '.npy':
        data = np.load(path)
    elif ext == '.npz':
        loaded = np.load(path)
        if 'data' in loaded:
            data = loaded['data']
        else:
            first_key = loaded.files[0]
            data = loaded[first_key]
        if 'columns' in loaded:
            columns = [str(v) for v in loaded['columns'].tolist()]
    elif ext in {'.pt', '.pth'}:
        data, columns = _load_pt_like(path)
    else:
        raise ValueError("Unsupported data format '{}'. Use csv, npy, npz, pt, or pth.".format(ext))

    tensor = _to_binary_tensor(data)
    _validate_binary_tensor(tensor, path=path)

    if columns is None:
        columns = ["v{}".format(i) for i in range(tensor.shape[1])]
    elif len(columns) != tensor.shape[1]:
        raise ValueError("Column count does not match table width for {}.".format(path))

    return tensor.float(), [str(col) for col in columns]


def _load_dict_binary_table(dat, preferred_columns=None):
    if preferred_columns is None:
        preferred_columns = ["X", "Y", "Z"]
    # Case-insensitive match: build lookup of dat keys by uppercase. The
    # graph configs use uppercase variable names but stored data dicts
    # often use lowercase (e.g. barley_dat.th). Returned column names use
    # the dat-dict's original case so downstream metadata lookups (which
    # were written against the data) keep working.
    upper_to_actual = {str(k).upper(): k for k in dat.keys()}
    matched = []
    for col in preferred_columns:
        if col in dat:
            matched.append(col)
        elif str(col).upper() in upper_to_actual:
            matched.append(upper_to_actual[str(col).upper()])
    columns = matched
    if not columns:
        columns = list(dat.keys())
    if not columns:
        raise ValueError("Binary table dictionary is empty.")

    tensors = []
    n_rows = None
    for col in columns:
        tensor = _to_binary_tensor(dat[col])
        if tensor.ndim == 1:
            tensor = tensor.reshape(-1, 1)
        if n_rows is None:
            n_rows = tensor.shape[0]
        elif tensor.shape[0] != n_rows:
            raise ValueError("Column '{}' has inconsistent row count.".format(col))
        tensors.append(tensor)

    table = T.cat(tensors, dim=1)
    _validate_binary_tensor(table)
    return table.float(), [str(col) for col in columns]


def _dataset_name(graph_name):
    """On-disk dataset name for a graph (several configs may share one)."""
    if is_supported_graph(graph_name):
        return get_graph_config(graph_name).dataset_name
    return graph_name


def _load_paper_bound_data_file(dataset_dir, graph_name):
    # Look up the graph's canonical variable_names so that dict-shaped data
    # files (which have one tensor per variable) get loaded with columns in
    # the order the rest of the pipeline expects. Without this the loader
    # falls back to the legacy default ['X', 'Y', 'Z'] which silently drops
    # extra variables (e.g. W in the square graph).
    if is_supported_graph(graph_name):
        preferred_columns = list(get_graph_config(graph_name).variable_names)
    else:
        preferred_columns = None
    candidates = [
        "{}_dat.th".format(_dataset_name(graph_name)),
        "data.pt", "data.pth", "data.csv", "data.npy", "data.npz",
        "dat.pt", "dat.pth", "dat.th",
    ]
    for filename in candidates:
        path = os.path.join(dataset_dir, filename)
        if not os.path.isfile(path):
            continue
        if os.path.splitext(filename)[1].lower() in {".th", ".pt", ".pth"}:
            loaded = _torch_load(path)
            if isinstance(loaded, (list, tuple)):
                if len(loaded) == 0:
                    raise ValueError("can not find data to load: {} is empty".format(path))
                loaded = loaded[0]
            if isinstance(loaded, dict):
                return _load_dict_binary_table(loaded, preferred_columns=preferred_columns)
            return load_binary_table(path)
        return load_binary_table(path)
    return None


def _read_json_if_exists(path):
    if not os.path.isfile(path):
        return {}
    with open(path, "r") as fp:
        return json.load(fp)


def _regenerate_paper_bound_dataset(dataset_dir, metadata, hyperparams):
    required = ["graph", "graph_file", "n_samples", "dim", "candidate_seed"]
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(
            "can not find data to load: {} has no data file and metadata is missing {}".format(
                dataset_dir, ", ".join(missing)))

    graph_file = metadata["graph_file"]
    if not os.path.isabs(graph_file):
        repo_root = os.path.abspath(os.path.join(dataset_dir, "..", "..", ".."))
        graph_file = os.path.abspath(os.path.join(repo_root, graph_file))
    if not os.path.isfile(graph_file):
        raise ValueError("can not find data to load: graph file missing at {}".format(graph_file))

    cg = CausalGraph.read(graph_file)
    dim = int(metadata["dim"])
    n_samples = int(metadata["n_samples"])
    seed = int(metadata["candidate_seed"])
    regions = int(hyperparams.get("regions", 20))
    c2_scale = float(hyperparams.get("c2-scale", 1.0))
    batch_size = int(hyperparams.get("gen-bs", 10000))
    v_sizes = {k: 1 if k in {"X", "Y", "M", "W"} else dim for k in cg}

    T.manual_seed(seed)
    np.random.seed(seed)
    dat_m = CTM(cg, v_size=v_sizes, regions=regions, c2_scale=c2_scale,
                batch_size=batch_size, seed=seed)
    dat = dat_m(n=n_samples, do={})
    graph_name = metadata.get("graph")
    preferred_columns = (
        list(get_graph_config(graph_name).variable_names)
        if graph_name and is_supported_graph(graph_name) else None)
    return _load_dict_binary_table(dat, preferred_columns=preferred_columns)


def load_paper_bound_dataset(num_rows, graph_name, trial_index, dim=1, root=None):
    if root is None:
        root = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "..", "dat", "paper_bound_datasets"))
    dataset_dir = _resolve_paper_bound_dir(root, graph_name, num_rows, dim, trial_index)

    loaded = _load_paper_bound_data_file(dataset_dir, graph_name)
    if loaded is not None:
        return loaded

    metadata = _read_json_if_exists(os.path.join(dataset_dir, "data_metadata.json"))
    hyperparams = _read_json_if_exists(os.path.join(dataset_dir, "hyperparams.json"))
    return _regenerate_paper_bound_dataset(dataset_dir, metadata, hyperparams)


def _resolve_paper_bound_dir(root, graph_name, num_rows, dim, trial_index):
    """Locate the dataset folder for one (graph, n_samples, dim, trial).

    Tries the canonical pattern
        graph={name}-n_samples={N}-dim={D}-trial_index={I}
    first. If that folder doesn't exist, falls back to a glob search
    that allows arbitrary extra segments between ``dim={D}`` and
    ``trial_index={I}`` -- e.g. barley-multi uses
        graph=barley-n_samples=...-dim=1-bound_do=saatid0_sort0-trial_index=...
    and high-dim square uses
        graph=square-n_samples=...-dim=8-vW8_X1_Y1_Z8-trial_index=...
    Returns the absolute path of the matched folder, or raises with a
    clear error listing what was searched.
    """
    import glob
    graph_name = _dataset_name(graph_name)
    canonical = os.path.join(
        root,
        "graph={}-n_samples={}-dim={}-trial_index={}".format(
            graph_name, int(num_rows), int(dim), int(trial_index)))
    if os.path.isdir(canonical):
        return canonical
    pattern = os.path.join(
        root,
        "graph={}-n_samples={}-dim={}-*trial_index={}".format(
            graph_name, int(num_rows), int(dim), int(trial_index)))
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise ValueError(
            "can not find data to load: tried\n  {}\nand glob\n  {}".format(
                canonical, pattern))
    if len(matches) > 1:
        raise ValueError(
            "ambiguous dataset folder: glob {} matched {} folders:\n  {}".format(
                pattern, len(matches), "\n  ".join(matches)))
    return matches[0]


def make_synthetic_binary_table(
    num_rows,
    graph_name,
    seed=0,
    regions=20,
    c2_scale=1.0,
    batch_size=10000,
    min_state_prob=0.01,
    resample_seed_offset=2026,
    max_resample_attempts=100,
    min_query_bound_gap=0.1,
    min_pairwise_candidate_gap=0.0,
    min_cond_adjusted_gap=0.0,
    min_marginal_separation=0.0,
    bound_gap_do_vars=None,
    bound_gap_query_vars=None,
):
    """Generate a binary observational table by sampling a CTM realisation.

    Resample with a fresh seed up to ``max_resample_attempts`` times until the
    sample satisfies all of the configured filters:

    * ``min_state_prob``: every joint state has empirical probability
      ``P(V=v) >= min_state_prob`` (full-support filter).
    * ``min_query_bound_gap``: ``upper - lower`` of the GT bound interval
      ``[lower, upper]`` is at least this value.
    * ``min_pairwise_candidate_gap``: every pair of GT bound *candidates*
      (``P(target)``, ``P(target | do_var)``, and for backdoor also the
      back-door adjusted estimate) differs by at least this value. Uniform
      pairwise threshold; mostly useful for chain (2 candidates).
    * ``min_cond_adjusted_gap`` (backdoor only): minimum ``|P(target | do_var)
      - p_adjusted|``. Captures how much confounding bias the DGP exhibits;
      typically needs to be set higher than ``min_marginal_separation``
      because ``p_adjusted`` is structurally a re-weighting of the conditional.
    * ``min_marginal_separation``: minimum gap between the *marginal*
      ``P(target)`` and each of the other candidates (``P(target | do_var)``
      and, when present, ``p_adjusted``). Ensures the marginal is meaningfully
      separated from the conditional/adjusted candidates.

    Raises ``RuntimeError`` if no seed in ``range(max_resample_attempts)``
    yields a sample meeting all active filters.
    """
    if not is_supported_graph(graph_name):
        raise ValueError(
            "Unsupported graph '{}'. See src.pag.graphs for the registry.".format(graph_name))
    if min_state_prob < 0.0:
        raise ValueError("min_state_prob must be non-negative.")
    if min_query_bound_gap < 0.0:
        raise ValueError("min_query_bound_gap must be non-negative.")
    if min_pairwise_candidate_gap < 0.0:
        raise ValueError("min_pairwise_candidate_gap must be non-negative.")
    if min_cond_adjusted_gap < 0.0:
        raise ValueError("min_cond_adjusted_gap must be non-negative.")
    if min_marginal_separation < 0.0:
        raise ValueError("min_marginal_separation must be non-negative.")

    graph_config = get_graph_config(graph_name)
    cg_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', '..', 'dat', 'cg', '{}.cg'.format(graph_name)))
    columns = list(graph_config.variable_names)
    cg = CausalGraph.read(cg_path)
    v_sizes = {k: 1 for k in cg}

    if bound_gap_do_vars is not None:
        bound_gap_do_vars = {str(k): float(v) for k, v in bound_gap_do_vars.items()}
    if bound_gap_query_vars is not None:
        bound_gap_query_vars = {str(k): float(v) for k, v in bound_gap_query_vars.items()}

    needs_bounds = (
        min_query_bound_gap > 0.0
        or min_pairwise_candidate_gap > 0.0
        or min_cond_adjusted_gap > 0.0
        or min_marginal_separation > 0.0
    )

    for attempt in range(max_resample_attempts):
        cur_seed = seed + attempt * resample_seed_offset
        dat_m = CTM(cg, v_size=v_sizes, regions=regions, c2_scale=c2_scale, batch_size=batch_size, seed=cur_seed)
        observational_samples = dat_m(n=num_rows, do={})
        samples = T.cat([observational_samples[col].float() for col in columns], dim=1)

        prob_table = None
        if min_state_prob > 0.0 or needs_bounds:
            prob_table = _full_support_probability_table(samples, columns)

        if min_state_prob > 0.0 and float(prob_table['P(V)'].min()) < min_state_prob:
            continue

        if needs_bounds:
            _, bounds = _query_bound_gap(
                prob_table,
                columns,
                do_vars=bound_gap_do_vars,
                query_vars=bound_gap_query_vars,
                graph=graph_name,
            )
            if min_query_bound_gap > 0.0 and (bounds['upper'] - bounds['lower']) < min_query_bound_gap:
                continue
            if min_pairwise_candidate_gap > 0.0:
                candidates = _bound_candidate_values(bounds)
                if _min_pairwise_gap(candidates) < min_pairwise_candidate_gap:
                    continue
            if min_cond_adjusted_gap > 0.0:
                p_cond = bounds.get('p_conditional')
                p_adj = bounds.get('p_adjusted')
                if p_cond is None or p_adj is None:
                    raise ValueError(
                        "min_cond_adjusted_gap requires graph='{}' to expose both"
                        " p_conditional and p_adjusted; this graph does not.".format(graph_name))
                if abs(float(p_cond) - float(p_adj)) < min_cond_adjusted_gap:
                    continue
            if min_marginal_separation > 0.0:
                p_marg = bounds.get('p_marginal')
                if p_marg is None:
                    raise ValueError(
                        "min_marginal_separation requires p_marginal in the bound output;"
                        " graph='{}' does not expose it.".format(graph_name))
                others = []
                if bounds.get('p_conditional') is not None:
                    others.append(float(bounds['p_conditional']))
                if bounds.get('p_adjusted') is not None:
                    others.append(float(bounds['p_adjusted']))
                if not others or any(abs(float(p_marg) - o) < min_marginal_separation for o in others):
                    continue

        return samples, columns

    raise RuntimeError(
        "Failed to generate '{}' data after {} attempts with filters: "
        "min_state_prob={:.4f}, min_query_bound_gap={:.4f}, "
        "min_pairwise_candidate_gap={:.4f}, min_cond_adjusted_gap={:.4f}, "
        "min_marginal_separation={:.4f}.".format(
            graph_name, max_resample_attempts, min_state_prob,
            min_query_bound_gap, min_pairwise_candidate_gap,
            min_cond_adjusted_gap, min_marginal_separation)
    )


def split_binary_table(data, val_fraction=0.1, seed=0):
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1).")

    n = data.shape[0]
    if val_fraction == 0.0 or n < 2:
        return data, None

    rng = np.random.RandomState(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    val_size = max(1, int(round(n * val_fraction)))
    if val_size >= n:
        val_size = n - 1

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    return data[train_idx], data[val_idx]


def expand_columns_for_v_sizes(columns, v_sizes):
    """Expand variable-level column names into per-coordinate names.

    For variables with ``v_size==1`` the name is unchanged; for variables
    with ``v_size==d>1`` the name expands to ``<name>_0, ..., <name>_{d-1}``.
    Used so a (samples, total_feature_dim) binary tensor can be turned into
    a pandas DataFrame whose column count matches the tensor width.

    ``v_sizes`` may be a dict ``{name: int}`` (looked up by ``columns``) or
    an iterable aligned with ``columns``.
    """
    if isinstance(v_sizes, dict):
        sizes = [int(v_sizes[c]) for c in columns]
    else:
        sizes = [int(s) for s in v_sizes]
        if len(sizes) != len(columns):
            raise ValueError(
                "v_sizes length {} does not match columns length {}.".format(
                    len(sizes), len(columns)))
    out = []
    for name, s in zip(columns, sizes):
        if s == 1:
            out.append(str(name))
        else:
            out.extend(["{}_{}".format(name, k) for k in range(s)])
    return out


def binary_table_probability_table(data, columns, v_sizes=None):
    tensor = _to_binary_tensor(data).cpu()
    _validate_binary_tensor(tensor)

    if v_sizes is not None:
        df_columns = expand_columns_for_v_sizes(columns, v_sizes)
    else:
        df_columns = [str(col) for col in columns]
    if len(df_columns) != tensor.shape[1]:
        raise ValueError(
            "data has {} columns, expected {} (columns={}, v_sizes={}).".format(
                tensor.shape[1], len(df_columns), columns, v_sizes))
    df = pd.DataFrame(tensor.numpy(), columns=df_columns)
    return (df.groupby(list(df.columns))
            .apply(lambda x: len(x) / len(df))
            .rename('P(V)').reset_index()
            [[*df.columns, 'P(V)']])


def empirical_entropy(data, columns=None):
    """Shannon entropy (in nats) of the empirical joint distribution.

    H = -sum_v p_hat(v) * log p_hat(v), where p_hat(v) = count(v) / N
    over the joint binary state of all columns of ``data``. Works for any
    column count -- including the high-dim case where ``data.shape[1]`` is
    ``sum(v_sizes)`` and the variable-name list is shorter than the column
    count, which the pandas-based path can't handle.

    For any normalized model, NLL >= H (Gibbs inequality), so H is the
    theoretical lower bound on per-row NLL. Useful as a data-derived
    reference value for the NLL constraint target in the dual ascent.

    The ``columns`` argument is accepted for backward-compatible call sites
    but unused: H is computed directly from the binary tensor.
    """
    del columns  # unused; kept for backward-compatible signature
    tensor = _to_binary_tensor(data).cpu()
    _validate_binary_tensor(tensor)
    n_cols = tensor.shape[1]
    if n_cols > 30:
        # 2^30 = ~1B entries in bincount would OOM. Fall back to dict-based
        # counting over the rows that actually appear in the sample.
        rows = tensor.long().tolist()
        counts = {}
        for row in rows:
            key = tuple(row)
            counts[key] = counts.get(key, 0) + 1
        total = float(sum(counts.values()))
        p = np.array([c / total for c in counts.values()], dtype=np.float64)
    else:
        weights = T.tensor([1 << (n_cols - 1 - i) for i in range(n_cols)], dtype=T.long)
        sample_ids = (tensor.long() * weights).sum(dim=1)
        counts = T.bincount(sample_ids, minlength=(1 << n_cols)).double()
        p = (counts / counts.sum()).numpy()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def probability_table_kl(truth_table, model_table, eps=1e-7):
    cols = list(truth_table.columns[:-1])
    joined = truth_table.merge(model_table, how='left', on=cols, suffixes=['_t', '_m']).fillna(eps)
    p_t = joined['P(V)_t']
    p_m = joined['P(V)_m']
    return float((p_t * (np.log(p_t) - np.log(p_m))).sum())


def per_variable_marginal_kl(emp_data, model_data, eps=1e-6):
    """Per-coordinate Bernoulli marginal KL between two binary tables.

    For each column d, treats the empirical mean as the parameter of a
    Bernoulli marginal, and computes
        KL_d  =  KL(P_emp(X_d) || P_model(X_d))
              =  p_e log(p_e/p_m) + (1-p_e) log((1-p_e)/(1-p_m))
    where ``p_e = emp_data[:, d].mean()`` and similarly for ``p_m``.

    Useful for large graphs (e.g. barley with 48 binary variables) where
    the empirical joint table over 2^N states is meaningless. Per-coord
    marginal KL is a cheap diagnostic that catches gross marginal-fit
    failures. It does NOT detect joint-correlation mismatches, so it is
    a logging signal -- not a model-selection criterion.

    Returns a dict:
      'per_coord' : list[float] of length total_feature_dim
      'mean'      : float -- mean over coords
      'max'       : float -- max over coords
      'argmax'    : int   -- index of the worst-fit coord
    """
    emp = _to_binary_tensor(emp_data).cpu().float()
    mdl = _to_binary_tensor(model_data).cpu().float()
    if emp.shape[1] != mdl.shape[1]:
        raise ValueError(
            "per_variable_marginal_kl: column counts disagree ({} vs {})".format(
                emp.shape[1], mdl.shape[1]))
    p_e = emp.mean(dim=0).clamp(eps, 1.0 - eps)
    p_m = mdl.mean(dim=0).clamp(eps, 1.0 - eps)
    kl = p_e * (T.log(p_e) - T.log(p_m)) + (1.0 - p_e) * (T.log(1.0 - p_e) - T.log(1.0 - p_m))
    kl_list = [float(v) for v in kl.tolist()]
    return {
        'per_coord': kl_list,
        'mean': float(np.mean(kl_list)),
        'max': float(np.max(kl_list)),
        'argmax': int(np.argmax(kl_list)),
    }


def estimate_query_from_table(prob_table, do_vars, query_vars, variable_names):
    """Estimate P(query | do(...)) from a probability table using the conditional.

    For an observational table, this returns P(target=val | do_var=do_val),
    which equals the interventional probability when the causal structure is
    correctly learned.

    Args:
        prob_table: DataFrame with columns [var1, var2, ..., 'P(V)'].
        do_vars: dict {var_name: value} for the intervention.
        query_vars: dict {var_name: value} for the query target.
        variable_names: list of variable name strings.

    Returns:
        float estimate of the query probability.
    """
    df = prob_table.copy()
    do_name = list(do_vars.keys())[0]
    do_val = do_vars[do_name]
    q_name = list(query_vars.keys())[0]
    q_val = query_vars[q_name]

    var_cols = [str(v) for v in variable_names]
    marginals = {col: df.groupby(col)['P(V)'].sum() for col in var_cols}
    p_do = float(marginals[do_name].get(do_val, 0.0))
    if p_do <= 0:
        return 0.0
    cond_slice = df[df[do_name] == do_val]
    return float(cond_slice.groupby(q_name)['P(V)'].sum().get(q_val, 0.0)) / p_do


def _backdoor_adjusted_estimate(df, do_name, do_val, q_name, q_val, adj_names):
    """Compute the back-door adjusted estimate for an adjustment set.

    ``adj_names`` may be a single variable name (str) or a sequence of
    variable names. For a sequence, this computes the JOINT back-door
    estimate ``sum_{z1, z2, ...} P(q=q_val | do=do_val, Z1=z1, Z2=z2, ...)
    P(Z1=z1, Z2=z2, ...)``, summing over the joint marginal of those
    adjustment variables. The single-name case reduces to the textbook
    ``sum_z P(q | do, Z=z) P(Z=z)`` formula.
    """
    if isinstance(adj_names, str):
        adj_cols = [adj_names]
    else:
        adj_cols = list(adj_names)
    if not adj_cols:
        raise ValueError(
            "_backdoor_adjusted_estimate: adj_names must be non-empty.")

    joint_marginal = df.groupby(adj_cols)['P(V)'].sum()
    total = 0.0
    for adj_key, p_adj in joint_marginal.items():
        if p_adj <= 0:
            continue
        # Build a row-mask for this joint adjustment-cell. ``adj_key`` is
        # a scalar when there's a single adjustment column and a tuple
        # of values when there are multiple; normalise to a tuple.
        if not isinstance(adj_key, tuple):
            adj_key_tuple = (adj_key,)
        else:
            adj_key_tuple = adj_key
        mask = (df[do_name] == do_val)
        for col, val in zip(adj_cols, adj_key_tuple):
            mask = mask & (df[col] == val)
        slab = df[mask]
        joint = float(slab['P(V)'].sum())
        if joint <= 0:
            continue
        cond = float(slab.groupby(q_name)['P(V)'].sum().get(q_val, 0.0)) / joint
        total += cond * float(p_adj)
    return total


def compute_query_bounds(prob_table, do_vars, query_vars, variable_names, graph='chain'):
    """Compute tight ground-truth bounds on ``P(query | do(...))``.

    The candidate set depends on the graph's ``bound_kind``:
      * ``'conditional'`` (chain): candidates are
            ``{P(target), P(target | do_var)}``.
      * ``'backdoor_adjustment'`` (backdoor): also includes the back-door
        adjusted estimate ``sum_z P(target | do_var, Z=z) P(Z=z)``, where
        ``Z`` is the graph's adjustment variable.

    The returned ``lower`` / ``upper`` are the min / max across all candidates,
    and ``lower_from`` / ``upper_from`` describe which candidate produced them.

    Args:
        prob_table: DataFrame with columns ``[var1, var2, ..., 'P(V)']``.
        do_vars: dict ``{var_name: value}`` for the intervention.
        query_vars: dict ``{var_name: value}`` for the query target.
        variable_names: list of variable name strings.
        graph: graph name registered in ``src.pag.graphs`` (defaults to
            ``'chain'`` so existing callers keep working).

    Returns:
        dict with keys ``lower``, ``upper``, ``lower_from``, ``upper_from``,
        ``p_marginal``, ``p_conditional``, and (for backdoor) ``p_adjusted``.
    """
    var_cols = [str(v) for v in variable_names]
    df = prob_table.copy()

    if len(do_vars) != 1 or len(query_vars) != 1:
        raise ValueError(
            "compute_query_bounds requires exactly one do-variable and one query variable.")

    do_name = list(do_vars.keys())[0]
    do_val = do_vars[do_name]
    q_name = list(query_vars.keys())[0]
    q_val = query_vars[q_name]

    graph_config = get_graph_config(graph)
    bound_kind = graph_config.bound_kind

    marginals = {col: df.groupby(col)['P(V)'].sum() for col in var_cols}
    p_target = float(marginals[q_name].get(q_val, 0.0))

    cond_slice = df[df[do_name] == do_val]
    p_do = float(marginals[do_name].get(do_val, 0.0))
    if p_do > 0:
        p_target_given_do = float(cond_slice.groupby(q_name)['P(V)'].sum().get(q_val, 0.0)) / p_do
    else:
        p_target_given_do = p_target

    marginal_label = "P({}={})".format(q_name, int(q_val))
    cond_label = "P({}={} | {}={})".format(q_name, int(q_val), do_name, int(do_val))

    p_adjusted = None
    p_adjusted_by_var = {}

    if bound_kind == 'multi_backdoor_adjustment':
        # Candidate set per the multi-backdoor spec: P(target | do_var) +
        # one back-door adjusted estimate per entry in adjustment_variables.
        # Each entry may be a single variable (single-var adjustment) or a
        # tuple of variables (joint adjustment over their joint marginal).
        # Marginal P(target) is reported in the output dict for diagnostics
        # by default; it is added to the candidate set iff the graph
        # config sets include_marginal_in_bounds=True.
        adj_entries = list(graph_config.adjustment_variables)
        if not adj_entries:
            raise ValueError(
                "graph='{}' has bound_kind='multi_backdoor_adjustment' but"
                " no adjustment_variables.".format(graph))
        candidates = []
        if getattr(graph_config, 'include_marginal_in_bounds', False):
            candidates.append((p_target, marginal_label))
        candidates.append((p_target_given_do, cond_label))
        for entry in adj_entries:
            entry_names = tuple(entry)  # normalised in GraphConfig
            for nm in entry_names:
                if nm not in var_cols:
                    raise ValueError(
                        "adjustment variable '{}' missing from {}.".format(nm, var_cols))
            p_adj = _backdoor_adjusted_estimate(
                df, do_name, do_val, q_name, q_val, list(entry_names))
            joint_str = ", ".join("{}=z_{}".format(nm, nm) for nm in entry_names)
            joint_str_p = ", ".join("{}=z_{}".format(nm, nm) for nm in entry_names)
            label = ("sum_{joint} P({q}={qv} | {do}={dv}, {joint})"
                     " P({jointp})").format(
                joint=joint_str, jointp=joint_str_p,
                q=q_name, qv=int(q_val),
                do=do_name, dv=int(do_val))
            candidates.append((p_adj, label))
            entry_key = type(graph_config).adjustment_entry_key(entry_names)
            p_adjusted_by_var[entry_key] = float(p_adj)
    else:
        candidates = [
            (p_target, marginal_label),
            (p_target_given_do, cond_label),
        ]
        if bound_kind == 'backdoor_adjustment':
            adj_name = graph_config.adjustment_variable
            if adj_name is None or adj_name not in var_cols:
                raise ValueError(
                    "graph='{}' requires adjustment variable '{}' to appear in {}.".format(
                        graph, adj_name, var_cols))
            p_adjusted = _backdoor_adjusted_estimate(
                df, do_name, do_val, q_name, q_val, adj_name)
            adjusted_label = "sum_{adj}=z P({q}={qv} | {do}={dv}, {adj}=z) P({adj}=z)".format(
                adj=adj_name, q=q_name, qv=int(q_val), do=do_name, dv=int(do_val))
            candidates.append((p_adjusted, adjusted_label))

    lower_val, lower_from = min(candidates, key=lambda t: t[0])
    upper_val, upper_from = max(candidates, key=lambda t: t[0])

    out = {
        'lower': float(lower_val),
        'upper': float(upper_val),
        'lower_from': lower_from,
        'upper_from': upper_from,
        'p_marginal': p_target,
        'p_conditional': p_target_given_do,
    }
    if p_adjusted is not None:
        out['p_adjusted'] = float(p_adjusted)
    if p_adjusted_by_var:
        # Stable schema: also expose 'p_adjusted_<VAR>' keys so diagnostics
        # / filters can pick a specific adjustment estimate by name.
        out['p_adjusted_by_var'] = p_adjusted_by_var
        for adj_name, val in p_adjusted_by_var.items():
            out['p_adjusted_{}'.format(adj_name)] = val
    return out


def load_paper_bound_ground_truth(num_rows, graph_name, trial_index,
                                  dim=1, root=None,
                                  do_vars=None, query_vars=None):
    """Read precomputed ground-truth bounds JSON for a paper_bound_dataset trial.

    Each paper_bound_datasets directory ships ``<graph>_ground_truth_bounds.json``
    (and a fallback ``ground_truth_bounds.json``) with bounds keyed by the
    treatment value, e.g.::

        {
          "bounds_by_treatment_value": {
              "0": {"lower": ..., "upper": ..., "query": "P(Y=1 | do(X=0))"},
              "1": {...}
          },
          "metrics": {"true_P(Y=1 | X=0)": ..., "true_P(Y=1)": ..., ...}
        }

    When ``do_vars`` and ``query_vars`` are provided the function returns the
    bounds matching the requested treatment value in the same dict format
    used by ``compute_query_bounds`` (so the pipeline can swap them in
    transparently). Returns ``None`` when no ground-truth bounds file exists,
    or when ``do_vars`` is given but the corresponding treatment value is
    missing from the metadata.
    """
    if root is None:
        root = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', '..', 'dat', 'paper_bound_datasets'))
    try:
        dataset_dir = _resolve_paper_bound_dir(
            root, graph_name, num_rows, dim, trial_index)
    except ValueError:
        return None

    candidates = [
        "{}_ground_truth_bounds.json".format(_dataset_name(graph_name)),
        "ground_truth_bounds.json",
    ]
    payload = None
    for fname in candidates:
        path = os.path.join(dataset_dir, fname)
        if os.path.isfile(path):
            with open(path, 'r') as fp:
                payload = json.load(fp)
            break
    if payload is None:
        return None
    if do_vars is None or query_vars is None:
        return payload

    if len(query_vars) != 1:
        raise ValueError(
            "load_paper_bound_ground_truth needs exactly one query variable.")
    q_name = list(query_vars.keys())[0]
    q_val = list(query_vars.values())[0]
    metrics = payload.get('metrics', {})

    # Two metadata schemas:
    #   * Single do-var (chain/backdoor/square/four_clique):
    #       payload['bounds_by_treatment_value'] keyed by str(int(do_val))
    #   * Joint do-vars (barley-multi): payload['bounds_by_treatment_event']
    #       keyed by JSON-dict string with sorted keys, e.g.
    #       '{"saatid":0,"sort":0}'.
    entry = None
    if len(do_vars) == 1:
        do_val = list(do_vars.values())[0]
        bounds_by_treat = payload.get('bounds_by_treatment_value', {})
        entry = bounds_by_treat.get(str(int(do_val)))
    if entry is None:
        # Try the joint schema (works for both 1- and N-var do).
        sorted_do = {k: int(v) for k, v in sorted(do_vars.items())}
        event_key = json.dumps(sorted_do, separators=(',', ':'))
        bounds_by_event = payload.get('bounds_by_treatment_event', {})
        entry = bounds_by_event.get(event_key)
    if entry is None:
        return None

    # Build "X=v" or "saatid=0, sort=0" suffix used in metric keys.
    sorted_do = sorted(do_vars.items())
    do_eq_str = ", ".join("{}={}".format(k, int(v)) for (k, v) in sorted_do)

    p_marginal = metrics.get("true_P({}={})".format(q_name, int(q_val)))
    p_conditional = metrics.get(
        "true_P({}={} | {})".format(q_name, int(q_val), do_eq_str))
    p_adjusted = metrics.get(
        "true_adjusted_P({}={} | do({}))".format(q_name, int(q_val), do_eq_str))

    # Multi-adjustment metadata schema (used by 'square' and 'four_clique'):
    # one ``true_adjusted_<KEY>_P(...)`` metric per adjustment entry, where
    # ``<KEY>`` is the variable name for single-var adjustments
    # (e.g. ``true_adjusted_Z_P(Y=1 | do(X=0))``) or the entry's variable
    # names joined by ``_`` for joint adjustments (e.g.
    # ``true_adjusted_Z_W_P(Y=1 | do(X=0))`` for the joint (Z, W)
    # back-door). Collect all matching keys so the bound dict carries
    # them through for diagnostics / plotting / data-filter pairwise gaps.
    p_adjusted_by_var = {}
    prefix = "true_adjusted_"
    suffix = "_P({}={} | do({}))".format(q_name, int(q_val), do_eq_str)
    for k, v in metrics.items():
        if k.startswith(prefix) and k.endswith(suffix):
            adj_name = k[len(prefix):-len(suffix)]
            try:
                p_adjusted_by_var[adj_name] = float(v)
            except (TypeError, ValueError):
                pass

    out = {
        'lower': float(entry['lower']),
        'upper': float(entry['upper']),
        'lower_from': entry.get('lower_key', 'lower'),
        'upper_from': entry.get('upper_key', 'upper'),
        'p_marginal': None if p_marginal is None else float(p_marginal),
        'p_conditional': None if p_conditional is None else float(p_conditional),
        'source': 'paper_bound_dataset_metadata',
    }
    if p_adjusted is not None:
        out['p_adjusted'] = float(p_adjusted)
    if p_adjusted_by_var:
        out['p_adjusted_by_var'] = p_adjusted_by_var
        for adj_name, val in p_adjusted_by_var.items():
            out['p_adjusted_{}'.format(adj_name)] = val
    return out


class BinaryTableDataset(Dataset):
    def __init__(self, data: T.Tensor):
        _validate_binary_tensor(_to_binary_tensor(data))
        self.data = data.float()

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]
