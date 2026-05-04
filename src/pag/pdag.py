"""Partial-DAG / CPDAG helpers used by the ``--parent-adj`` sampler.

Two small classical algorithms:

* :func:`meek_closure` -- iteratively applies Meek's 4 orientation rules
  to a PDAG until no more orientations can be deduced. The result is the
  *maximal PDAG* (MPDAG) of the input: every directed edge of the MPDAG is
  forced (must hold in every DAG of the input's Markov equivalence class).

* :func:`dor_tarsi` -- Dor & Tarsi's (1992) greedy procedure for finding a
  DAG consistent with a (M)PDAG. Iteratively peels off "directed sinks
  with shielded undirected neighbourhoods", orienting each peeled node's
  remaining undirected edges INTO it. Deterministic given the
  ``tie_breaker`` choice (defaults to lowest-index sink).

Adjacency convention (kept identical to the rest of the codebase):
  ``P[i, j] == 1, P[j, i] == 0``  -> directed  ``i -> j``
  ``P[i, j] == 1, P[j, i] == 1``  -> undirected  ``i -- j``
  ``P[i, j] == 0, P[j, i] == 0``  -> no edge

Inputs/outputs are :class:`numpy.ndarray` of dtype ``int`` (0/1 entries).
The functions never mutate the input.
"""
from __future__ import annotations

import itertools
from typing import Callable, Iterable, List, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Adjacency-query helpers (used by both algorithms; small enough to inline,
# extracted here to keep the rules readable).
# ---------------------------------------------------------------------------

def _children(i: int, P: np.ndarray) -> set:
    """Directed children of i:  {j : P[i,j]==1 and P[j,i]==0}."""
    n = P.shape[0]
    return {j for j in range(n) if P[i, j] == 1 and P[j, i] == 0}


def _parents(i: int, P: np.ndarray) -> set:
    """Directed parents of i:  {j : P[j,i]==1 and P[i,j]==0}."""
    n = P.shape[0]
    return {j for j in range(n) if P[j, i] == 1 and P[i, j] == 0}


def _neighbors(i: int, P: np.ndarray) -> set:
    """Undirected neighbours of i:  {j : P[i,j]==1 and P[j,i]==1}."""
    n = P.shape[0]
    return {j for j in range(n) if P[i, j] == 1 and P[j, i] == 1 and j != i}


def _adj(i: int, P: np.ndarray) -> set:
    """Every node j that has an edge with i (any orientation)."""
    n = P.shape[0]
    return {j for j in range(n) if (P[i, j] == 1 or P[j, i] == 1) and j != i}


def _is_directed(i: int, j: int, P: np.ndarray) -> bool:
    return P[i, j] == 1 and P[j, i] == 0


def _is_non_adjacent(i: int, j: int, P: np.ndarray) -> bool:
    return P[i, j] == 0 and P[j, i] == 0


# ---------------------------------------------------------------------------
# Meek closure.
# ---------------------------------------------------------------------------

def meek_closure(P: np.ndarray) -> np.ndarray:
    """Return the MPDAG of ``P`` by applying Meek's R1-R4 to a fixed point.

    Meek's rules (Meek 1995):
      R1: i -> j -- k, i not adj k    =>  j -> k
      R2: i -> j -> k, i -- k         =>  i -> k
      R3: i -- j, i -- k, i -- l, j -> k, l -> k, j not adj l   =>  i -> k
      R4: i -- j, i -- k, i -- l, k -> j, l -> k, j not adj l   =>  i -> j

    The closure converges in O(n^4) edge orientations in the worst case;
    we run a do/while loop and bail out when a sweep makes no change.
    """
    pdag = np.asarray(P, dtype=np.int64).copy()
    n = pdag.shape[0]
    changed = True
    while changed:
        changed = False
        for i in range(n):
            # R1, R2 use i's directed children.
            for j in _children(i, pdag):
                # R1: i -> j -- k, i not adj k -> orient j -> k.
                for k in (_neighbors(j, pdag) - _adj(i, pdag) - {i}):
                    if pdag[k, j] == 1:
                        pdag[k, j] = 0
                        changed = True
                # R2: i -> j -> k, i -- k -> orient i -> k.
                for k in (_children(j, pdag) & _neighbors(i, pdag)):
                    if pdag[k, i] == 1:
                        pdag[k, i] = 0
                        changed = True
            # R3, R4: scan triples (j, k, l) of distinct neighbours of i.
            nbrs = _neighbors(i, pdag)
            if len(nbrs) >= 3:
                for j, k, l in itertools.permutations(nbrs, 3):
                    # R3: i -- j, i -- k, i -- l, j -> k, l -> k,
                    #     j not adj l  =>  i -> k.
                    if (_is_directed(j, k, pdag) and _is_directed(l, k, pdag)
                            and _is_non_adjacent(j, l, pdag)
                            and pdag[k, i] == 1):
                        pdag[k, i] = 0
                        changed = True
                    # R4: i -- j, i -- k, i -- l, k -> j, l -> k,
                    #     j not adj l  =>  i -> j.
                    elif (_is_directed(k, j, pdag) and _is_directed(l, k, pdag)
                            and _is_non_adjacent(j, l, pdag)
                            and pdag[j, i] == 1):
                        pdag[j, i] = 0
                        changed = True
    return pdag


# ---------------------------------------------------------------------------
# Dor-Tarsi extension.
# ---------------------------------------------------------------------------

def _shielded_neighborhood(i_local: int, P_local: np.ndarray) -> bool:
    """Check that every undirected neighbour of ``i_local`` is adjacent to
    every other adjacent node of ``i_local`` in ``P_local`` (the working
    sub-PDAG indexed by local indices).

    Required by Dor-Tarsi: orienting all undirected edges into ``i_local``
    can only avoid creating a new unshielded v-structure if the
    neighbourhood is already shielded.
    """
    nbrs = _neighbors(i_local, P_local)
    adj_i = _adj(i_local, P_local)
    for y in nbrs:
        if not (adj_i - {y}).issubset(_adj(y, P_local)):
            return False
    return True


def dor_tarsi(C: np.ndarray,
              tie_breaker: Optional[Callable[[Sequence[int]], int]] = None
              ) -> np.ndarray:
    """Return a DAG extending the (M)PDAG ``C``.

    The DAG has the same skeleton, the same unshielded colliders, and
    preserves every directed edge of ``C``. Implemented via the Dor-Tarsi
    (1992) greedy peel.

    Parameters
    ----------
    C : ndarray (n, n) of {0, 1}
        PDAG / MPDAG / CPDAG adjacency, in the codebase's convention.
    tie_breaker : callable, optional
        ``tie_breaker(candidates) -> int`` picks ONE node from a non-empty
        list of valid sink candidates (in the *original* node indices, not
        the working-subgraph indices). Default is ``min`` -- the
        lowest-index valid sink, giving a deterministic / reproducible
        extension.

    Returns
    -------
    G : ndarray (n, n) of {0, 1}
        A directed acyclic adjacency. ``G[i, j] == 1`` iff ``i -> j`` in G.

    Raises
    ------
    ValueError
        If no consistent extension exists (no valid sink found at some
        step). For a well-formed CPDAG / MPDAG this should never happen.
    """
    G = _only_directed(C)
    P = np.asarray(C, dtype=np.int64).copy()
    n = P.shape[0]
    indexes = list(range(n))  # original-index of each row/col in P

    if tie_breaker is None:
        tie_breaker = min  # lowest-index valid sink

    while P.shape[0] > 0:
        m = P.shape[0]
        candidates = []  # original indices
        for i_local in range(m):
            # Condition (a): no DIRECTED outgoing edges in P.
            if _children(i_local, P):
                continue
            # Condition (b): undirected neighbourhood is shielded.
            if not _shielded_neighborhood(i_local, P):
                continue
            candidates.append(indexes[i_local])
        if not candidates:
            raise ValueError(
                "PDAG admits no consistent DAG extension (no valid sink"
                " found among {} remaining nodes).".format(m))
        chosen_orig = tie_breaker(candidates)
        i_local = indexes.index(chosen_orig)
        # Orient every undirected edge incident to chosen_orig as
        # neighbour -> chosen_orig in G.
        for j_local in _neighbors(i_local, P):
            j_orig = indexes[j_local]
            G[j_orig, chosen_orig] = 1
            G[chosen_orig, j_orig] = 0
        # Remove chosen_orig from the working subgraph.
        keep = [k for k in range(m) if k != i_local]
        P = P[np.ix_(keep, keep)]
        indexes.pop(i_local)
    return G


def _only_directed(P: np.ndarray) -> np.ndarray:
    """Return a copy of ``P`` with every undirected edge zeroed out."""
    out = np.asarray(P, dtype=np.int64).copy()
    n = out.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if out[i, j] == 1 and out[j, i] == 1:
                out[i, j] = 0
                out[j, i] = 0
    return out


# ---------------------------------------------------------------------------
# Component utilities.
# ---------------------------------------------------------------------------

def chain_components(P: np.ndarray) -> List[List[int]]:
    """Return the connected components of P's UNDIRECTED subgraph.

    Each component is returned as a sorted list of node indices. Singleton
    components (nodes with no undirected edges) are also returned.
    """
    n = P.shape[0]
    parent = list(range(n))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            if P[i, j] == 1 and P[j, i] == 1:
                union(i, j)

    groups: dict = {}
    for v in range(n):
        groups.setdefault(find(v), []).append(v)
    return [sorted(g) for g in groups.values()]
