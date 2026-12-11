#!/usr/bin/env python3
"""
Analyze S(A15) = { x in {+1,-1}^51 : A15 * x == -1_15 } and search for
1, 2, or 3 mutually (-1)-orthogonal +3-cliques of size 12 (K_12 blocks).
If 3 blocks are found, assemble the full 51x51 matrix for G_new, verify
A * A^T == G_new and exact determinant via SymPy, and save witnesses/gnew_51x51.json.
"""
import json
import os
import sys
import time
from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import sympy as sp


def build_gnew_51():
    sizes = [3, 3, 3, 3, 12, 12, 12, 3]
    plus3_pairs = {(0, 2), (0, 3), (1, 2), (1, 3)}
    G = np.full((51, 51), -1, dtype=int)
    starts = []
    cur = 0
    for sz in sizes:
        starts.append((cur, cur + sz))
        cur += sz
    for b in range(8):
        s, e = starts[b]
        G[s:e, s:e] = 3
    for b1, b2 in plus3_pairs:
        s1, e1 = starts[b1]
        s2, e2 = starts[b2]
        G[s1:e1, s2:e2] = 3
        G[s2:e2, s1:e1] = 3
    np.fill_diagonal(G, 51)
    return G


def build_a15_gram():
    T = np.full((15, 15), -1, dtype=int)
    plus3_pairs = {(0, 2), (0, 3), (1, 2), (1, 3)}
    for i in range(15):
        for j in range(15):
            if i == j:
                T[i, j] = 51
            else:
                bi, bj = i // 3, j // 3
                if bi == bj or (bi < 4 and bj < 4 and (min(bi, bj), max(bi, bj)) in plus3_pairs):
                    T[i, j] = 3
    return T


def prune_fixed_point(M, min_deg_p3, min_deg_m1):
    n = M.shape[0]
    active = np.ones(n, dtype=bool)
    p3_mat = (M == 3)
    m1_mat = (M == -1)
    np.fill_diagonal(p3_mat, False)
    np.fill_diagonal(m1_mat, False)

    while True:
        if not np.any(active):
            return np.array([], dtype=int)
        idx = np.where(active)[0]
        sub_p3 = p3_mat[np.ix_(idx, idx)]
        deg_p3 = sub_p3.sum(axis=1)
        keep = deg_p3 >= min_deg_p3
        if min_deg_m1 > 0:
            sub_m1 = m1_mat[np.ix_(idx, idx)]
            deg_m1 = sub_m1.sum(axis=1)
            keep &= (deg_m1 >= min_deg_m1)
        if np.all(keep):
            return idx
        active[idx[~keep]] = False


def find_12_cliques(M, active_idx, max_cliques_limit=200000):
    if len(active_idx) < 12:
        return 0, []
    G = nx.Graph()
    G.add_nodes_from(range(len(active_idx)))
    sub = M[np.ix_(active_idx, active_idx)]
    us, vs = np.where(np.triu(sub == 3, 1))
    G.add_edges_from(zip(us.tolist(), vs.tolist()))

    max_sz = 0
    cliques12_set = set()
    for clq in nx.find_cliques(G):
        sz = len(clq)
        if sz > max_sz:
            max_sz = sz
        if sz >= 12:
            orig = sorted(int(active_idx[u]) for u in clq)
            if sz == 12:
                cliques12_set.add(tuple(orig))
            else:
                for sub12 in combinations(orig, 12):
                    cliques12_set.add(sub12)
                    if len(cliques12_set) >= max_cliques_limit:
                        break
        if len(cliques12_set) >= max_cliques_limit:
            break
    return max_sz, sorted(cliques12_set)


def analyze(a15_path, s_path, out_dir=""):
    t0 = time.time()
    A15 = np.loadtxt(a15_path, dtype=int)
    assert A15.shape == (15, 51), f"Bad A15 shape: {A15.shape}"
    T15 = build_a15_gram()
    assert np.array_equal(A15 @ A15.T, T15), "A15 does not satisfy G_15!"

    if os.path.getsize(s_path) == 0:
        print(f"{os.path.basename(a15_path)} | N=0 | pruned1=0 pruned3=0 | max_clq=0 | max_blocks=0")
        return {"N": 0, "pruned1": 0, "pruned3": 0, "max_clq": 0, "n_clq12": 0, "max_blocks": 0}

    S = np.loadtxt(s_path, dtype=int)
    if S.ndim == 1:
        S = S.reshape(1, -1)
    N = S.shape[0]
    assert S.shape[1] == 51

    if N > 50000:
        print(f"ERROR: N={N} > 50000; cannot safely materialize {N}x{N} Gram matrix. Stopping.")
        sys.exit(2)

    # Verify A15 * x == -1 for every row in S
    dots = A15 @ S.T
    assert np.all(dots == -1), "Some row in S fails A15 * x == -1!"

    M = S @ S.T
    iu = np.triu_indices(N, k=1)
    hist = Counter(M[iu].tolist())
    hist_str = ", ".join(f"{k}:{hist[k]}" for k in sorted(hist.keys()))
    print(f"Loaded N={N} verified vectors ({time.time()-t0:.2f}s). Pairwise dot dist: {{{hist_str}}}", flush=True)

    # 1-block check: deg_{+3} >= 11
    idx1 = prune_fixed_point(M, min_deg_p3=11, min_deg_m1=0)
    max_clq1, clqs1 = find_12_cliques(M, idx1)
    print(f"  Pruned (deg_+3>=11): {len(idx1)}/{N}, max_+3_clique={max_clq1}, 12-cliques={len(clqs1)}", flush=True)

    max_blocks = 1 if len(clqs1) > 0 else 0
    best_blocks = [clqs1[0]] if len(clqs1) > 0 else []

    if len(clqs1) > 0 and out_dir:
        os.makedirs(out_dir, exist_ok=True)
        K12_1 = S[list(clqs1[0])]
        A27 = np.vstack([A15, K12_1])
        G_full = build_gnew_51()
        # Reorder A27 to match G_full[:27, :27] (A,B,C,D, K12_1) -> note A15[:12] is A,B,C,D
        A27_ord = np.vstack([A15[:12], K12_1, A15[12:15]])
        idx_ord = list(range(12)) + list(range(12, 24)) + list(range(48, 51))
        assert np.array_equal(A27_ord @ A27_ord.T, G_full[np.ix_(idx_ord, idx_ord)]), "27x51 Gram mismatch!"
        base = os.path.splitext(os.path.basename(a15_path))[0]
        p27 = os.path.join(out_dir, f"a27_{base}.txt")
        np.savetxt(p27, A27_ord, fmt="%d")
        print(f"  Saved verified 27x51 realization to {p27}", flush=True)

    # 3-block check: deg_{+3} >= 11 and deg_{-1} >= 24
    idx3 = prune_fixed_point(M, min_deg_p3=11, min_deg_m1=24)
    max_clq3, clqs3 = find_12_cliques(M, idx3)
    print(f"  Pruned (deg_+3>=11 & deg_-1>=24): {len(idx3)}/{N}, max_+3_clique={max_clq3}, 12-cliques={len(clqs3)}", flush=True)

    if len(clqs3) >= 2:
        # Build bitmasks over S indices 0..N-1
        m1_mask = [0] * N
        for u in idx3:
            row_m1 = np.where(M[u] == -1)[0]
            mask = 0
            for v in row_m1:
                mask |= (1 << int(v))
            m1_mask[int(u)] = mask

        nc = len(clqs3)
        clq_member_mask = [0] * nc
        clq_all_m1_mask = [0] * nc
        all_ones = (1 << N) - 1
        for ci, clq in enumerate(clqs3):
            mm = 0
            am = all_ones
            for u in clq:
                mm |= (1 << u)
                am &= m1_mask[u]
            clq_member_mask[ci] = mm
            clq_all_m1_mask[ci] = am

        adj = [[] for _ in range(nc)]
        for i in range(nc):
            ami = clq_all_m1_mask[i]
            for j in range(i + 1, nc):
                if (clq_member_mask[j] & ami) == clq_member_mask[j]:
                    adj[i].append(j)
                    adj[j].append(i)

        # Search for 2-block and 3-block (triangle of mutually -1-orthogonal 12-cliques)
        found_2 = None
        found_3 = None
        for i in range(nc):
            if adj[i] and found_2 is None:
                found_2 = (i, adj[i][0])
            nbrs_i = set(adj[i])
            for j in adj[i]:
                if j <= i:
                    continue
                for k in adj[j]:
                    if k > j and k in nbrs_i:
                        found_3 = (i, j, k)
                        break
                if found_3 is not None:
                    break
            if found_3 is not None:
                break

        if found_3 is not None:
            max_blocks = 3
            best_blocks = [clqs3[i] for i in found_3]
            print("  *** FOUND 3 MUTUALLY ORTHOGONAL 12-CLIQUES (FULL 51x51 REALIZATION)! ***", flush=True)
            G_new = build_gnew_51()
            K12_1 = S[list(best_blocks[0])]
            K12_2 = S[list(best_blocks[1])]
            K12_3 = S[list(best_blocks[2])]
            A51 = np.vstack([A15[:12], K12_1, K12_2, K12_3, A15[12:15]])
            assert A51.shape == (51, 51)
            assert np.array_equal(A51 @ A51.T, G_new), "FATAL: A51 @ A51.T != G_new!"
            det_exact = sp.Matrix(A51.tolist()).det(method="bareiss")
            abs_det = abs(int(det_exact))
            log10_det = float(sp.log(abs_det, 10).evalf(20))
            print(f"  Verified A51 @ A51.T == G_new! |det|={abs_det}, log10|det|={log10_det:.12f}", flush=True)
            w_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "witnesses", "gnew_51x51.json")
            os.makedirs(os.path.dirname(w_path), exist_ok=True)
            with open(w_path, "w") as f:
                json.dump({"matrix": A51.tolist(), "log10_abs_det": log10_det}, f)
            print(f"  Saved 51x51 witness to {w_path}!", flush=True)
        elif found_2 is not None:
            max_blocks = max(max_blocks, 2)
            best_blocks = [clqs3[i] for i in found_2]
            print(f"  Found 2 mutually orthogonal 12-cliques (39x51 exact realization)!", flush=True)
            if out_dir:
                K12_1 = S[list(best_blocks[0])]
                K12_2 = S[list(best_blocks[1])]
                A39_ord = np.vstack([A15[:12], K12_1, K12_2, A15[12:15]])
                G_full = build_gnew_51()
                idx_ord = list(range(12)) + list(range(12, 36)) + list(range(48, 51))
                assert np.array_equal(A39_ord @ A39_ord.T, G_full[np.ix_(idx_ord, idx_ord)]), "39x51 Gram mismatch!"
                base = os.path.splitext(os.path.basename(a15_path))[0]
                p39 = os.path.join(out_dir, f"a39_{base}.txt")
                np.savetxt(p39, A39_ord, fmt="%d")
                print(f"  Saved verified 39x51 realization to {p39}", flush=True)

    return {
        "N": N,
        "pruned1": len(idx1),
        "max_clq1": max_clq1,
        "pruned3": len(idx3),
        "max_clq3": max_clq3,
        "n_clq12_1": len(clqs1),
        "n_clq12_3": len(clqs3),
        "max_blocks": max_blocks,
    }


if __name__ == "__main__":
    a15_p = sys.argv[1]
    s_p = sys.argv[2]
    odir = sys.argv[3] if len(sys.argv) > 3 else ""
    res = analyze(a15_p, s_p, odir)
    print("SUMMARY:", json.dumps(res), flush=True)
