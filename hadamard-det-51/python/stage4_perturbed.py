import json, math, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

with open("/tmp/perturbed_hm_pass.json") as f:
    hm_hits = json.load(f)

def stage4_check(h):
    parts = h["parts"]
    vb = h["vb"]
    dm = h["dm"]

    G = np.full((51, 51), -1.0)
    np.fill_diagonal(G, 51.0)
    starts = []
    idx = 0
    for sz in parts:
        starts.append(idx)
        G[idx:idx+sz, idx:idx+sz] = 3.0
        np.fill_diagonal(G[idx:idx+sz, idx:idx+sz], 51.0)
        idx += sz
    used_in_blk = {}
    t_verts = []
    for b in vb:
        off = used_in_blk.get(b, 0)
        t_verts.append(starts[b] + off)
        used_in_blk[b] = off + 1
    for a in range(len(t_verts)):
        for b in range(len(t_verts)):
            if dm[a][b] != 0:
                G[t_verts[a], t_verts[b]] += dm[a][b]

    Ginv = np.linalg.inv(G)

    # Twin classes: identical off-diagonal rows + uniform internal entry
    twins = []
    assigned = [False] * 51
    for u in range(51):
        if assigned[u]: continue
        cls = [u]
        assigned[u] = True
        for v in range(u + 1, 51):
            if assigned[v]: continue
            ok = True
            for w in range(51):
                if w == u or w == v: continue
                if G[u, w] != G[v, w]:
                    ok = False
                    break
            if ok and (len(cls) == 1 or G[u, v] == G[cls[0], cls[1]]):
                cls.append(v)
                assigned[v] = True
        twins.append(cls)

    m = len(twins)
    sizes = [len(c) for c in twins]

    # Exact quadratic form: c^T Ginv c = const0 + s^T Wf s
    # Ellipsoid majorant: s^T W_pd s <= 1.0, where W_pd = P^T Ginv P (strictly PD!)
    # and c^T Ginv c = s^T W_pd s + sum_i alpha_i * (r_i - s_i^2 / r_i), alpha_i = (d_i - o_i) > 0!
    P = np.zeros((51, m))
    alpha = np.zeros(m)
    for i, cls in enumerate(twins):
        r = len(cls)
        for u in cls:
            P[u, i] = 1.0 / r
        if r >= 2:
            alpha[i] = Ginv[cls[0], cls[0]] - Ginv[cls[0], cls[1]]
            assert alpha[i] > 0

    W_pd = P.T @ Ginv @ P
    Q = np.zeros((m, m), dtype=np.int64)
    for i in range(m):
        for j in range(m):
            Q[i, j] = int(round(G[np.ix_(twins[i], twins[j])].sum()))

    # Cholesky on reversed order: U = cholesky(W_pd[::-1, ::-1]).T
    # ||U @ s_rev||^2 == s^T W_pd s
    L = np.linalg.cholesky(W_pd[::-1, ::-1])
    U = L.T

    domains = [list(range(-r, r + 1, 2)) for r in sizes]
    profiles = []
    cur = [0] * m
    TOL = 1e-6

    def dfs(idx, partial_sq, partial_orth):
        if idx < 0:
            if abs(partial_sq + partial_orth - 1.0) < TOL:
                s_vec = cur[::-1]
                for x in s_vec:
                    if x != 0:
                        if x < 0:
                            return
                        break
                profiles.append(tuple(s_vec))
            return
        orig = m - 1 - idx
        dot = 0.0
        Ui = U[idx]
        for b in range(idx + 1, m):
            dot += Ui[b] * cur[b]
        diag = Ui[idx]
        # Remaining budget for BOTH remaining partial_sq AND remaining partial_orth!
        # Note remaining partial_orth >= 0 ALWAYS!
        rem = 1.0 - partial_sq - partial_orth + TOL
        if rem < 0:
            return
        rad = math.sqrt(rem)
        lo = (-rad - dot) / diag - 1e-9
        hi = (rad - dot) / diag + 1e-9
        r_orig = sizes[orig]
        a_orig = alpha[orig]
        for val in domains[orig]:
            if val < lo or val > hi:
                continue
            term = diag * val + dot
            nsq = partial_sq + term * term
            north = partial_orth + (a_orig * (r_orig - (val * val) / r_orig) if r_orig >= 2 else 0.0)
            if nsq + north <= 1.0 + TOL:
                cur[idx] = val
                dfs(idx - 1, nsq, north)

    dfs(m - 1, 0.0, 0.0)
    nprof = len(profiles)
    if nprof == 0:
        return m, sizes, 0, "INFEASIBLE (0 profiles)"

    rows_A = [[1.0] * nprof]
    rhs_b = [51.0]
    for i in range(m):
        for j in range(i, m):
            rows_A.append([float(p[i] * p[j]) for p in profiles])
            rhs_b.append(float(Q[i, j]))
    A_mat = np.array(rows_A)
    b_vec = np.array(rhs_b)
    res = milp(c=np.zeros(nprof), integrality=np.ones(nprof), bounds=Bounds(0, 51),
               constraints=LinearConstraint(A_mat, b_vec, b_vec))
    status = "FEASIBLE!!" if res.success else f"INFEASIBLE"
    return m, sizes, nprof, status

for i, h in enumerate(hm_hits):
    t0 = time.time()
    m, sizes, nprof, status = stage4_check(h)
    print(f"[{i:2d}] {h['score']:.12f} {str(h['parts']):28s} {h['desc']:30s} | twins={m} {sizes} | profs={nprof:5d} -> {status} ({time.time()-t0:.2f}s)", flush=True)
