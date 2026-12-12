#!/usr/bin/env python3
"""
Deep analysis of G_new (43.345424891612) 15x51 (A+B+C+D+K3) coupling wall:
  1) Probe Stage-4.8 polytope for extreme alignments of |sA|,|sB|,|sC|,|sD| = 3.
  2) Generate 6 diverse Stage-4.9 (K3 3-way balanced) 51-column assignments.
  3) Test CP-SAT directly on the most-aligned Stage-4.9 assignment for 15x51 (A+B+C+D+K3).
  4) Export all 6 assignments to /tmp/gnew_s49_{k}.txt for C++ Parallel Tempering 3-coloring SA.
"""
import time
import numpy as np
import sympy as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from itertools import product
from ortools.sat.python import cp_model

sizes = [3, 3, 3, 3, 12, 12, 12, 3]
plus3_pairs = {(0,2), (0,3), (1,2), (1,3)}
G8 = [[0]*8 for _ in range(8)]
for i in range(8):
    m = sizes[i]
    G8[i][i] = m * (48 + 3 * m)
    for j in range(i + 1, 8):
        val = 3 if (i, j) in plus3_pairs else -1
        G8[i][j] = G8[j][i] = sizes[i] * sizes[j] * val

G8_inv = sp.Matrix(G8).inv()
Q_ex = G8_inv - sp.diag(*[sp.Rational(1, 48 * sz) for sz in sizes])
den_q = 1
for val in Q_ex: den_q = sp.ilcm(den_q, val.q)
Q_int = np.array([[int(Q_ex[i, j] * den_q) for j in range(8)] for i in range(8)], dtype=np.int64)
target_q_int = -(den_q // 16)

m0_tuples = np.array(list(product([-3, -1, 1, 3], repeat=4)), dtype=np.int64)
k_tuples = np.array([(s1, s2, s3, sc) for s1 in range(-12, 13, 2)
                     for s2 in range(-12, 13, 2)
                     for s3 in range(-12, 13, 2)
                     for sc in (1, 3)], dtype=np.int64)
Q_LL = Q_int[:4, :4]; Q_RR = Q_int[4:, 4:]; Q_LR = Q_int[:4, 4:]
val_L = np.einsum('ij,jk,ik->i', m0_tuples, Q_LL, m0_tuples)
val_R = np.einsum('ij,jk,ik->i', k_tuples, Q_RR, k_tuples)
cross = 2 * (m0_tuples @ Q_LR @ k_tuples.T)
tot = val_L[:, None] + val_R[None, :] + cross
ii, jj = np.where(tot == target_q_int)
profiles = [tuple(m0_tuples[i].tolist() + k_tuples[j].tolist()) for i, j in zip(ii, jj)]
n_p = len(profiles)
P = np.array(profiles, dtype=float)

rows = [np.ones(n_p)]; rhs = [51.0]
for i in range(8):
    for j in range(i, 8):
        rows.append(P[:, i] * P[:, j]); rhs.append(float(G8[i][j]))
A48 = np.vstack(rows); b48 = np.array(rhs)

# Count how many of A,B,C,D have |s|=3 in each profile
n_fixed4 = np.array([sum(1 for b in range(4) if abs(p[b]) == 3) for p in profiles], dtype=float)
is_all4_fixed = np.array([1.0 if sum(1 for b in range(4) if abs(p[b]) == 3) == 4 else 0.0 for p in profiles])
# Number of pairs (b1 < b2 in 0..3) where BOTH have |s|=1 (nonlinear XOR terms in CP-SAT!)
n_xor_pairs = np.array([
    sum(1 for b1 in range(4) for b2 in range(b1+1, 4) if abs(p[b1]) == 1 and abs(p[b2]) == 1)
    for p in profiles
], dtype=float)

rng = np.random.default_rng(2026)
objectives = [
    ("min_xor_pairs", n_xor_pairs),
    ("max_all4_fixed", -is_all4_fixed - 0.01 * n_fixed4),
    ("max_xor_pairs", -n_xor_pairs),
    ("rand_1", rng.normal(size=n_p)),
    ("rand_2", rng.normal(size=n_p)),
    ("rand_3", rng.normal(size=n_p)),
]

def solve_k3_split(sol_counts):
    cols_sc3, cols_sc1 = [], []
    for i, cnt in enumerate(sol_counts):
        for _ in range(cnt):
            if profiles[i][7] == 3: cols_sc3.append(profiles[i])
            else: cols_sc1.append(profiles[i])
    m_part = cp_model.CpModel()
    gvar = [[m_part.NewBoolVar(f'g_{c}_{g}') for g in range(3)] for c in range(36)]
    for c in range(36): m_part.Add(sum(gvar[c]) == 1)
    for g in range(3): m_part.Add(sum(gvar[c][g] for c in range(36)) == 12)
    for b in range(7):
        s_tot = sum(p[b] for p in cols_sc1)
        if s_tot % 3 != 0:
            return None
        tgt = s_tot // 3
        for g in range(3):
            m_part.Add(sum(cols_sc1[c][b] * gvar[c][g] for c in range(36)) == tgt)
    spart = cp_model.CpSolver()
    spart.parameters.max_time_in_seconds = 5.0
    st = spart.Solve(m_part)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    cols = [(p, 0) for p in cols_sc3]
    for c in range(36):
        g = [k for k in range(3) if spart.Value(gvar[c][k]) == 1][0] + 1
        cols.append((cols_sc1[c], g))
    return cols

exported = []
for idx, (name, c_vec) in enumerate(objectives):
    res = milp(c=c_vec, integrality=np.ones(n_p), bounds=Bounds(0, 51),
               constraints=LinearConstraint(A48, b48, b48), options={"time_limit": 60.0})
    if res.x is None: continue
    sol = np.rint(res.x).astype(int)
    xor_tot = int(round(np.dot(n_xor_pairs, sol)))
    all4_tot = int(round(np.dot(is_all4_fixed, sol)))
    supp = int(np.sum(sol > 0))
    cols = solve_k3_split(sol)
    ok = cols is not None
    print(f"[{idx}] {name:15s}: supp={supp:2d}, all4_fixed={all4_tot:2d}, xor_pairs={xor_tot:3d}, K3_split={'OK' if ok else 'FAIL'}", flush=True)
    if ok:
        path = f"/tmp/gnew_s49_{idx}.txt"
        with open(path, "w") as f:
            for p, g in cols:
                f.write(" ".join(map(str, list(p) + [g])) + "\n")
        exported.append((idx, name, path, cols))

# Test CP-SAT 15x51 on the minimum-XOR-pairs solution (idx 0)!
if exported:
    idx, name, path, cols = exported[0]
    t0 = time.time()
    K3 = np.ones((3, 51), dtype=int)
    for c, (_, g) in enumerate(cols):
        if g > 0: K3[g - 1, c] = -1
    model = cp_model.CpModel()
    x = [[None]*51 for _ in range(12)]
    for b in range(4):
        for c in range(51):
            sb = cols[c][0][b]
            if sb == 3:
                for k in range(3): x[3*b+k][c] = model.NewConstant(1)
            elif sb == -3:
                for k in range(3): x[3*b+k][c] = model.NewConstant(0)
            else:
                t_ones = 2 if sb == 1 else 1
                vs = [model.NewBoolVar(f'x_{b}_{k}_{c}') for k in range(3)]
                model.Add(sum(vs) == t_ones)
                for k in range(3): x[3*b+k][c] = vs[k]
    for i in range(12):
        for kr in range(3):
            model.Add(sum(x[i][c] * int(K3[kr, c]) for c in range(51)) == 13)
    for b in range(4):
        min_cols = [c for c in range(51) if abs(cols[c][0][b]) == 1]
        for k in range(3):
            model.Add(sum((1 - x[3*b+k][c]) if cols[c][0][b] == 1 else x[3*b+k][c] for c in min_cols) == 12)
    for b1 in range(4):
        for b2 in range(b1 + 1, 4):
            hd_t = 24 if (b1, b2) in plus3_pairs else 26
            for k1 in range(3):
                r1 = 3*b1 + k1
                for k2 in range(3):
                    r2 = 3*b2 + k2
                    diffs = []
                    for c in range(51):
                        s1, s2 = cols[c][0][b1], cols[c][0][b2]
                        v1, v2 = x[r1][c], x[r2][c]
                        if abs(s1) == 3 and abs(s2) == 3:
                            if s1 != s2: diffs.append(1)
                        elif abs(s1) == 3:
                            diffs.append((1 - v2) if s1 == 3 else v2)
                        elif abs(s2) == 3:
                            diffs.append((1 - v1) if s2 == 3 else v1)
                        else:
                            d = model.NewBoolVar(f'd_{r1}_{r2}_{c}')
                            model.Add(d >= v1 - v2); model.Add(d >= v2 - v1)
                            model.Add(d <= v1 + v2); model.Add(d <= 2 - v1 - v2)
                            diffs.append(d)
                    model.Add(sum(diffs) == hd_t)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 15.0
    solver.parameters.num_search_workers = 2
    st = solver.Solve(model)
    print(f"CP-SAT 15x51 on {name}: {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)
