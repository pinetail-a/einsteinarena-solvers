#!/usr/bin/env python3
"""
Route A: Generate diverse Stage-4.9 vertices of G_new (43.345424891612)
with the exact mod-3 K3-split condition enforced inside the MILP,
and filter them with the ~0.15s Stage-5.0 single-block CP-SAT test.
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
is_sc1 = (P[:, 7] == 1.0).astype(float)

# Variables: x_0..x_{n_p-1} in [0, 51], plus q_0..q_6 in [-200, 200] enforcing sum_{sc=1} p[b]*x = 3*q_b
n_vars = n_p + 7
rows = []
rhs = []
# sum x = 51
r0 = np.zeros(n_vars); r0[:n_p] = 1.0; rows.append(r0); rhs.append(51.0)
for i in range(8):
    for j in range(i, 8):
        r = np.zeros(n_vars); r[:n_p] = P[:, i] * P[:, j]
        rows.append(r); rhs.append(float(G8[i][j]))
for b in range(7):
    r = np.zeros(n_vars); r[:n_p] = P[:, b] * is_sc1; r[n_p + b] = -3.0
    rows.append(r); rhs.append(0.0)
A49 = np.vstack(rows); b49 = np.array(rhs)
lb = np.concatenate([np.zeros(n_p), -200.0 * np.ones(7)])
ub = np.concatenate([51.0 * np.ones(n_p), 200.0 * np.ones(7)])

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
        if s_tot % 3 != 0: return None
        tgt = s_tot // 3
        for g in range(3):
            m_part.Add(sum(cols_sc1[c][b] * gvar[c][g] for c in range(36)) == tgt)
    spart = cp_model.CpSolver()
    spart.parameters.max_time_in_seconds = 2.0
    st = spart.Solve(m_part)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE): return None
    cols = [(p, 0) for p in cols_sc3]
    for c in range(36):
        g = [k for k in range(3) if spart.Value(gvar[c][k]) == 1][0] + 1
        cols.append((cols_sc1[c], g))
    return cols

def check_single_s50(cols, b, timeout_s=2.0):
    K3 = np.ones((3, 51), dtype=int)
    for c, (_, g) in enumerate(cols):
        if g > 0: K3[g - 1, c] = -1
    s_k12 = [[cols[c][0][4+m] for c in range(51)] for m in range(3)]
    sum_sk12 = [sum(s_k12[m]) for m in range(3)]
    model = cp_model.CpModel()
    x = [[None]*51 for _ in range(3)]
    for c in range(51):
        sb = cols[c][0][b]
        if sb == 3:
            for k in range(3): x[k][c] = model.NewConstant(1)
        elif sb == -3:
            for k in range(3): x[k][c] = model.NewConstant(0)
        else:
            vs = [model.NewBoolVar(f'x_{k}_{c}') for k in range(3)]
            model.Add(sum(vs) == (2 if sb == 1 else 1))
            for k in range(3): x[k][c] = vs[k]
    min_cols = [c for c in range(51) if abs(cols[c][0][b]) == 1]
    for k in range(3):
        for kr in range(3):
            model.Add(sum(x[k][c] * int(K3[kr, c]) for c in range(51)) == 13)
        for m in range(3):
            rhs_m = sum_sk12[m] - 12
            if rhs_m % 2 != 0: return "INFEASIBLE"
            model.Add(sum(x[k][c] * s_k12[m][c] for c in range(51)) == rhs_m // 2)
        model.Add(sum((1 - x[k][c]) if cols[c][0][b] == 1 else x[k][c] for c in min_cols) == 12)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timeout_s
    solver.parameters.num_search_workers = 2
    return solver.StatusName(solver.Solve(model))

rng = np.random.default_rng(2027)
seen_sols = set()
n_s49 = 0
n_clean = 0
t0 = time.time()
for trial in range(60):
    c_vec = np.zeros(n_vars)
    c_vec[:n_p] = rng.choice([-1.0, 0.0, 1.0], size=n_p, p=[0.05, 0.90, 0.05])
    res = milp(c=c_vec, integrality=np.ones(n_vars), bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A49, b49, b49),
               options={"time_limit": 3.5, "mip_rel_gap": 0.5})
    if res.x is None:
        print(f"trial {trial:2d}: MILP_TIMEOUT ({time.time()-t0:.1f}s)", flush=True)
        continue
    sol = tuple(np.rint(res.x[:n_p]).astype(int).tolist())
    if sol in seen_sols:
        continue
    seen_sols.add(sol)
    cols = solve_k3_split(sol)
    if cols is None:
        print(f"trial {trial:2d}: K3_split=FAIL", flush=True)
        continue
    n_s49 += 1
    sts = [check_single_s50(cols, b) for b in range(4)]
    all_ok = all(s in ("OPTIMAL", "FEASIBLE") for s in sts)
    print(f"trial {trial:2d}: Stage-5.0 singles = {sts} -> {'CLEAN!' if all_ok else 'FILTERED'} ({time.time()-t0:.1f}s)", flush=True)
    if all_ok:
        path = f"/tmp/gnew_s50_clean_{n_clean}.txt"
        with open(path, "w") as f:
            for p, g in cols:
                f.write(" ".join(map(str, list(p) + [g])) + "\n")
        n_clean += 1
print(f"Summary: {n_clean}/{n_s49} Stage-4.9 vertices passed all 4 single-block Stage-5.0 checks!", flush=True)
