#!/usr/bin/env python3
"""
Stage-4.9 & Stage-5 deep analysis of G_new (43.345424891612):
  1) Enumerate all 308 exact 8-clique column profiles (sc > 0).
  2) Analyze Stage-4.8 solution polytope: min/max count of (s1,s2,s3) == (2,2,2) mod 4 columns,
     min/max count of |s_b|=3 columns, etc.
  3) Solve exact Stage-4.9 MILP: partition the 36 sc=1 columns into 3 groups G1, G2, G3 of 12 cols
     so that sum_{c in G1} s_b(c) == sum_{c in G2} s_b(c) == sum_{c in G3} s_b(c) for ALL 7 blocks b!
  4) Test exact CP-SAT realizability of the 15x51 submatrix (A+B+C+D+K3) constrained to the Stage-4.9 profiles!
"""
import time
import numpy as np
import sympy as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from itertools import product
from ortools.sat.python import cp_model

t0 = time.time()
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
print(f"Loaded {n_p} exact profiles ({time.time()-t0:.2f}s)", flush=True)

# Build the 37 Stage-4.8 equations: sum x = 51, and sum x_p * s_i * s_j = G8[i][j] for i <= j
rows = [np.ones(n_p)]
rhs = [51.0]
for i in range(8):
    for j in range(i, 8):
        rows.append(P[:, i] * P[:, j])
        rhs.append(float(G8[i][j]))
A48 = np.vstack(rows)
b48 = np.array(rhs)

# Polytope probes: min & max count of (s1 == 2 mod 4) columns!
is_mod2 = np.array([1.0 if (abs(p[4]) % 4 == 2) else 0.0 for p in profiles])
for sense, mult in [("MIN", 1.0), ("MAX", -1.0)]:
    res = milp(c=mult * is_mod2, integrality=np.ones(n_p), bounds=Bounds(0, 51),
               constraints=LinearConstraint(A48, b48, b48))
    if res.status == 0:
        val = int(round(np.dot(is_mod2, res.x)))
        print(f"  Stage-4.8 {sense} #(s1,s2,s3 == 2 mod 4) cols = {val} / 51", flush=True)
    else:
        print(f"  Stage-4.8 {sense} status={res.status}", flush=True)

# Also check Stage-4.9: K_3 3-way split!
# Variables:
#   For sc=3 profiles (114): x0[i] in [0, 15], sum x0 = 15
#   For sc=1 profiles (194): x1[j], x2[j], x3[j] in [0, 12], sum x1 = sum x2 = sum x3 = 12
#   And total count for sc=1 profile j is x1[j] + x2[j] + x3[j].
#   Constraints:
#     All 37 Stage-4.8 equations on (x0, x1+x2+x3)
#     sum x0 = 15, sum x1 = 12, sum x2 = 12, sum x3 = 12
#     For each block b in 0..6:
#       sum_j s_b(j) * x1[j] == sum_j s_b(j) * x2[j]
#       sum_j s_b(j) * x1[j] == sum_j s_b(j) * x3[j]
idx3 = [i for i, p in enumerate(profiles) if p[7] == 3]
idx1 = [i for i, p in enumerate(profiles) if p[7] == 1]
n3, n1 = len(idx3), len(idx1)
N_var = n3 + 3 * n1

eq_rows = []
eq_rhs = []

# 37 Stage-4.8 eqs
for r_idx in range(len(rows)):
    v = np.zeros(N_var)
    for k, pi in enumerate(idx3):
        v[k] = rows[r_idx][pi]
    for k, pi in enumerate(idx1):
        val = rows[r_idx][pi]
        v[n3 + k] = val
        v[n3 + n1 + k] = val
        v[n3 + 2*n1 + k] = val
    eq_rows.append(v)
    eq_rhs.append(rhs[r_idx])

# Group sizes: 15, 12, 12, 12
for grp, sz in [(0, 15.0), (1, 12.0), (2, 12.0), (3, 12.0)]:
    v = np.zeros(N_var)
    if grp == 0: v[:n3] = 1.0
    else: v[n3 + (grp-1)*n1 : n3 + grp*n1] = 1.0
    eq_rows.append(v)
    eq_rhs.append(sz)

# 7 blocks x 2 equalities: S_b^{(1)} - S_b^{(2)} = 0 and S_b^{(1)} - S_b^{(3)} = 0
for b in range(7):
    for grp2 in (2, 3):
        v = np.zeros(N_var)
        for k, pi in enumerate(idx1):
            sb = float(profiles[pi][b])
            v[n3 + k] = sb
            v[n3 + (grp2 - 1)*n1 + k] = -sb
        eq_rows.append(v)
        eq_rhs.append(0.0)

A49 = np.vstack(eq_rows)
b49 = np.array(eq_rhs)
# Minimize number of distinct columns or just find feasible solution!
t1 = time.time()
res49 = milp(c=np.zeros(N_var), integrality=np.ones(N_var), bounds=Bounds(0, 15),
             constraints=LinearConstraint(A49, b49, b49))
print(f"Stage-4.9 (K3 3-way balanced split) MILP: status={res49.status} ({res49.message}) ({time.time()-t1:.2f}s)", flush=True)

if res49.status == 0:
    sol = np.rint(res49.x).astype(int)
    # Build explicit 51-column assignment (profile, k3_group in {0,1,2,3})
    cols = []
    for k, pi in enumerate(idx3):
        for _ in range(sol[k]):
            cols.append((profiles[pi], 0))
    for grp in (1, 2, 3):
        for k, pi in enumerate(idx1):
            for _ in range(sol[n3 + (grp-1)*n1 + k]):
                cols.append((profiles[pi], grp))
    assert len(cols) == 51
    print(f"  Found 51-col Stage-4.9 assignment! Testing 15x51 (A+B+C+D+K3) CP-SAT 3-coloring...", flush=True)
    # K3 rows (3 rows) are FIXED by k3_group:
    #   grp 0: [1,1,1], grp 1: [-1,1,1], grp 2: [1,-1,1], grp 3: [1,1,-1]
    K3 = np.ones((3, 51), dtype=int)
    for c, (_, g) in enumerate(cols):
        if g > 0:
            K3[g - 1, c] = -1

    # CP-SAT for blocks b = 0, 1, 2, 3 (A, B, C, D):
    # Each block b has 3 rows: r = 3*b + 0, 1, 2.
    # For col c: if s_b == 3 -> all +1 (bool=1); if s_b == -3 -> all -1 (bool=0);
    # if s_b == +1 -> two 1s and one 0; if s_b == -1 -> one 1 and two 0s!
    t2 = time.time()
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
                target_ones = 2 if sb == 1 else 1
                vars_c = [model.NewBoolVar(f'x_{b}_{k}_{c}') for k in range(3)]
                model.Add(sum(vars_c) == target_ones)
                for k in range(3): x[3*b+k][c] = vars_c[k]

    # 1) Exact dot product = -1 with ALL 3 rows of K_3!
    # In {0,1} vars, a_c = 2*x - 1, so sum_c (2*x - 1)*K3[r,c] == -1
    # => 2 * sum_c x[i][c]*K3[r,c] == -1 + sum_c K3[r,c] = -1 + 27 = 26 => sum_c x[i][c]*K3[r,c] == 13!
    for i in range(12):
        for kr in range(3):
            model.Add(sum(x[i][c] * int(K3[kr, c]) for c in range(51)) == 13)

    # 2) Within each 3-row clique b, dot product between any 2 rows = +3 -> HD = 24!
    # Wait: since column sums are FIXED (15 cols with |s|=3, 36 cols with |s|=1),
    # within clique b, HD(r1, r2) == 24 iff EACH of the 3 rows gets the minority bit EXACTLY 12 times!
    for b in range(4):
        min_cols = [c for c in range(51) if abs(cols[c][0][b]) == 1]
        assert len(min_cols) == 36
        for k in range(3):
            # minority bit is (1 - x) if sb==1 else x
            min_terms = [(1 - x[3*b+k][c]) if cols[c][0][b] == 1 else x[3*b+k][c] for c in min_cols]
            model.Add(sum(min_terms) == 12)

    # 3) Between DIFFERENT cliques b1 < b2 in 0..3:
    # target dot product is +3 (HD=24) if (b1,b2) in plus3_pairs else -1 (HD=26)!
    for b1 in range(4):
        for b2 in range(b1 + 1, 4):
            hd_target = 24 if (b1, b2) in plus3_pairs else 26
            for k1 in range(3):
                r1 = 3*b1 + k1
                for k2 in range(3):
                    r2 = 3*b2 + k2
                    diffs = []
                    for c in range(51):
                        v1, v2 = x[r1][c], x[r2][c]
                        # If both are constants, compute directly
                        s1, s2 = cols[c][0][b1], cols[c][0][b2]
                        if abs(s1) == 3 and abs(s2) == 3:
                            if s1 != s2:
                                diffs.append(1)
                        elif abs(s1) == 3:
                            diffs.append((1 - v2) if s1 == 3 else v2)
                        elif abs(s2) == 3:
                            diffs.append((1 - v1) if s2 == 3 else v1)
                        else:
                            d = model.NewBoolVar(f'd_{r1}_{r2}_{c}')
                            model.Add(d >= v1 - v2)
                            model.Add(d >= v2 - v1)
                            model.Add(d <= v1 + v2)
                            model.Add(d <= 2 - v1 - v2)
                            diffs.append(d)
                    model.Add(sum(diffs) == hd_target)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 20.0
    solver.parameters.num_search_workers = 2
    st = solver.Solve(model)
    print(f"  Stage-4.9 15x51 (A+B+C+D+K3) CP-SAT: {solver.StatusName(st)} ({time.time()-t2:.2f}s)", flush=True)
EOF
