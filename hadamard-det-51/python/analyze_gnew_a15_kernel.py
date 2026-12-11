#!/usr/bin/env python3
"""
Direct analysis of the solution space S(A_15) = { r in {+-1}^51 : A_15 r = -1_15 }
for the exact E=0 15x51 G_new core A_15 (A+B+C+D+K_3):
  1) Exact projection r_0 = -A_15^T G_15^{-1} 1_15 and correlation with Stage-4.9 K_12 column sums!
  2) Exact Smith Normal Form & LLL-reduced kernel basis of A_15.
  3) CP-SAT direct check:
       (a) Is S(A_15) non-empty? Enumerate/sample diverse solutions r in S(A_15).
       (b) Check exact compatibility with Stage-4.9 K_12 column sums (for 1, 2, 3, ..., 12 rows!).
       (c) Check pairwise dot-product distribution among sampled S(A_15) vectors & max +3 clique!
       (d) Direct CP-SAT for k mutually +3-correlated rows in S(A_15) (k = 2, 3, 4, 6).
"""
import time
import numpy as np
import sympy as sp
from ortools.sat.python import cp_model
from collections import Counter

t0 = time.time()
A15 = np.loadtxt("/tmp/gnew_15x51_exact.txt", dtype=int)
assert A15.shape == (15, 51)
G15 = A15 @ A15.T
G15_inv = np.linalg.inv(G15.astype(float))

# 1) Minimum-norm real solution r_0 = -A_15^T G_15^{-1} 1_15
ones15 = np.ones(15, dtype=float)
r0 = -A15.T @ (G15_inv @ ones15)
norm2_r0 = float(r0 @ r0)
print(f"=== 1. Exact Projection r_0 = -A_15^T G_15^{{-1}} 1_15 ===")
print(f"  ||r_0||_2^2 = {norm2_r0:.6f}, remaining ||v||_2^2 = {51.0 - norm2_r0:.6f}")
print(f"  min(r_0) = {r0.min():.4f}, max(r_0) = {r0.max():.4f}, mean(r_0) = {r0.mean():.4f}")

# Compare r_0 with the required K_12 column sums from /tmp/gnew_s49_3.txt!
cols_s49 = [list(map(int, line.split())) for line in open("/tmp/gnew_s49_3.txt")]
s_k12 = np.array([[c[4], c[5], c[6]] for c in cols_s49], dtype=float)  # shape (51, 3)
s_k12_tot = s_k12.sum(axis=1)  # sum of all 36 K_12 rows per column!
# Note: for ANY 36 rows in S(A_15), their column-sum vector s_tot = sum_{i=1}^{36} r_i MUST satisfy:
#   A_15 s_tot = -36 * 1_15 !!
err_s49_tot = A15 @ s_k12_tot + 36.0 * ones15
print(f"  Check A_15 @ (s1+s2+s3) == -36*1_15: max_abs_err = {np.max(np.abs(err_s49_tot)):.4f}")
for b_idx, blk_name in enumerate(["K12_1", "K12_2", "K12_3"]):
    err_b = A15 @ s_k12[:, b_idx] + 12.0 * ones15
    print(f"  Check A_15 @ s_{blk_name} == -12*1_15: max_abs_err = {np.max(np.abs(err_b)):.4f}, err_vec = {err_b.astype(int).tolist()}")

# 2) Exact integer system A_15 x = b (x in {0,1}^51)
# r = 2*x - 1 => 2 A_15 x = A_15 1 - 1 => A_15 x = (A_15 1 - 1) // 2
rhs_2 = A15.sum(axis=1) - 1
assert np.all(rhs_2 % 2 == 0)
b_vec = rhs_2 // 2
print(f"\n=== 2. Linear System A_15 x = b (x in {{0,1}}^51) ===")
print(f"  b = {b_vec.tolist()}")

# Check exact Smith Normal Form / rank over Z and mod 2, 4
A_sp = sp.Matrix(A15.tolist())
# Compute kernel basis via rref over Q -> clear denominators -> integer basis of ker(A_15) (dim 36)
ns = A_sp.nullspace()
print(f"  dim(ker(A_15)) = {len(ns)}")
# Convert nullspace basis to integer matrix (36 x 51)
B_ker = []
for v in ns:
    lcm_d = 1
    for x in v:
        lcm_d = sp.ilcm(lcm_d, x.q)
    B_ker.append([int(x * lcm_d) for x in v])
B_ker = np.array(B_ker, dtype=object)
# LLL reduce B_ker via sympy DomainMatrix if available!
try:
    from sympy.polys.matrices import DomainMatrix
    from sympy.polys.domains import ZZ
    dm = DomainMatrix([[ZZ(int(val)) for val in row] for row in B_ker], (len(B_ker), 51), ZZ)
    t_lll = time.time()
    dm_lll = dm.lll()
    B_lll = np.array([[int(dm_lll[i, j].element) for j in range(51)] for i in range(len(B_ker))], dtype=int)
    norms = [int(np.dot(row, row)) for row in B_lll]
    print(f"  LLL-reduced integer kernel basis (36x51) in {time.time()-t_lll:.2f}s:")
    print(f"    squared norms (min..max): {sorted(norms)[:10]} ... {sorted(norms)[-5:]}")
    # Check how many kernel vectors are in {-1, 0, +1}^51 (support size = norm^2)!
    short_cnt = sum(1 for row in B_lll if np.max(np.abs(row)) == 1)
    print(f"    basis vectors with entries in {{-1,0,+1}}: {short_cnt}/36")
except Exception as e:
    print(f"  LLL skipped: {e}")

# 3) CP-SAT: sample diverse solutions in S(A_15) with random linear objectives!
print(f"\n=== 3. CP-SAT Direct Sampling of S(A_15) ===")
rng = np.random.default_rng(42)
samples = []
seen = set()
t_s = time.time()
for trial in range(150):
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f'x_{c}') for c in range(51)]
    for i in range(15):
        model.Add(sum(int(A15[i, c]) * x[c] for c in range(51)) == int(b_vec[i]))
    # Random direction in {-100..100}^51 to hit extreme points of S(A_15)
    w = rng.integers(-100, 101, size=51)
    model.Maximize(sum(int(w[c]) * x[c] for c in range(51)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 1.0
    st = solver.Solve(model)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        r = tuple(2 * solver.Value(x[c]) - 1 for c in range(51))
        if r not in seen:
            seen.add(r)
            samples.append(r)
    elif trial == 0:
        print(f"  S(A_15) FIRST TRIAL STATUS: {solver.StatusName(st)}")
        break

print(f"  Found {len(samples)} distinct vectors in S(A_15) across 150 trials ({time.time()-t_s:.2f}s)")
if samples:
    S_mat = np.array(samples, dtype=int)
    # Verify all satisfy A_15 r = -1_15
    assert np.all(A15 @ S_mat.T == -1)
    dots = S_mat @ S_mat.T
    off_dots = dots[np.triu_indices(len(samples), 1)]
    cnt = Counter(off_dots.tolist())
    print(f"  Pairwise dot products among {len(samples)} sampled S(A_15) vectors:")
    print(f"    top counts: {sorted(cnt.items(), key=lambda kv: -kv[1])[:12]}")
    print(f"    count of +3 pairs: {cnt.get(3, 0)} / {len(off_dots)} ({100.0*cnt.get(3,0)/max(1,len(off_dots)):.2f}%)")
    print(f"    count of -1 pairs: {cnt.get(-1, 0)} / {len(off_dots)} ({100.0*cnt.get(-1,0)/max(1,len(off_dots)):.2f}%)")
    # Mean vector of samples vs r_0
    emp_mean = S_mat.mean(axis=0)
    corr = np.corrcoef(emp_mean, r0)[0, 1]
    print(f"  Correlation(empirical mean of S(A_15), r_0) = {corr:.4f}")
    # Check if any coordinate is FIXED across all samples!
    fixed_coords = [c for c in range(51) if abs(emp_mean[c]) > 0.99]
    print(f"  Coordinates fixed across all {len(samples)} samples: {fixed_coords}")

# 4) Direct CP-SAT for k mutually +3-correlated rows in S(A_15) (NO column-sum restriction!)
print(f"\n=== 4. Direct CP-SAT for k mutually +3-correlated rows in S(A_15) ===")
for k_rows in [2, 3, 4, 6]:
    t_k = time.time()
    model = cp_model.CpModel()
    X = [[model.NewBoolVar(f'x_{r}_{c}') for c in range(51)] for r in range(k_rows)]
    for r in range(k_rows):
        for i in range(15):
            model.Add(sum(int(A15[i, c]) * X[r][c] for c in range(51)) == int(b_vec[i]))
    # Pairwise dot product == +3 <=> Hamming distance == 24
    for r1 in range(k_rows):
        for r2 in range(r1 + 1, k_rows):
            diffs = []
            for c in range(51):
                d = model.NewBoolVar(f'd_{r1}_{r2}_{c}')
                model.Add(d >= X[r1][c] - X[r2][c])
                model.Add(d >= X[r2][c] - X[r1][c])
                model.Add(d <= X[r1][c] + X[r2][c])
                model.Add(d <= 2 - X[r1][c] - X[r2][c])
                diffs.append(d)
            model.Add(sum(diffs) == 24)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    solver.parameters.num_search_workers = 2
    st = solver.Solve(model)
    print(f"  k={k_rows} mutually +3 rows in S(A_15): {solver.StatusName(st)} ({time.time()-t_k:.2f}s)", flush=True)
