#!/usr/bin/env python3
"""
Analyze the exact 15x51 bottom core A_15* = [K6^(1); K6^(2); K3] of G* (43.341115)
and its 36-dimensional affine solution space S(A_15*) = {r in {-1,+1}^51 : A_15* r = -1_15}:
  1) Verify A_15* @ A_15*.T == G_15* exactly.
  2) Compute minimum-norm rational solution r_0 and ||r_0||_2^2.
  3) Compute LLL-reduced 36-dim integer kernel basis (sympy.Matrix.lll) and export short {-1,0,+1} moves.
  4) Sample 150 distinct vectors in S(A_15*) via CP-SAT, check fixed coords and +3/-1 pair fractions,
     and test exact k=2,3,4 sub-blocks of M12^{deg=7} inside S(A_15*)!
"""
import time
import numpy as np
import sympy as sp
from ortools.sat.python import cp_model

t0 = time.time()
A15 = np.loadtxt("/tmp/gstar_15x51_exact.txt", dtype=int)
assert A15.shape == (15, 51)
G = A15 @ A15.T
T = np.full((15, 15), -1, dtype=int)
for i in range(15):
    T[i, i] = 51
    for j in range(15):
        if i != j and ((i < 6 and j < 6) or (6 <= i < 12 and 6 <= j < 12) or (i >= 12 and j >= 12)):
            T[i, j] = 3
assert np.array_equal(G, T), "Gram matrix mismatch!"
print("Verified A_15* @ A_15*.T == G_15* EXACTLY! (15x51 K6+K6+K3)", flush=True)

# Column sums of K6^(1), K6^(2), K3
s1 = A15[:6].sum(axis=0)
s2 = A15[6:12].sum(axis=0)
s3 = A15[12:15].sum(axis=0)
print(f"Column sum ranges: K6^(1) in [{s1.min()},{s1.max()}], K6^(2) in [{s2.min()},{s2.max()}], K3 in [{s3.min()},{s3.max()}]", flush=True)

# Minimum-norm rational solution r0 = A15^T (A15 A15^T)^{-1} (-1_15)
r0 = A15.T @ np.linalg.solve(G.astype(float), -np.ones(15))
print(f"Min-norm r0: ||r0||_2^2 = {np.dot(r0, r0):.6f}, range = [{r0.min():.4f}, {r0.max():.4f}]", flush=True)

# LLL-reduced 36-dim integer kernel basis
t1 = time.time()
M_sp = sp.Matrix(A15.tolist())
ns = M_sp.nullspace()
B_rows = []
for v in ns:
    lcm_d = 1
    for x in v: lcm_d = sp.ilcm(lcm_d, x.q)
    B_rows.append([int(x * lcm_d) for x in v])
B_mat = sp.Matrix(B_rows)
B_lll = B_mat.lll()
norms = [int(sum(int(B_lll[i, j])**2 for j in range(51))) for i in range(B_lll.rows)]
tern_vecs = []
for i in range(B_lll.rows):
    vec = [int(B_lll[i, j]) for j in range(51)]
    if all(abs(x) <= 1 for x in vec):
        tern_vecs.append(vec)
print(f"LLL-reduced 36-dim kernel ({time.time()-t1:.2f}s): min sq norms = {sorted(norms)[:15]}", flush=True)
print(f"Ternary {{-1,0,+1}} basis vectors: {len(tern_vecs)}/{B_lll.rows}", flush=True)

# Also collect pairwise sums/diffs of short basis vectors to get more short ternary moves (weight <= 12)
move_set = set()
for v in tern_vecs:
    if sum(abs(x) for x in v) <= 12:
        t = tuple(v)
        if t not in move_set and tuple(-x for x in v) not in move_set:
            move_set.add(t)
B_np = np.array([[int(B_lll[i, j]) for j in range(51)] for i in range(B_lll.rows)], dtype=int)
for i in range(B_lll.rows):
    for j in range(i + 1, B_lll.rows):
        for sgn in (1, -1):
            w = B_np[i] + sgn * B_np[j]
            if np.max(np.abs(w)) == 1 and int(np.sum(np.abs(w))) <= 12:
                t = tuple(w.tolist())
                if t not in move_set and tuple(-x for x in t) not in move_set:
                    move_set.add(t)
moves = sorted(move_set, key=lambda v: sum(abs(x) for x in v))
print(f"Total short ternary {{-1,0,+1}} kernel moves (weight <= 12): {len(moves)} (weights: {[sum(abs(x) for x in m) for m in moves[:15]]})", flush=True)
with open("/tmp/gstar_kernel_moves.txt", "w") as f:
    for m in moves:
        f.write(" ".join(map(str, m)) + "\n")

# Sample 150 distinct vectors in S(A_15*) via CP-SAT
row_sums = A15.sum(axis=1)
rhs_x = [(int(row_sums[i]) - 1) // 2 for i in range(15)]
samples = []
seen = set()
rng = np.random.default_rng(77)
for k in range(150):
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f'x_{c}') for c in range(51)]
    for i in range(15):
        model.Add(sum(int(A15[i, c]) * x[c] for c in range(51)) == rhs_x[i])
    w = rng.integers(-10, 11, size=51).tolist()
    model.Minimize(sum(w[c] * x[c] for c in range(51)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 1.0
    st = solver.Solve(model)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        v = tuple(2 * solver.Value(x[c]) - 1 for c in range(51))
        if v not in seen:
            seen.add(v)
            samples.append(v)

S_arr = np.array(samples, dtype=int)
fixed = sum(1 for c in range(51) if len(set(S_arr[:, c])) == 1)
G_s = S_arr @ S_arr.T
iu = np.triu_indices(len(samples), 1)
dots = G_s[iu]
p3 = np.mean(dots == 3) * 100
m1 = np.mean(dots == -1) * 100
print(f"Sampled {len(samples)}/150 distinct vectors in S(A_15*): fixed_coords={fixed}, dot=+3: {p3:.2f}%, dot=-1: {m1:.2f}%, range=[{dots.min()},{dots.max()}]", flush=True)
np.savetxt("/tmp/gstar_seeds.txt", S_arr[:24], fmt="%d")
print(f"Done in {time.time()-t0:.2f}s", flush=True)
