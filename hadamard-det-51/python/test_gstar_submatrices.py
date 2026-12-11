import json, time
import numpy as np
import sympy as sp
from ortools.sat.python import cp_model

with open("/tmp/gstar_stage48_sol.json") as f:
    data = json.load(f)
sol = data["sol"] # 51 x 6: [i0, i1, i2, sa, sb, sc]
m12_keys = [tuple(x) for x in data["m12_keys"]]

# Reconstruct M12 valid 12-bit vectors per key
M12 = sp.zeros(12, 12)
S = {2, 3, 4, 6, 8, 9, 10}
for i in range(12):
    for j in range(12):
        if i == j: M12[i, j] = 52
        elif (j - i) % 12 in S: M12[i, j] = 4
M12_inv = M12.inv()
den12 = 1
for v in M12_inv: den12 = sp.ilcm(den12, v.q)
M12_inv_int = np.array([[int(M12_inv[i, j] * den12) for j in range(12)] for i in range(12)], dtype=np.int64)

bits = ((np.arange(4096)[:, None] >> np.arange(12)) & 1) * 2 - 1
s_all = bits.sum(axis=1)
n_diff = np.sum(bits[:, :6] != bits[:, 6:], axis=1)
q_vals = np.einsum('ij,jk,ik->i', bits, M12_inv_int, bits)

key_to_masks = {k: [] for k in m12_keys}
key_to_nd = {}
for idx in range(4096):
    k = (int(s_all[idx]), int(q_vals[idx]))
    if k in key_to_masks:
        key_to_masks[k].append(idx)
        key_to_nd[k] = int(n_diff[idx])

# Save candidate masks for C++ profile-constrained SA!
with open("/tmp/gstar_m12_masks.txt", "w") as f:
    f.write(f"{len(m12_keys)}\n")
    for k in m12_keys:
        ms = key_to_masks[k]
        f.write(f"{len(ms)}")
        for m in ms: f.write(f" {m}")
        f.write("\n")
    for row in sol:
        f.write(" ".join(str(x) for x in row) + "\n")

sa = [row[3] for row in sol]
sb = [row[4] for row in sol]
sc = [row[5] for row in sol]
nd = [[key_to_nd[m12_keys[row[b]]] for row in sol] for b in range(3)]
print(f"K3 counts: sc=3: {sc.count(3)}, sc=1: {sc.count(1)}")
print(f"K6a sum dist: { {v: sa.count(v) for v in sorted(set(sa))} }")
print(f"K6b sum dist: { {v: sb.count(v) for v in sorted(set(sb))} }")
print(f"nd sums per copy: {[sum(nd[b]) for b in range(3)]} (target 144 each)")
print(f"M12 mask pool sizes for sol[0]: {[len(key_to_masks[m12_keys[sol[0][b]]]) for b in range(3)]}")

# Attack A1: CP-SAT feasibility of the 15x51 clique submatrix (K6a + K6b + K3) with prescribed (sa, sb, sc)!
t0 = time.time()
model = cp_model.CpModel()
# x[r][c] in {0, 1}, representing +/-1 via 2*x - 1
# Dot product of row r1 and r2: sum_c (2*x[r1,c]-1)*(2*x[r2,c]-1) = 51 - 2 * sum_c (x[r1,c] != x[r2,c])
# Target G*_{r1, r2} = +3 (same clique) => Hamming distance = 24
# Target G*_{r1, r2} = -1 (diff clique) => Hamming distance = 26
x = [[model.NewBoolVar(f'x_{r}_{c}') for c in range(51)] for r in range(15)]

# Fix K3 (rows 12,13,14) up to symmetry!
# Wait: columns with sc=3 MUST be (1,1,1)!
for c in range(51):
    # K6a (rows 0..5): sum(2*x - 1) = sa[c] => sum(x) = (6 + sa[c]) // 2
    model.Add(sum(x[r][c] for r in range(6)) == (6 + sa[c]) // 2)
    # K6b (rows 6..11): sum(x) = (6 + sb[c]) // 2
    model.Add(sum(x[r][c] for r in range(6, 12)) == (6 + sb[c]) // 2)
    # K3 (rows 12..14): sum(x) = (3 + sc[c]) // 2
    model.Add(sum(x[r][c] for r in range(12, 15)) == (3 + sc[c]) // 2)

def clique_id(r):
    return 0 if r < 6 else (1 if r < 12 else 2)

for r1 in range(15):
    for r2 in range(r1 + 1, 15):
        target_hd = 24 if clique_id(r1) == clique_id(r2) else 26
        diffs = []
        for c in range(51):
            d = model.NewBoolVar(f'd_{r1}_{r2}_{c}')
            model.Add(d >= x[r1][c] - x[r2][c])
            model.Add(d >= x[r2][c] - x[r1][c])
            model.Add(d <= x[r1][c] + x[r2][c])
            model.Add(d <= 2 - x[r1][c] - x[r2][c])
            diffs.append(d)
        model.Add(sum(diffs) == target_hd)

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 15.0
solver.parameters.num_search_workers = 2
status = solver.Solve(model)
print(f"Attack A1 (15x51 Clique K6+K6+K3 CP-SAT): {solver.StatusName(status)} ({time.time()-t0:.2f}s)", flush=True)
if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    C15 = [[1 if solver.Value(x[r][c]) else -1 for c in range(51)] for r in range(15)]
    with open("/tmp/gstar_clique15_sol.json", "w") as f:
        json.dump(C15, f)
    print("  Saved exact 15x51 clique submatrix to /tmp/gstar_clique15_sol.json!")
