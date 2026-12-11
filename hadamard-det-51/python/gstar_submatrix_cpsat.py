import json, time
import numpy as np
import sympy as sp
from ortools.sat.python import cp_model

with open("/tmp/gstar_stage48_sol.json") as f:
    data = json.load(f)
sol = data["sol"]
m12_keys = [tuple(x) for x in data["m12_keys"]]

# Recompute nd per m12_key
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
key_to_nd = {}
for idx in range(4096):
    k = (int(s_all[idx]), int(q_vals[idx]))
    if k not in key_to_nd:
        key_to_nd[k] = int(n_diff[idx])

sa = [row[3] for row in sol]
sb = [row[4] for row in sol]
sc = [row[5] for row in sol]
nd = [[key_to_nd[m12_keys[row[b]]] for row in sol] for b in range(3)]

# --- TEST 1: K6a alone (6x51) with strong row symmetry breaking ---
def test_k6(sums, name):
    t0 = time.time()
    model = cp_model.CpModel()
    # Sort columns by sum to make symmetry breaking cleaner
    s_sorted = sorted(sums)
    x = [[model.NewBoolVar(f'x_{r}_{c}') for c in range(51)] for r in range(6)]
    for c in range(51):
        model.Add(sum(x[r][c] for r in range(6)) == (6 + s_sorted[c]) // 2)
    for r1 in range(6):
        for r2 in range(r1 + 1, 6):
            diffs = []
            for c in range(51):
                d = model.NewBoolVar(f'd_{r1}_{r2}_{c}')
                model.Add(d != 0).OnlyEnforceIf(x[r1][c] != x[r2][c])
                model.Add(d == 0).OnlyEnforceIf(x[r1][c] == x[r2][c])
                diffs.append(d)
            model.Add(sum(diffs) == 24)
    # Row symmetry breaking by row sum
    rsums = [sum(x[r][c] for c in range(51)) for r in range(6)]
    for r in range(5):
        model.Add(rsums[r] <= rsums[r + 1])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    solver.parameters.num_search_workers = 2
    st = solver.Solve(model)
    print(f"Test 1 ({name}, 6x51): {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)
    return st

# Wait: in CP-SAT, `OnlyEnforceIf(a != b)` isn't valid syntax; use AddBoolXor or linear inequalities!
def add_xor(model, a, b, name):
    d = model.NewBoolVar(name)
    model.Add(d >= a - b)
    model.Add(d >= b - a)
    model.Add(d <= a + b)
    model.Add(d <= 2 - a - b)
    return d

def test_k6_clean(sums, name):
    t0 = time.time()
    model = cp_model.CpModel()
    s_sorted = sorted(sums)
    x = [[model.NewBoolVar(f'x_{r}_{c}') for c in range(51)] for r in range(6)]
    for c in range(51):
        model.Add(sum(x[r][c] for r in range(6)) == (6 + s_sorted[c]) // 2)
    for r1 in range(6):
        for r2 in range(r1 + 1, 6):
            diffs = [add_xor(model, x[r1][c], x[r2][c], f'd_{r1}_{r2}_{c}') for c in range(51)]
            model.Add(sum(diffs) == 24)
    # Fix first column with sum = -4 (weight 1) to row 0!
    idx_w1 = [c for c in range(51) if s_sorted[c] == -4]
    if idx_w1:
        model.Add(x[0][idx_w1[0]] == 1)
    rsums = [sum(x[r][c] for c in range(51)) for r in range(6)]
    for r in range(5):
        model.Add(rsums[r] <= rsums[r + 1])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    solver.parameters.num_search_workers = 2
    st = solver.Solve(model)
    print(f"Test 1 ({name}, 6x51): {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print("  Row sums (+1 counts):", [sum(solver.Value(x[r][c]) for c in range(51)) for r in range(6)])
    return st

test_k6_clean(sa, "K6a")
test_k6_clean(sb, "K6b")

# --- TEST 2: K6a + K3 (9x51) with K3 row counts fixed (15 + 12/12/12) ---
t0 = time.time()
model = cp_model.CpModel()
# Order columns: first 15 have sc=3, next 36 have sc=1
order = [c for c in range(51) if sc[c] == 3] + [c for c in range(51) if sc[c] == 1]
sa_o = [sa[c] for c in order]
sb_o = [sb[c] for c in order]
sc_o = [sc[c] for c in order]

x = [[model.NewBoolVar(f'x_{r}_{c}') for c in range(51)] for r in range(15)]
# K3 (rows 12,13,14): first 15 cols are all 1; remaining 36 cols have exactly one 0, and each row has exactly 12 zeros!
for c in range(15):
    for r in range(12, 15):
        model.Add(x[r][c] == 1)
for c in range(15, 51):
    model.Add(sum(x[r][c] for r in range(12, 15)) == 2)
for r in range(12, 15):
    model.Add(sum(x[r][c] for c in range(15, 51)) == 24)
# Break K3 row symmetry using col 15:
model.Add(x[12][15] == 0)

# K6a (rows 0..5) and K6b (rows 6..11)
for c in range(51):
    model.Add(sum(x[r][c] for r in range(6)) == (6 + sa_o[c]) // 2)
    model.Add(sum(x[r][c] for r in range(6, 12)) == (6 + sb_o[c]) // 2)

# Row symmetry breaking within K6a and K6b
for base in (0, 6):
    rsums = [sum(x[base + r][c] for c in range(51)) for r in range(6)]
    for r in range(5):
        model.Add(rsums[r] <= rsums[r + 1])

def cid(r): return 0 if r < 6 else (1 if r < 12 else 2)
for r1 in range(15):
    for r2 in range(r1 + 1, 15):
        if cid(r1) == 2 and cid(r2) == 2: continue # already enforced by K3 exact construction!
        target_hd = 24 if cid(r1) == cid(r2) else 26
        diffs = [add_xor(model, x[r1][c], x[r2][c], f'd_{r1}_{r2}_{c}') for c in range(51)]
        model.Add(sum(diffs) == target_hd)

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 20.0
solver.parameters.num_search_workers = 2
st = solver.Solve(model)
print(f"Test 2 (Full 15x51 K6a+K6b+K3 with K3 fixed): {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)
if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    C15 = [[1 if solver.Value(x[r][c]) else -1 for c in range(51)] for r in range(15)]
    with open("/tmp/gstar_clique15_exact.json", "w") as f:
        json.dump({"order": order, "C15": C15}, f)
    print("  FEASIBLE!! Saved exact 15x51 clique submatrix!")

# --- TEST 3: Twin-difference matrix D (6x51 for 1 copy, then 18x51 for all 3 copies) ---
# D[r][c] in {-1, 0, +1}, sum_c |D[r][c]| == 24, sum_c D[r1][c]*D[r2][c] == 0, sum_{r in copy b} |D[r][c]| == nd[b][c]
def test_twin_diff(n_copies, timeout=20.0):
    t0 = time.time()
    model = cp_model.CpModel()
    R = 6 * n_copies
    # Represent D[r][c] by two bools: p[r][c] (+1), m[r][c] (-1), with p+m <= 1
    p = [[model.NewBoolVar(f'p_{r}_{c}') for c in range(51)] for r in range(R)]
    m = [[model.NewBoolVar(f'm_{r}_{c}') for c in range(51)] for r in range(R)]
    for r in range(R):
        for c in range(51):
            model.Add(p[r][c] + m[r][c] <= 1)
        # Weight 24 per row
        model.Add(sum(p[r][c] + m[r][c] for c in range(51)) == 24)
    # Column nonzero counts per copy
    for b in range(n_copies):
        for c in range(51):
            model.Add(sum(p[6*b + r][c] + m[6*b + r][c] for r in range(6)) == nd[b][c])
    # Pairwise orthogonality: sum_c (p1*p2 + m1*m2 - p1*m2 - m1*p2) == 0
    for r1 in range(R):
        for r2 in range(r1 + 1, R):
            prods = []
            for c in range(51):
                # prod in {-1, 0, +1}
                pr = model.NewIntVar(-1, 1, f'pr_{r1}_{r2}_{c}')
                d1 = p[r1][c] - m[r1][c]
                d2 = p[r2][c] - m[r2][c]
                model.AddMultiplicationEquality(pr, [d1, d2])
                prods.append(pr)
            model.Add(sum(prods) == 0)
    # Break row sign symmetry: first nonzero or sum(p) >= sum(m)
    for r in range(R):
        model.Add(sum(p[r][c] for c in range(51)) >= sum(m[r][c] for c in range(51)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timeout
    solver.parameters.num_search_workers = 2
    st = solver.Solve(model)
    print(f"Test 3 (Twin-diff D_{R}x51, {n_copies} copies): {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)
    return st

test_twin_diff(1, timeout=10.0)
test_twin_diff(3, timeout=20.0)
