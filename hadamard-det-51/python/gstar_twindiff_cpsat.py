import json, time
import numpy as np
import sympy as sp
from ortools.sat.python import cp_model

with open("/tmp/gstar_stage48_sol.json") as f:
    data = json.load(f)
sol = data["sol"]
m12_keys = [tuple(x) for x in data["m12_keys"]]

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

def add_xor(model, a, b, name):
    d = model.NewBoolVar(name)
    model.Add(d >= a - b)
    model.Add(d >= b - a)
    model.Add(d <= a + b)
    model.Add(d <= 2 - a - b)
    return d

# Test A: 9x51 (K6a + K3) and (K6b + K3)
def test_k6_k3(sk, name, timeout=15.0):
    t0 = time.time()
    order = [c for c in range(51) if sc[c] == 3] + [c for c in range(51) if sc[c] == 1]
    sk_o = [sk[c] for c in order]
    model = cp_model.CpModel()
    x = [[model.NewBoolVar(f'x_{r}_{c}') for c in range(51)] for r in range(9)]
    for c in range(15):
        for r in range(6, 9): model.Add(x[r][c] == 1)
    for c in range(15, 51):
        model.Add(sum(x[r][c] for r in range(6, 9)) == 2)
    for r in range(6, 9):
        model.Add(sum(x[r][c] for c in range(15, 51)) == 24)
    model.Add(x[6][15] == 0)
    for c in range(51):
        model.Add(sum(x[r][c] for r in range(6)) == (6 + sk_o[c]) // 2)
    rsums = [sum(x[r][c] for c in range(51)) for r in range(6)]
    for r in range(5): model.Add(rsums[r] <= rsums[r + 1])
    for r1 in range(6):
        for r2 in range(r1 + 1, 9):
            target_hd = 24 if r2 < 6 else 26
            diffs = [add_xor(model, x[r1][c], x[r2][c], f'd_{r1}_{r2}_{c}') for c in range(51)]
            model.Add(sum(diffs) == target_hd)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timeout
    solver.parameters.num_search_workers = 2
    st = solver.Solve(model)
    print(f"Test A ({name}+K3, 9x51): {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)

test_k6_k3(sa, "K6a", 15.0)
test_k6_k3(sb, "K6b", 15.0)

# Test B: Twin-difference matrix D_{6*n_copies x 51} with D D^T = 24 I
def test_twin_diff(n_copies, timeout=20.0):
    t0 = time.time()
    model = cp_model.CpModel()
    R = 6 * n_copies
    d = [[model.NewIntVar(-1, 1, f'd_{r}_{c}') for c in range(51)] for r in range(R)]
    nz = [[model.NewBoolVar(f'nz_{r}_{c}') for c in range(51)] for r in range(R)]
    for r in range(R):
        for c in range(51):
            # nz == 1 iff d != 0
            model.Add(d[r][c] != 0).OnlyEnforceIf(nz[r][c])
            model.Add(d[r][c] == 0).OnlyEnforceIf(nz[r][c].Not())
        model.Add(sum(nz[r][c] for c in range(51)) == 24)
        # Break row sign symmetry
        model.Add(sum(d[r][c] for c in range(51)) >= 0)
    for b in range(n_copies):
        for c in range(51):
            model.Add(sum(nz[6*b + r][c] for r in range(6)) == nd[b][c])
    for r1 in range(R):
        for r2 in range(r1 + 1, R):
            prods = []
            for c in range(51):
                pr = model.NewIntVar(-1, 1, f'pr_{r1}_{r2}_{c}')
                model.AddMultiplicationEquality(pr, [d[r1][c], d[r2][c]])
                prods.append(pr)
            model.Add(sum(prods) == 0)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timeout
    solver.parameters.num_search_workers = 2
    st = solver.Solve(model)
    print(f"Test B (Twin-diff D_{R}x51, {n_copies} copies): {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)

test_twin_diff(1, 15.0)
test_twin_diff(3, 20.0)
