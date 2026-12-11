import json, time
import numpy as np
import sympy as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from itertools import product, permutations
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

m0_tuples = list(product([-3, -1, 1, 3], repeat=4))
k_tuples = [(s1, s2, s3, sc) for s1 in range(-12, 13, 2)
                             for s2 in range(-12, 13, 2)
                             for s3 in range(-12, 13, 2)
                             for sc in (1, 3)]
SL = np.array(m0_tuples, dtype=np.int64)
SR = np.array(k_tuples, dtype=np.int64)
vL = np.einsum('ij,jk,ik->i', SL, Q_int[:4,:4], SL)
vR = np.einsum('ij,jk,ik->i', SR, Q_int[4:,4:], SR)
tot = vL[:, None] + vR[None, :] + 2 * (SL @ Q_int[:4,4:] @ SR.T)
ls, rs = np.where(tot == target_q_int)
profs = [tuple(int(x) for x in SL[i]) + tuple(int(x) for x in SR[j]) for i, j in zip(ls, rs)]
n = len(profs)

print(f"Total 308 profiles analysis:")
print("  Distinct K12 sums across all 308 profiles:", sorted({p[b] for p in profs for b in (4,5,6)}))
print("  Distinct (sA+sB+sC+sD) values:", sorted({sum(p[:4]) for p in profs}))
# Check mod 4 parity of (s1, s2, s3) in each profile!
mod4_types = {}
for p in profs:
    t = (abs(p[4])%4, abs(p[5])%4, abs(p[6])%4, p[7])
    mod4_types[t] = mod4_types.get(t, 0) + 1
print("  (|s1|%4, |s2|%4, |s3|%4, sc) distribution:", mod4_types)

# Build base constraints
A_base = [[1.0] * n]
rhs = [51.0]
for a in range(8):
    for b in range(a, 8):
        A_base.append([float(p[a] * p[b]) for p in profs])
        rhs.append(float(G8[a][b]))
A_base = np.array(A_base)
rhs = np.array(rhs)

# 1. Check S_3 (K12-copy-permutation) symmetric Stage-4.8!
# Group profs by (sA, sB, sC, sD, sorted(s1,s2,s3), sc)
orb_map = {}
for idx, p in enumerate(profs):
    key = (p[0], p[1], p[2], p[3], tuple(sorted(p[4:7])), p[7])
    orb_map.setdefault(key, []).append(idx)
orbs = list(orb_map.values())
A_s3 = np.array([[sum(A_base[r, idx] for idx in orb) for orb in orbs] for r in range(len(rhs))])
res_s3 = milp(c=np.zeros(len(orbs)), integrality=np.ones(len(orbs)), bounds=Bounds(0, 51),
              constraints=LinearConstraint(A_s3, rhs, rhs), options={'time_limit': 10.0})
print(f"\n1. S_3 (K12-symmetric) Stage-4.8 MILP: {'FEASIBLE!!' if res_s3.success else f'status={res_s3.status}'}", flush=True)
if res_s3.success:
    y = np.round(res_s3.x).astype(int)
    for oi in np.where(y > 0)[0]:
        p = profs[orbs[oi][0]]
        print(f"   m={y[oi]:2d} (orb={len(orbs[oi])}): ABCD={p[:4]} K12_sorted={tuple(sorted(p[4:7]))} K3={p[7]}")

# 2. Check full Aut(G_new) = (Z_2 x Z_2 x Z_2 on ABCD) x S_3(K12) symmetric Stage-4.8!
# Wait: Aut(M0) swaps A<->B, C<->D, and {A,B}<->{C,D} (order 8 = D_4!)
def canon_abcd(a, b, c, d):
    cands = [
        (a,b,c,d), (b,a,c,d), (a,b,d,c), (b,a,d,c),
        (c,d,a,b), (d,c,a,b), (c,d,b,a), (d,c,b,a)
    ]
    return min(cands)
orb_full = {}
for idx, p in enumerate(profs):
    key = (canon_abcd(*p[:4]), tuple(sorted(p[4:7])), p[7])
    orb_full.setdefault(key, []).append(idx)
orbs_f = list(orb_full.values())
A_full = np.array([[sum(A_base[r, idx] for idx in orb) for orb in orbs_f] for r in range(len(rhs))])
res_f = milp(c=np.zeros(len(orbs_f)), integrality=np.ones(len(orbs_f)), bounds=Bounds(0, 51),
             constraints=LinearConstraint(A_full, rhs, rhs), options={'time_limit': 10.0})
print(f"2. Full Aut(G_new) (D_4 x S_3) symmetric Stage-4.8 MILP: {'FEASIBLE!!' if res_f.success else f'status={res_f.status}'}", flush=True)

# 3. Check 15x3+6, 14x3+9, 23x2+5, 22x2+7 with 15s limit
for k, nf in [(3, 6), (3, 9), (2, 5), (2, 7)]:
    A_ext = np.hstack([k * A_base, A_base])
    z_row = np.zeros((1, 2 * n))
    z_row[0, n:] = 1.0
    A_all = np.vstack([A_ext, z_row])
    b_all = np.append(rhs, float(nf))
    res = milp(c=np.zeros(2*n), integrality=np.ones(2*n), bounds=Bounds(0, 51),
               constraints=LinearConstraint(A_all, b_all, b_all), options={'time_limit': 12.0})
    print(f"3. G_new ({(51-nf)//k}x{k} + {nf} fixed): {'FEASIBLE!!' if res.success else f'status={res.status}'}", flush=True)

# 4. Check single K_12 (12x51) CP-SAT with our Stage-4.8 solution column sums!
with open("/tmp/gnew_stage48_sol.json") as f:
    sol = json.load(f)
s1_list = sorted([row[4] for row in sol])
print(f"\n4. Testing single K_12 (12x51) CP-SAT with s1 dist = { {v: s1_list.count(v) for v in sorted(set(s1_list))} }...", flush=True)
t0 = time.time()
model = cp_model.CpModel()
x = [[model.NewBoolVar(f'x_{r}_{c}') for c in range(51)] for r in range(12)]
for c in range(51):
    model.Add(sum(x[r][c] for r in range(12)) == (12 + s1_list[c]) // 2)
for r1 in range(12):
    for r2 in range(r1 + 1, 12):
        diffs = []
        for c in range(51):
            d = model.NewBoolVar(f'd_{r1}_{r2}_{c}')
            model.Add(d >= x[r1][c] - x[r2][c])
            model.Add(d >= x[r2][c] - x[r1][c])
            model.Add(d <= x[r1][c] + x[r2][c])
            model.Add(d <= 2 - x[r1][c] - x[r2][c])
            diffs.append(d)
        model.Add(sum(diffs) == 24)
rsums = [sum(x[r][c] for c in range(51)) for r in range(12)]
for r in range(11): model.Add(rsums[r] <= rsums[r+1])
solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 15.0
solver.parameters.num_search_workers = 2
st = solver.Solve(model)
print(f"   Single K_12 (12x51) CP-SAT: {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)
