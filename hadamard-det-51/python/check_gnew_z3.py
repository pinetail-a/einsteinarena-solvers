import json, time
import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
from itertools import product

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

rows = [[1.0] * len(profs)]
rhs = [51.0]
for a in range(8):
    for b in range(a, 8):
        rows.append([float(p[a] * p[b]) for p in profs])
        rhs.append(float(G8[a][b]))

# Test 1: 3-divisible Stage-4.8 (x_i = 3 * y_i, sum y_i = 17)!
res3 = milp(c=np.zeros(len(profs)), integrality=np.ones(len(profs)), bounds=Bounds(0, 17),
            constraints=LinearConstraint(np.array(rows), np.array(rhs)/3.0, np.array(rhs)/3.0),
            options={'time_limit': 15.0})
print(f"3-divisible (Z_3-equivariant) Stage-4.8 MILP: {'FEASIBLE!!' if res3.success else f'INFEASIBLE (status={res3.status})'}", flush=True)
if res3.success:
    y = np.round(res3.x).astype(int)
    sol17 = []
    print(f"  Nonzero orbit profiles: {np.sum(y>0)}, total orbits={np.sum(y)} (x3 = {3*np.sum(y)} cols)")
    for idx in np.where(y > 0)[0]:
        p = profs[idx]
        print(f"    y={y[idx]:2d} (x={3*y[idx]:2d}): ABCD=({p[0]:2d},{p[1]:2d},{p[2]:2d},{p[3]:2d}) K12=({p[4]:3d},{p[5]:3d},{p[6]:3d}) K3={p[7]:2d}")
        for _ in range(int(y[idx])):
            sol17.append(list(p))
    with open("/tmp/gnew_z3_sol17.json", "w") as f:
        json.dump(sol17, f)

# Test 2: Also check 3-divisible with 1 fixed column (16*3 + 3 = 51, or 17*3 = 51)!
# Wait: what about 2-divisible (25*2 + 1)? Let's check!
