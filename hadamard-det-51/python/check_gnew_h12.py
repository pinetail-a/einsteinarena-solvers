import numpy as np, sympy as sp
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
n = len(profs)

A_base = [[1.0] * n]
rhs = [51.0]
for a in range(8):
    for b in range(a, 8):
        A_base.append([float(p[a] * p[b]) for p in profs])
        rhs.append(float(G8[a][b]))
A_base = np.array(A_base)
rhs = np.array(rhs)

# Test 1: Only K12 sums in {-12, 0, +12}?
idx_h12 = [i for i, p in enumerate(profs) if all(p[b] in (-12, 0, 12) for b in (4,5,6))]
print(f"Profiles with all K12 sums in {{-12, 0, 12}}: {len(idx_h12)}")
for i in idx_h12[:20]: print(" ", profs[i])

# Test 2: Only K12 sums divisible by 4 ({-12, -8, -4, 0, 4, 8, 12})?
idx_m4 = [i for i, p in enumerate(profs) if all(p[b] % 4 == 0 for b in (4,5,6))]
print(f"\nProfiles with all K12 sums == 0 (mod 4): {len(idx_m4)}")
res_m4 = milp(c=np.zeros(len(idx_m4)), integrality=np.ones(len(idx_m4)), bounds=Bounds(0, 51),
              constraints=LinearConstraint(A_base[:, idx_m4], rhs, rhs), options={'time_limit': 10.0})
print(f"Stage-4.8 restricted to K12 == 0 (mod 4): {'FEASIBLE!!' if res_m4.success else f'INFEASIBLE (status={res_m4.status})'}")

# Test 3: Maximize number of K12 == 0 (mod 4) columns, and maximize number of K12 in {-12, 0, 12} columns!
c_m4 = np.array([-1.0 if all(p[b] % 4 == 0 for b in (4,5,6)) else 0.0 for p in profs])
res_max_m4 = milp(c=c_m4, integrality=np.ones(n), bounds=Bounds(0, 51),
                  constraints=LinearConstraint(A_base, rhs, rhs), options={'time_limit': 15.0})
if res_max_m4.success:
    x = np.round(res_max_m4.x).astype(int)
    print(f"\nMax K12 == 0 (mod 4) columns: {-int(round(res_max_m4.fun))} / 51 (status={res_max_m4.status})")
    # Also check how many {-12, 0, 12} entries in that solution
    cnt12 = sum(x[i] * sum(1 for b in (4,5,6) if profs[i][b] in (-12,0,12)) for i in range(n))
    print(f"  Total (col, K12) entries in {{-12, 0, 12}}: {cnt12} / 153")

# Test 4: Maximize total (col, K12) entries in {-12, 0, 12}!
c_h12 = np.array([-float(sum(1 for b in (4,5,6) if p[b] in (-12, 0, 12))) for p in profs])
res_max_h12 = milp(c=c_h12, integrality=np.ones(n), bounds=Bounds(0, 51),
                   constraints=LinearConstraint(A_base, rhs, rhs), options={'time_limit': 15.0})
if res_max_h12.success:
    x = np.round(res_max_h12.x).astype(int)
    print(f"\nMax (col, K12) entries in {{-12, 0, 12}}: {-int(round(res_max_h12.fun))} / 153 (status={res_max_h12.status})")
    for i in np.where(x > 0)[0]:
        p = profs[i]
        print(f"  x={x[i]:2d}: ABCD={p[:4]} K12={p[4:7]} K3={p[7]}")

# Test 5: Minimize number of distinct nonzero profiles (sparsest possible Stage-4.8 solution!)
# Also check exact minimum number of odd-multiplicity profiles (sum z_i where x_i = 2*y_i + z_i, z_i in {0,1})!
A_odd = np.hstack([2.0 * A_base, A_base])
c_odd = np.concatenate([np.zeros(n), np.ones(n)])
bounds_odd = Bounds(np.zeros(2*n), np.concatenate([np.full(n, 25.0), np.ones(n)]))
res_odd = milp(c=c_odd, integrality=np.ones(2*n), bounds=bounds_odd,
               constraints=LinearConstraint(A_odd, rhs, rhs), options={'time_limit': 15.0})
print(f"\nMin odd-multiplicity profiles (2*y + z): status={res_odd.status}, min_odd={res_odd.fun if res_odd.success else 'N/A'}")
