import math, time, json
import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
from itertools import product

# G_new (43.345424891612):
# 8 cliques: A(3), B(3), C(3), D(3), K12_1(12), K12_2(12), K12_3(12), K3(3)
# Off-diagonal G_new entries between cliques:
#   Same clique: +3 (diag = 51)
#   A-C, A-D, B-C, B-D: +3
#   A-B, C-D: -1
#   All other cross-clique pairs: -1
# Let's build the exact 8x8 block-sum Gram matrix G8 = (1_block)^T G_new (1_block)!
sizes = [3, 3, 3, 3, 12, 12, 12, 3]
plus3_pairs = {(0,2), (0,3), (1,2), (1,3)}

G8 = [[0]*8 for _ in range(8)]
for i in range(8):
    # Within clique of size m: m*51 + m*(m-1)*3 = m*(48 + 3*m)
    m = sizes[i]
    G8[i][i] = m * (48 + 3 * m)
    for j in range(i + 1, 8):
        val = 3 if (i, j) in plus3_pairs else -1
        G8[i][j] = G8[j][i] = sizes[i] * sizes[j] * val

print("8x8 block-sum Gram matrix G8:")
for row in G8: print(" ", row)

# Exact quadratic form for a column with clique sums (sA, sB, sC, sD, s1, s2, s3, sc):
# Wait: since G_new is constant on each of the 8 cliques, G_new^{-1} is ALSO constant on each of the 8 cliques!
# Specifically, G_new = 48*I_51 + B where B has rank 8 (block-constant on the 8 cliques)!
# Let U be the 51x8 indicator matrix of the 8 cliques, D_sz = diag(sizes).
# Then for ANY column a in {+/-1}^51 with block sums s = U^T a:
#   a^T G_new^{-1} a = (51 - sum_i s_i^2 / sizes[i]) / 48 + s^T G8^{-1} s !!
# WAIT A SECOND!! CHECK THAT FORMULA!!
# For a = a_perp + U D_sz^{-1} s:
#   a_perp^T a_perp = 51 - sum_i s_i^2 / sizes[i], and G_new a_perp = 48 a_perp!
#   And U^T G_new U = G8!
#   Wait: is G_new (U D_sz^{-1} s) in col(U)? YES, because G_new is block-constant on the 8 cliques!
#   So G_new (U v) = U (D_sz^{-1} G8 v)!
#   Therefore (U D_sz^{-1} s)^T G_new^{-1} (U D_sz^{-1} s) = s^T G8^{-1} s !!
# THAT'S 100% EXACT!! Let's verify against 51x51 sympy inverse!

G51 = np.full((51, 51), -1, dtype=np.int64)
offsets = [0, 3, 6, 9, 12, 24, 36, 48]
for i in range(8):
    a, b = offsets[i], offsets[i] + sizes[i]
    G51[a:b, a:b] = 3
    for j in range(i + 1, 8):
        if (i, j) in plus3_pairs:
            c, d = offsets[j], offsets[j] + sizes[j]
            G51[a:b, c:d] = 3
            G51[c:d, a:b] = 3
np.fill_diagonal(G51, 51)

G8_inv = sp.Matrix(G8).inv()
# Quick sanity check on a random vector
rng = np.random.default_rng(0)
v = rng.choice([-1, 1], size=51)
s_vec = [int(v[offsets[i]:offsets[i]+sizes[i]].sum()) for i in range(8)]
q_fast = Fraction(51, 48) - sum(Fraction(s_vec[i]**2, 48 * sizes[i]) for i in range(8)) + (sp.Matrix(s_vec).T * G8_inv * sp.Matrix(s_vec))[0]
q_exact = (sp.Matrix(v.tolist()).T * sp.Matrix(G51.tolist()).inv() * sp.Matrix(v.tolist()))[0]
assert Fraction(q_fast.p, q_fast.q) == Fraction(q_exact.p, q_exact.q), f"Mismatch: {q_fast} vs {q_exact}"
print("Formula verified 100% EXACT against 51x51 inverse!", flush=True)

# Enumerate ALL exact 8-clique column profiles (sA, sB, sC, sD, s1, s2, s3, sc > 0) with a^T G_new^{-1} a == 1!
t0 = time.time()
G8_inv_f = np.array(G8_inv.tolist(), dtype=float)
# Precompute 4-tuple (sA, sB, sC, sD) in {-3,-1,1,3}^4 (only 256!)
m0_tuples = list(product([-3, -1, 1, 3], repeat=4))
k_tuples = [(s1, s2, s3, sc) for s1 in range(-12, 13, 2)
                             for s2 in range(-12, 13, 2)
                             for s3 in range(-12, 13, 2)
                             for sc in (1, 3)]
print(f"Checking {len(m0_tuples)} x {len(k_tuples)} = {len(m0_tuples)*len(k_tuples)} 8-block profiles...", flush=True)

# Vectorized screening!
# q(s) = 51/48 + s^T (G8^{-1} - diag(1/(48*sizes))) s
Q_mat = np.array(G8_inv.tolist(), dtype=float) - np.diag([1.0 / (48.0 * sz) for sz in sizes])
Q_ex = G8_inv - sp.diag(*[sp.Rational(1, 48 * sz) for sz in sizes])
den_q = 1
for val in Q_ex: den_q = sp.ilcm(den_q, val.q)
Q_int = np.array([[int(Q_ex[i, j] * den_q) for j in range(8)] for i in range(8)], dtype=np.int64)
target_q_int = int((1 - Fraction(51, 48)) * den_q) # = -3/48 * den_q = -den_q/16
assert (den_q * 3) % 48 == 0
target_q_int = -(den_q // 16)

# Split into S_left (256 x 4) and S_right (4394 x 4)
SL = np.array(m0_tuples, dtype=np.int64) # (256, 4)
SR = np.array(k_tuples, dtype=np.int64)  # (4394, 4)
QLL = Q_int[:4, :4]
QRR = Q_int[4:, 4:]
QLR = Q_int[:4, 4:]

vL = np.einsum('ij,jk,ik->i', SL, QLL, SL) # (256,)
vR = np.einsum('ij,jk,ik->i', SR, QRR, SR) # (4394,)
cross = 2 * (SL @ QLR @ SR.T)              # (256, 4394)
tot = vL[:, None] + vR[None, :] + cross
ls, rs = np.where(tot == target_q_int)

profs = []
for i, j in zip(ls, rs):
    profs.append(tuple(int(x) for x in SL[i]) + tuple(int(x) for x in SR[j]))

print(f"Found {len(profs)} EXACT 8-clique column profiles (sc > 0) in {time.time()-t0:.2f}s!", flush=True)

# Solve FULL 8-block Stage-4.8 MILP (37 exact equations: sum x = 51 + all 36 pairwise dot products of G8)!
rows = [[1.0] * len(profs)]
rhs = [51.0]
for a in range(8):
    for b in range(a, 8):
        rows.append([float(p[a] * p[b]) for p in profs])
        rhs.append(float(G8[a][b]))

t1 = time.time()
res = milp(c=np.zeros(len(profs)), integrality=np.ones(len(profs)), bounds=Bounds(0, 51),
           constraints=LinearConstraint(np.array(rows), np.array(rhs), np.array(rhs)),
           options={'time_limit': 20.0})
print(f"FULL 8-block Stage-4.8 MILP ({len(rows)} eqs, {len(profs)} vars): {'FEASIBLE!!' if res.success else f'INFEASIBLE / status={res.status} ({res.message})'} ({time.time()-t1:.2f}s)", flush=True)
if res.success:
    x = np.round(res.x).astype(int)
    sol = []
    print(f"  Nonzero profiles: {np.sum(x>0)}, total cols={np.sum(x)}")
    for idx in np.where(x > 0)[0]:
        p = profs[idx]
        print(f"    x={x[idx]:2d}: ABCD=({p[0]:2d},{p[1]:2d},{p[2]:2d},{p[3]:2d}) K12=({p[4]:3d},{p[5]:3d},{p[6]:3d}) K3={p[7]:2d}")
        for _ in range(int(x[idx])):
            sol.append(list(p))
    with open("/tmp/gnew_stage48_sol.json", "w") as f:
        json.dump(sol, f)
