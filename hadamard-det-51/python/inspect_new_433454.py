import math, time
import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
from nonabelian_gram_scan import build_group_cayley_catalog, mul_Dn, TARGET, is_square, exact_hm_matrix

blks = build_group_cayley_catalog("D_12", mul_Dn(6))
# Find the deg=8 block that pairs with 3xK_12 + K_3 to give 43.345424891612
k12 = [b for b in blks if b[0] == 11][0]
det_k12 = k12[1]
det_k3 = 48 * 48 * 60
r_k12 = 52 + 4 * 11 # 96

target_blk = None
for b in blks:
    if b[0] == 8:
        r0 = 52 + 4 * 8 # 84
        schur = Fraction(1) - Fraction(12, r0) - 3 * Fraction(12, r_k12) - Fraction(3, 60)
        td = int((b[1] * (det_k12**3) * det_k3 * schur).numerator)
        sc = 0.5 * math.log10(td)
        if abs(sc - 43.345424891612) < 1e-6:
            target_blk = b
            print(f"FOUND G_new! score={sc:.12f}, deg={b[0]}, det_blk={b[1]}, schur={schur}")
            print(f"  is_square={is_square(td)}, 2^100|det={(td & ((1<<100)-1))==0}")
            break

M0 = target_blk[4]
A0 = (M0 - 52 * np.eye(12, dtype=np.int64)) // 4
comp = 1 - np.eye(12, dtype=np.int64) - A0
print("Complement of deg=8 block (deg=3 graph):")
for i in range(12):
    nbrs = [j for j in range(12) if comp[i, j] == 1]
    print(f"  v={i:2d}: non-nbrs={nbrs}")

# Check eigenvalues of M0
eigs = sp.Matrix(M0.tolist()).eigenvals()
print(f"Eigenvalues of M0: {eigs}")

# Check exact Stage-4.5 (with ALL internal eigenspace moments of M0!)
Ms = sp.Matrix(M0.tolist())
Minv = Ms.inv()
den = 1
for v in Minv: den = sp.ilcm(den, v.q)
Minv_int = np.array([[int(Minv[i, j] * den) for j in range(12)] for i in range(12)], dtype=np.int64)

# Get integer eigenspace projectors or basis vectors of M0!
eigvecs = Ms.eigenvects()
print("Eigenspaces of M0:")
proj_mats = [] # exact rational matrix P_lam = V (V^T V)^{-1} V^T for each eigenspace (except all-1)
for lam, mult, vecs in eigvecs:
    print(f"  lam={lam}, mult={mult}")
    if lam == 84: continue
    V = sp.Matrix.hstack(*vecs)
    P = V * (V.T * V).inv() * V.T
    # Trace of P * M0 = mult * lam!
    # For any column a_0, a_0^T P a_0 summed over all 51 columns MUST equal Tr(P * (M0 - J)) = mult * lam (since P 1 = 0)!
    pden = 1
    for val in P: pden = sp.ilcm(pden, val.q)
    Pint = np.array([[int(P[i, j] * pden) for j in range(12)] for i in range(12)], dtype=np.int64)
    proj_mats.append((int(lam), int(mult), pden, Pint))

bits12 = ((np.arange(4096)[:, None] >> np.arange(12)) & 1) * 2 - 1
s12 = bits12.sum(axis=1)
qv = np.einsum('ij,jk,ik->i', bits12, Minv_int, bits12)

# Group by (s, q, and all eigenspace norms a^T P_lam a)
feat_map = {}
for idx in range(4096):
    b = bits12[idx]
    p_norms = tuple(int(b @ Pint @ b) for (_, _, _, Pint) in proj_mats)
    key = (int(s12[idx]), int(qv[idx]), p_norms)
    if key not in feat_map:
        feat_map[key] = idx

feats = sorted(feat_map.keys())
print(f"Unique M0 (s, q, eig-norms) features: {len(feats)}")

# Enumerate exact column profiles (feat_idx, s1, s2, s3, sc in {1, 3})
# For K_12: q_{K12}(s) = 12/48 - s^2 / (12 * 96) = 1/4 - s^2 / 1152
def k_q(sz, s):
    return Fraction(sz, 48) - Fraction(s * s, 12 * (48 + 4 * sz))

alpha = Fraction(121, 280)
# Wait: 121/280! Notice 121 = 11^2!!
# Enumerate ALL ordered (f_idx, s1, s2, s3, sc>0)
profs = []
for f_idx, (s0, q0_int, p_norms) in enumerate(feats):
    q0 = Fraction(q0_int, den)
    for s1 in range(-12, 13, 2):
        q1 = k_q(12, s1)
        if float(q0 + q1) > 1.01: continue
        for s2 in range(-12, 13, 2):
            q2 = k_q(12, s2)
            if float(q0 + q1 + q2) > 1.01: continue
            for s3 in range(-12, 13, 2):
                q3 = k_q(12, s3)
                qsum = q0 + q1 + q2 + q3
                if float(qsum) > 1.01: continue
                for sc in (1, 3):
                    u = Fraction(s0, 84) + Fraction(s1 + s2 + s3, 96) + Fraction(sc, 60)
                    ex = qsum + k_q(3, sc) + u * u / alpha
                    if ex == 1:
                        profs.append((f_idx, s0, s1, s2, s3, sc, p_norms))

print(f"Total exact ordered Stage-4.5 profiles (sc > 0): {len(profs)}")

# Build Stage-4.5 MILP:
# 1. sum x = 51
# 2. All 15 pairwise dot products of [s0, s1, s2, s3, sc]:
#    G5 diag = [12*(84-12)=864, 12*(96-12)=1008, 1008, 1008, 171]
#    G5 off-diag: M0-K12=-144, K12-K12=-144, M0/K12-K3=-36
# 3. For each eigenspace (lam, mult, pden, Pint): sum_j x_j * (a^T Pint a) == mult * lam * pden!
G5 = [
    [864, -144, -144, -144, -36],
    [-144, 1008, -144, -144, -36],
    [-144, -144, 1008, -144, -36],
    [-144, -144, -144, 1008, -36],
    [-36, -36, -36, -36, 171],
]

rows = [[1.0] * len(profs)]
rhs = [51.0]
for a in range(5):
    for b in range(a, 5):
        rows.append([float(p[a + 1] * p[b + 1]) for p in profs])
        rhs.append(float(G5[a][b]))
for pi, (lam, mult, pden, _) in enumerate(proj_mats):
    rows.append([float(p[6][pi]) for p in profs])
    rhs.append(float(mult * lam * pden))

res = milp(c=np.zeros(len(profs)), integrality=np.ones(len(profs)), bounds=Bounds(0, 51),
           constraints=LinearConstraint(np.array(rows), np.array(rhs), np.array(rhs)),
           options={'time_limit': 15.0})
print(f"Stage-4.5 FULL eigenspace-moment MILP: {'FEASIBLE!!' if res.success else 'INFEASIBLE!!'} (status={res.status})", flush=True)
if res.success:
    x = np.round(res.x).astype(int)
    print(f"  Nonzero profiles: {np.sum(x>0)}, total cols={np.sum(x)}")
    for idx in np.where(x > 0)[0]:
        p = profs[idx]
        print(f"    x={x[idx]:2d}: s0={p[1]:3d}, K12=({p[2]:3d},{p[3]:3d},{p[4]:3d}), K3={p[5]:2d}, p_norms={p[6]}")
