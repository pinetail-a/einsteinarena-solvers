import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
import time

t0 = time.time()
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
s_E = bits[:, 0::2].sum(axis=1)
s_O = bits[:, 1::2].sum(axis=1)
n_diff = np.sum(bits[:, :6] != bits[:, 6:], axis=1)
q_vals = np.einsum('ij,jk,ik->i', bits, M12_inv_int, bits)

sq_map = {}
for idx in range(4096):
    key = (int(s_all[idx]), int(q_vals[idx]))
    if key not in sq_map:
        b = bits[idx]
        pE = [int(b[0]+b[6]), int(b[2]+b[8]), int(b[4]+b[10])]
        pO = [int(b[3]+b[9]), int(b[5]+b[11]), int(b[1]+b[7])]
        sq_map[key] = (int(s_E[idx]), int(s_O[idx]), int(n_diff[idx]),
                       sum((pE[i]-pO[i])**2 for i in range(3)),
                       sum((pE[i]+pO[i])**2 for i in range(3)), idx)

M12_list = sorted(sq_map.items())
m12_fracs = [(s, Fraction(q, den12), info) for (s, q), info in M12_list]
n_m = len(m12_fracs)
m_s = np.array([x[0] for x in m12_fracs], dtype=float)
m_q = np.array([float(x[1]) for x in m12_fracs], dtype=float)

def k_quad(sz, s):
    return Fraction(sz, 48) - Fraction(s * s, 12 * (48 + 4 * sz))

# Generate ALL UNORDERED? No, ALL ORDERED (i, j, k, sa, sb, sc) up to global sign (sc > 0)!
# Notice sc in {1, 3} ALWAYS fixes the global sign of every column uniquely (since sc is odd, never 0)!
k_combos = []
for sa in [-6, -4, -2, 0, 2, 4, 6]:
    for sb in [-6, -4, -2, 0, 2, 4, 6]:
        for sc in [1, 3]:
            kq = float(k_quad(6, sa) + k_quad(6, sb) + k_quad(3, sc))
            ksum = (sa + sb) / 72.0 + sc / 60.0
            k_combos.append((sa, sb, sc, kq, ksum))

# Fast lookup: first find unordered (i<=j<=k) + (sa<=sb, sc in {-3,-1,1,3}), then expand all 6*2 permutations!
raw_profs = set()
k_unord = []
for sa in [-6, -4, -2, 0, 2, 4, 6]:
    for sb in [-6, -4, -2, 0, 2, 4, 6]:
        if sa > sb: continue
        for sc in [-3, -1, 1, 3]:
            k_unord.append((sa, sb, sc, float(k_quad(6, sa) + k_quad(6, sb) + k_quad(3, sc)), (sa+sb)/72.0 + sc/60.0))

# Also map -entry for global negation of an M12 feature!
neg_idx = {}
key_to_idx = {(s, q): idx for idx, ((s, q), _) in enumerate(M12_list)}
for idx, ((s, q), _) in enumerate(M12_list):
    neg_idx[idx] = key_to_idx[(-s, q)]

from itertools import permutations
for i in range(n_m):
    si, qi = m_s[i], m_q[i]
    for j in range(i, n_m):
        sj, qj = m_s[j], m_q[j]
        for k in range(j, n_m):
            sk, qk = m_s[k], m_q[k]
            q123 = qi + qj + qk
            if q123 > 1.05: continue
            s123 = (si + sj + sk) / 80.0
            for (sa, sb, sc, kq, ksum) in k_unord:
                if abs(q123 + kq + 3.0 * (s123 + ksum)**2 - 1.0) < 1e-7:
                    ex = m12_fracs[i][1] + m12_fracs[j][1] + m12_fracs[k][1] + k_quad(6, sa) + k_quad(6, sb) + k_quad(3, sc) + 3 * (Fraction(int(si+sj+sk), 80) + Fraction(sa+sb, 72) + Fraction(sc, 60))**2
                    if ex == 1:
                        # Canonicalize sign so sc > 0
                        if sc < 0:
                            ii, jj, kk = neg_idx[i], neg_idx[j], neg_idx[k]
                            saa, sbb, scc = -sa, -sb, -sc
                        else:
                            ii, jj, kk = i, j, k
                            saa, sbb, scc = sa, sb, sc
                        for (a, b, c) in set(permutations((ii, jj, kk))):
                            for (ka, kb) in {(saa, sbb), (sbb, saa)}:
                                raw_profs.add((a, b, c, ka, kb, scc))

profs = sorted(raw_profs)
print(f"Expanded to {len(profs)} ordered per-copy exact profiles (sc > 0) in {time.time()-t0:.2f}s", flush=True)

# Build FULL per-copy Stage-4.8 MILP (30 exact linear equations!):
# 6 block sums: v = [s0, s1, s2, sa, sb, sc] -> ALL 21 pairwise dot products v_a * v_b = G_6[a, b]!
# Plus per-copy M12 internal moments (3 copies x 4 moments = 12 equations):
#   n_diff_b = 144, (sE_b - sO_b)^2 = 768, pm_b = 576, pp_b = 720!
# Plus sum x = 51!
# Wait: also note (s0, s1, s2, sa, sb, sc) cross-moments with (sE_b - sO_b)? No, sE_b - sO_b is orthogonal to 1_M12, 1_K6, 1_K3!
# Wait: YES!! (1_{E_b} - 1_{O_b})^T G* 1_{block} = 0 for EVERY block!!
# Let's check! For any vertex v outside copy b, G*_{u, v} = -1 for all u in copy b, so (1_{E_b} - 1_{O_b})^T (-1) = 0!!
# And inside copy b, 1_{E_b} and 1_{O_b} have identical row sums (68), so (1_{E_b} - 1_{O_b})^T G* 1_{M12_b} = 0!!
# SO sum_cols (sE_b - sO_b) * s_other == 0 FOR ALL 6 BLOCK SUMS!! (18 MORE EXACT EQUATIONS!!)
# WAIT A SECOND!! Check if (sE_b - sO_b) has a fixed sign per (s, q) — NO, flipping E <-> O swaps sE <-> sO without changing (s, q)!
# So we CANNOT fix the sign of (sE_b - sO_b) in the collapsed (s, q) profile, only its SQUARE (sE_b - sO_b)^2!

G6 = [
    [816, -144, -144, -72, -72, -36],
    [-144, 816, -144, -72, -72, -36],
    [-144, -144, 816, -72, -72, -36],
    [-72, -72, -72, 396, -36, -18],
    [-72, -72, -72, -36, 396, -18],
    [-36, -36, -36, -18, -18, 171],
]

rows = []
rhs = []
def add_c(fn, val):
    rows.append([float(fn(p)) for p in profs])
    rhs.append(float(val))

add_c(lambda p: 1, 51)
for a in range(6):
    for b in range(a, 6):
        def get_v(p, idx):
            return m12_fracs[p[idx]][0] if idx < 3 else p[idx]
        add_c(lambda p, a=a, b=b: get_v(p, a) * get_v(p, b), G6[a][b])

for b in range(3):
    add_c(lambda p, b=b: m12_fracs[p[b]][2][2], 144)
    add_c(lambda p, b=b: (m12_fracs[p[b]][2][0] - m12_fracs[p[b]][2][1])**2, 768)
    add_c(lambda p, b=b: m12_fracs[p[b]][2][3], 576)
    add_c(lambda p, b=b: m12_fracs[p[b]][2][4], 720)

A_mat = np.array(rows)
b_vec = np.array(rhs)
print(f"Solving per-copy Stage-4.8 MILP ({len(rows)} constraints, {len(profs)} vars)...", flush=True)
t1 = time.time()
res = milp(c=np.zeros(len(profs)), integrality=np.ones(len(profs)), bounds=Bounds(0, 51),
           constraints=LinearConstraint(A_mat, b_vec, b_vec))
print(f"Stage-4.8 per-copy MILP: {'FEASIBLE!!' if res.success else 'INFEASIBLE!!'} ({time.time()-t1:.2f}s)", flush=True)
if res.success:
    x = np.round(res.x).astype(int)
    print(f"Nonzero profiles ({np.sum(x>0)} distinct, total cols={np.sum(x)}):")
    sol_list = []
    for idx in np.where(x > 0)[0]:
        p = profs[idx]
        s0, s1, s2 = m12_fracs[p[0]][0], m12_fracs[p[1]][0], m12_fracs[p[2]][0]
        nd0, nd1, nd2 = m12_fracs[p[0]][2][2], m12_fracs[p[1]][2][2], m12_fracs[p[2]][2][2]
        print(f"  x={x[idx]:2d}: s_M12=({s0:3d},{s1:3d},{s2:3d}) nd=({nd0},{nd1},{nd2}) K=({p[3]:2d},{p[4]:2d},{p[5]:2d})")
        for _ in range(int(x[idx])):
            sol_list.append((int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5])))
    import json
    with open("/tmp/gstar_stage48_sol.json", "w") as f:
        json.dump({"sol": sol_list, "m12_keys": [[int(s), int(q)] for (s, q), _ in M12_list]}, f)
