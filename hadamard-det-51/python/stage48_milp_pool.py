import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
from itertools import permutations
import time, json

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

k_unord = []
for sa in [-6, -4, -2, 0, 2, 4, 6]:
    for sb in [-6, -4, -2, 0, 2, 4, 6]:
        if sa > sb: continue
        for sc in [-3, -1, 1, 3]:
            k_unord.append((sa, sb, sc, float(k_quad(6, sa) + k_quad(6, sb) + k_quad(3, sc)), (sa+sb)/72.0 + sc/60.0))

neg_idx = {}
key_to_idx = {(s, q): idx for idx, ((s, q), _) in enumerate(M12_list)}
for idx, ((s, q), _) in enumerate(M12_list):
    neg_idx[idx] = key_to_idx[(-s, q)]

unord_profs = []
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
                    ex = (m12_fracs[i][1] + m12_fracs[j][1] + m12_fracs[k][1]
                          + k_quad(6, sa) + k_quad(6, sb) + k_quad(3, sc)
                          + 3 * (Fraction(int(si+sj+sk), 80) + Fraction(sa+sb, 72) + Fraction(sc, 60))**2)
                    if ex == 1:
                        if sc < 0:
                            t = tuple(sorted((neg_idx[i], neg_idx[j], neg_idx[k])))
                            ka, kb = sorted((-sa, -sb))
                            unord_profs.append((t[0], t[1], t[2], ka, kb, -sc))
                        else:
                            unord_profs.append((i, j, k, sa, sb, sc))

unord_profs = sorted(set(unord_profs))

# Build collapsed Stage-4.5 matrix
c_rows, c_rhs = [], []
def add_cc(fn, val):
    c_rows.append([float(fn(p)) for p in unord_profs])
    c_rhs.append(float(val))

add_cc(lambda p: 1, 51)
add_cc(lambda p: m12_fracs[p[0]][0]**2 + m12_fracs[p[1]][0]**2 + m12_fracs[p[2]][0]**2, 3 * 816)
add_cc(lambda p: m12_fracs[p[0]][0]*m12_fracs[p[1]][0] + m12_fracs[p[0]][0]*m12_fracs[p[2]][0] + m12_fracs[p[1]][0]*m12_fracs[p[2]][0], 3 * (-144))
add_cc(lambda p: p[3]**2 + p[4]**2, 2 * 396)
add_cc(lambda p: p[3] * p[4], -36)
add_cc(lambda p: p[5]**2, 171)
add_cc(lambda p: (m12_fracs[p[0]][0] + m12_fracs[p[1]][0] + m12_fracs[p[2]][0]) * (p[3] + p[4]), 6 * (-72))
add_cc(lambda p: (m12_fracs[p[0]][0] + m12_fracs[p[1]][0] + m12_fracs[p[2]][0]) * p[5], 3 * (-36))
add_cc(lambda p: (p[3] + p[4]) * p[5], 2 * (-18))
add_cc(lambda p: sum(m12_fracs[p[b]][2][2] for b in range(3)), 3 * 144)
add_cc(lambda p: sum((m12_fracs[p[b]][2][0] - m12_fracs[p[b]][2][1])**2 for b in range(3)), 3 * 768)
add_cc(lambda p: sum(m12_fracs[p[b]][2][3] for b in range(3)), 3 * 576)
add_cc(lambda p: sum(m12_fracs[p[b]][2][4] for b in range(3)), 3 * 720)

# Test 1: Orbit-symmetric Stage-4.5 (each unordered profile multiplied by its orbit size in S_3 x S_2!)
# If FEASIBLE, it IMMEDIATELY gives an exact Stage-4.8 solution!
orb_sizes = []
for (i, j, k, sa, sb, sc) in unord_profs:
    m_orb = len(set(permutations((i, j, k))))
    k_orb = 1 if sa == sb else 2
    orb_sizes.append(m_orb * k_orb)

A_orb = np.array(c_rows) * np.array(orb_sizes)[None, :]
res_orb = milp(c=np.zeros(len(unord_profs)), integrality=np.ones(len(unord_profs)),
               bounds=Bounds(0, 51), constraints=LinearConstraint(A_orb, np.array(c_rhs), np.array(c_rhs)))
print(f"Orbit-symmetric (S_3 x S_2) Stage-4.8 MILP: {'FEASIBLE!!' if res_orb.success else 'INFEASIBLE'}", flush=True)
if res_orb.success:
    x = np.round(res_orb.x).astype(int)
    sol_list = []
    for idx in np.where(x > 0)[0]:
        i, j, k, sa, sb, sc = unord_profs[idx]
        m_perms = sorted(set(permutations((i, j, k))))
        k_perms = [(sa, sb)] if sa == sb else [(sa, sb), (sb, sa)]
        print(f"  m={x[idx]:2d} (orb={len(m_perms)*len(k_perms):2d}): s_M12=({m12_fracs[i][0]:3d},{m12_fracs[j][0]:3d},{m12_fracs[k][0]:3d}) nd=({m12_fracs[i][2][2]},{m12_fracs[j][2][2]},{m12_fracs[k][2][2]}) K=({sa:2d},{sb:2d},{sc:2d})")
        for _ in range(int(x[idx])):
            for (a, b, c) in m_perms:
                for (ka, kb) in k_perms:
                    sol_list.append([int(a), int(b), int(c), int(ka), int(kb), int(sc)])
    print(f"Total cols: {len(sol_list)}")
    with open("/tmp/gstar_stage48_sol.json", "w") as f:
        json.dump({"sol": sol_list, "m12_keys": [[int(s), int(q)] for (s, q), _ in M12_list]}, f)

# Test 2: Also try Z_3-cyclic-only Stage-4.8 (3-cycle on M12, free K6) via HiGHS MILP!
# Each (i,j,k) with i,j,k not all equal has 3 cyclic shifts; if i==j==k, 1 shift.
# And test HiGHS MILP directly on a 150-var pool from 5 Stage-4.5 solutions!
if not res_orb.success:
    rng = np.random.default_rng(123)
    cand_ord = set()
    for trial in range(6):
        c_obj = rng.standard_normal(len(unord_profs)) if trial > 0 else np.zeros(len(unord_profs))
        res = milp(c=c_obj, integrality=np.ones(len(unord_profs)), bounds=Bounds(0, 51),
                   constraints=LinearConstraint(np.array(c_rows), np.array(c_rhs), np.array(c_rhs)))
        if res.success:
            x = np.round(res.x).astype(int)
            for idx in np.where(x > 0)[0]:
                i, j, k, sa, sb, sc = unord_profs[idx]
                for (a, b, c) in set(permutations((i, j, k))):
                    for (ka, kb) in {(sa, sb), (sb, sa)}:
                        cand_ord.add((a, b, c, ka, kb, sc))
    profs = sorted(cand_ord)
    G6 = [
        [816, -144, -144, -72, -72, -36],
        [-144, 816, -144, -72, -72, -36],
        [-144, -144, 816, -72, -72, -36],
        [-72, -72, -72, 396, -36, -18],
        [-72, -72, -72, -36, 396, -18],
        [-36, -36, -36, -18, -18, 171],
    ]
    def get_v(p, idx): return m12_fracs[p[idx]][0] if idx < 3 else p[idx]
    rows, rhs = [], []
    def add_c(fn, val):
        rows.append([float(fn(p)) for p in profs])
        rhs.append(float(val))
    add_c(lambda p: 1, 51)
    for a in range(6):
        for b in range(a, 6):
            add_c(lambda p, a=a, b=b: get_v(p, a) * get_v(p, b), G6[a][b])
    for b in range(3):
        add_c(lambda p, b=b: m12_fracs[p[b]][2][2], 144)
        add_c(lambda p, b=b: (m12_fracs[p[b]][2][0] - m12_fracs[p[b]][2][1])**2, 768)
        add_c(lambda p, b=b: m12_fracs[p[b]][2][3], 576)
        add_c(lambda p, b=b: m12_fracs[p[b]][2][4], 720)
    print(f"Testing HiGHS MILP on {len(profs)} ordered profiles (time_limit=20s)...", flush=True)
    res2 = milp(c=np.zeros(len(profs)), integrality=np.ones(len(profs)), bounds=Bounds(0, 51),
                constraints=LinearConstraint(np.array(rows), np.array(rhs), np.array(rhs)),
                options={'time_limit': 20.0})
    print(f"HiGHS MILP on {len(profs)} vars: {'FEASIBLE!!' if res2.success else f'status={res2.status} ({res2.message})'}", flush=True)
    if res2.success:
        x = np.round(res2.x).astype(int)
        sol_list = []
        for idx in np.where(x > 0)[0]:
            p = profs[idx]
            for _ in range(int(x[idx])):
                sol_list.append([int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5])])
        print(f"Total distinct: {np.sum(x>0)}, total cols: {len(sol_list)}")
        with open("/tmp/gstar_stage48_sol.json", "w") as f:
            json.dump({"sol": sol_list, "m12_keys": [[int(s), int(q)] for (s, q), _ in M12_list]}, f)
