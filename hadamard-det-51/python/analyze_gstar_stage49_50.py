#!/usr/bin/env python3
"""
Stage-4.9 (K3 3-way split) & Stage-5.0 (K6 linear compatibility) analysis for G* (43.341115):
  G* = 3 * M12^{deg=7} + K6^{(1)} + K6^{(2)} + K3.
  1) Solve per-copy Stage-4.8 MILP for multiple distinct vertices.
  2) Test Stage-4.9 K3 3-way split (36 sc=1 cols partitioned into 3 groups of 12 with equal block sums).
  3) Test Stage-5.0 single-block K6 CP-SAT:
       K6^{(a)} * K6^{(a)T} = 48*I + 3*J,
       K6^{(a)} * K3^T = -J,
       K6^{(a)} * s_{M12}^{(m)} = -12 * 1_6 (m=0,1,2),
       K6^{(a)} * s_{K6}^{(other)} = -6 * 1_6.
  4) If Stage-5.0 passes, test 15x51 (K6^{(1)} + K6^{(2)} + K3) exact realization!
"""
import time
import numpy as np
import sympy as sp
from fractions import Fraction
from itertools import permutations
from scipy.optimize import milp, LinearConstraint, Bounds
from ortools.sat.python import cp_model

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
key_to_idx = {(s, q): idx for idx, ((s, q), _) in enumerate(M12_list)}
neg_idx = {idx: key_to_idx[(-s, q)] for idx, ((s, q), _) in enumerate(M12_list)}

def k_quad(sz, s):
    return Fraction(sz, 48) - Fraction(s * s, 12 * (48 + 4 * sz))

raw_profs = set()
k_unord = []
for sa in [-6, -4, -2, 0, 2, 4, 6]:
    for sb in [-6, -4, -2, 0, 2, 4, 6]:
        if sa > sb: continue
        for sc in [-3, -1, 1, 3]:
            k_unord.append((sa, sb, sc, float(k_quad(6, sa) + k_quad(6, sb) + k_quad(3, sc)), (sa+sb)/72.0 + sc/60.0))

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
                            ii, jj, kk = neg_idx[i], neg_idx[j], neg_idx[k]
                            saa, sbb, scc = -sa, -sb, -sc
                        else:
                            ii, jj, kk = i, j, k
                            saa, sbb, scc = sa, sb, sc
                        for (a, b, c) in set(permutations((ii, jj, kk))):
                            for (ka, kb) in {(saa, sbb), (sbb, saa)}:
                                raw_profs.add((a, b, c, ka, kb, scc))

profs = sorted(raw_profs)
n_p = len(profs)
print(f"G*: {n_p} ordered exact profiles ({time.time()-t0:.2f}s)", flush=True)

G6 = [
    [816, -144, -144, -72, -72, -36],
    [-144, 816, -144, -72, -72, -36],
    [-144, -144, 816, -72, -72, -36],
    [-72, -72, -72, 396, -36, -18],
    [-72, -72, -72, -36, 396, -18],
    [-36, -36, -36, -18, -18, 171],
]

def get_sums(p):
    return (m12_fracs[p[0]][0], m12_fracs[p[1]][0], m12_fracs[p[2]][0], p[3], p[4], p[5])

P_sums = np.array([get_sums(p) for p in profs], dtype=int)

rows, rhs = [], []
rows.append(np.ones(n_p)); rhs.append(51.0)
for a in range(6):
    for b in range(a, 6):
        rows.append((P_sums[:, a] * P_sums[:, b]).astype(float))
        rhs.append(float(G6[a][b]))
for b in range(3):
    rows.append(np.array([float(m12_fracs[p[b]][2][2]) for p in profs])); rhs.append(144.0)
    rows.append(np.array([float((m12_fracs[p[b]][2][0] - m12_fracs[p[b]][2][1])**2) for p in profs])); rhs.append(768.0)
    rows.append(np.array([float(m12_fracs[p[b]][2][3]) for p in profs])); rhs.append(576.0)
    rows.append(np.array([float(m12_fracs[p[b]][2][4]) for p in profs])); rhs.append(720.0)
A48 = np.vstack(rows); b48 = np.array(rhs)

def solve_gstar_k3_split(sol_counts):
    cols_sc3, cols_sc1 = [], []
    for i, cnt in enumerate(sol_counts):
        for _ in range(cnt):
            s = tuple(P_sums[i].tolist())
            if s[5] == 3: cols_sc3.append((s, profs[i]))
            else: cols_sc1.append((s, profs[i]))
    if len(cols_sc3) != 15 or len(cols_sc1) != 36:
        return None
    m_part = cp_model.CpModel()
    gvar = [[m_part.NewBoolVar(f'g_{c}_{g}') for g in range(3)] for c in range(36)]
    for c in range(36): m_part.Add(sum(gvar[c]) == 1)
    for g in range(3): m_part.Add(sum(gvar[c][g] for c in range(36)) == 12)
    for b in range(5):
        s_tot = sum(s[b] for s, _ in cols_sc1)
        if s_tot % 3 != 0: return None
        tgt = s_tot // 3
        for g in range(3):
            m_part.Add(sum(cols_sc1[c][0][b] * gvar[c][g] for c in range(36)) == tgt)
    spart = cp_model.CpSolver()
    spart.parameters.max_time_in_seconds = 3.0
    if spart.Solve(m_part) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    cols = [(s, p, 0) for s, p in cols_sc3]
    for c in range(36):
        g = [k for k in range(3) if spart.Value(gvar[c][k]) == 1][0] + 1
        cols.append((cols_sc1[c][0], cols_sc1[c][1], g))
    return cols

def check_k6_stage50(cols, kb_idx, timeout_s=4.0):
    # kb_idx in {3, 4} (K6^(1) or K6^(2))
    other_idx = 4 if kb_idx == 3 else 3
    K3 = np.ones((3, 51), dtype=int)
    for c, (_, _, g) in enumerate(cols):
        if g > 0: K3[g - 1, c] = -1
    s_m12 = [[cols[c][0][m] for c in range(51)] for m in range(3)]
    sum_m12 = [sum(s_m12[m]) for m in range(3)]
    s_oth = [cols[c][0][other_idx] for c in range(51)]
    sum_oth = sum(s_oth)

    model = cp_model.CpModel()
    x = [[None]*51 for _ in range(6)]
    for c in range(51):
        sb = cols[c][0][kb_idx]
        n_pos = (sb + 6) // 2
        if n_pos == 6:
            for k in range(6): x[k][c] = model.NewConstant(1)
        elif n_pos == 0:
            for k in range(6): x[k][c] = model.NewConstant(0)
        else:
            vs = [model.NewBoolVar(f'x_{k}_{c}') for k in range(6)]
            model.Add(sum(vs) == n_pos)
            for k in range(6): x[k][c] = vs[k]
    # Symmetry breaking on rows of K6: lex order or just solve directly
    for k in range(6):
        # r_k * K3[kr] = -1 => sum_c (2x-1)K3 = -1 => 2 sum x*K3 - 27 = -1 => sum x*K3 = 13
        for kr in range(3):
            model.Add(sum(x[k][c] * int(K3[kr, c]) for c in range(51)) == 13)
        # r_k * s_m12[m] = -12 => sum x*s_m12 = (sum_m12 - 12) // 2
        for m in range(3):
            rhs_m = sum_m12[m] - 12
            if rhs_m % 2 != 0: return "PARITY_FAIL", 0.0, None
            model.Add(sum(x[k][c] * s_m12[m][c] for c in range(51)) == rhs_m // 2)
        # r_k * s_oth = -6 => sum x*s_oth = (sum_oth - 6) // 2
        rhs_o = sum_oth - 6
        if rhs_o % 2 != 0: return "PARITY_FAIL", 0.0, None
        model.Add(sum(x[k][c] * s_oth[c] for c in range(51)) == rhs_o // 2)

    # Pairwise inner product of K6 rows == +3
    # sum_c (2x_i-1)(2x_j-1) = 3 => 4 sum x_i x_j - 2 sum x_i - 2 sum x_j + 51 = 3 => 2 sum x_i x_j - sum x_i - sum x_j = -24
    for i in range(6):
        si = sum(x[i][c] for c in range(51))
        for j in range(i + 1, 6):
            sj = sum(x[j][c] for c in range(51))
            prods = []
            for c in range(51):
                if isinstance(x[i][c], cp_model.IntVar) and isinstance(x[j][c], cp_model.IntVar):
                    p = model.NewBoolVar(f'p_{i}_{j}_{c}')
                    model.AddMultiplicationEquality(p, [x[i][c], x[j][c]])
                    prods.append(p)
                else:
                    # one is constant 0 or 1
                    sb = cols[c][0][kb_idx]
                    if sb == 6: prods.append(1)
                    elif sb == -6: pass
            model.Add(2 * sum(prods) - si - sj == -24)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = timeout_s
    solver.parameters.num_search_workers = 4
    t1 = time.time()
    st = solver.Solve(model)
    mat = None
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        mat = np.array([[2 * solver.Value(x[k][c]) - 1 for c in range(51)] for k in range(6)], dtype=int)
    return solver.StatusName(st), time.time() - t1, mat

rng = np.random.default_rng(1234)
seen = set()
for trial in range(8):
    c_vec = np.zeros(n_p) if trial == 0 else rng.normal(size=n_p)
    res = milp(c=c_vec, integrality=np.ones(n_p), bounds=Bounds(0, 51),
               constraints=LinearConstraint(A48, b48, b48),
               options={"time_limit": 4.0})
    if res.x is None:
        print(f"G* trial {trial}: MILP_TIMEOUT", flush=True)
        continue
    sol = tuple(np.rint(res.x).astype(int).tolist())
    if sol in seen: continue
    seen.add(sol)
    cols = solve_gstar_k3_split(sol)
    if cols is None:
        # Check mod-3 residues!
        sc1_sums = [sum(P_sums[i, b] * sol[i] for i in range(n_p) if P_sums[i, 5] == 1) for b in range(5)]
        print(f"G* trial {trial}: K3_split=FAIL (sc1_sums mod 3 = {[s%3 for s in sc1_sums]})", flush=True)
        continue
    st1, dt1, m1 = check_k6_stage50(cols, 3, timeout_s=5.0)
    st2, dt2, m2 = check_k6_stage50(cols, 4, timeout_s=5.0)
    print(f"G* trial {trial}: K3_split=OK | Stage-5.0 K6^(1)={st1} ({dt1:.2f}s), K6^(2)={st2} ({dt2:.2f}s)", flush=True)
    if m1 is not None or m2 is not None:
        with open(f"/tmp/gstar_s49_{trial}.txt", "w") as f:
            for s, _, g in cols:
                f.write(" ".join(map(str, list(s) + [g])) + "\n")
