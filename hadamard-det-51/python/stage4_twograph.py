import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
import time

# Run exact Stage-4 column-profile MILP on all 8 HM-passing two-graph Grams!
def circ_M(v, S_half):
    S = set()
    for s in S_half: S.add(s); S.add(v - s)
    M = sp.zeros(v, v)
    for i in range(v):
        for j in range(v):
            if i == j: M[i, j] = 52
            elif (j - i) % v in S: M[i, j] = 4
    Minv = M.inv()
    den = 1
    for val in Minv: den = sp.ilcm(den, val.q)
    Minv_int = np.array([[int(Minv[i, j] * den) for j in range(v)] for i in range(v)], dtype=np.int64)
    # Enumerate all 2^v vectors (v <= 11 => <= 2048!)
    bits = ((np.arange(1 << v)[:, None] >> np.arange(v)) & 1) * 2 - 1
    sums = bits.sum(axis=1)
    qnum = np.einsum('ij,jk,ik->i', bits, Minv_int, bits)
    pairs = sorted(set(zip(sums.tolist(), qnum.tolist())))
    d = len(S)
    row_sum_M = 52 + 4 * d
    row_sum_G = 51 + 3 * d - (v - 1 - d)
    return v, d, row_sum_M, row_sum_G, den, pairs

cases = [
    ("43.347030", (5, [1]),    (10, [1, 2, 3, 5]), (1, 8, 12)),
    ("43.346407", (6, [1, 2]), (8,  [1, 3, 4]),    (1, 5, 17)),
    ("43.345042", (8, [1, 4]), (10, [1, 2, 3, 4]), (2, 3, 10)),
    ("43.344920", (8, [1, 4]), (10, [2, 3, 5]),    (15,)),
    ("43.344677", (5, [1]),    (11, [1, 2]),       (5, 14)),
    ("43.343040", (6, [1, 3]), (10, [2, 3, 5]),    (4, 4, 11)),
    ("43.342180", (5, [1]),    (10, [1, 2, 3, 4]), (2, 19)),
    ("43.341494", (10, [1, 5]),(10, [2, 4, 5]),    (11,)),
]

for sc_str, (v1, S1), (v2, S2), p in cases:
    t0 = time.time()
    v1, d1, rm1, rg1, den1, pairs1 = circ_M(v1, S1)
    v2, d2, rm2, rg2, den2, pairs2 = circ_M(v2, S2)
    alpha = Fraction(1) - Fraction(2 * v1, rm1) - Fraction(2 * v2, rm2) - sum(Fraction(c, 48 + 4*c) for c in p)
    alpha_f = float(alpha)

    # Build unordered pairs of H1 (2 copies) and unordered pairs of H2 (2 copies)
    o1 = [(s, q / den1, s / rm1, Fraction(q, den1), Fraction(s, rm1)) for s, q in pairs1]
    o2 = [(s, q / den2, s / rm2, Fraction(q, den2), Fraction(s, rm2)) for s, q in pairs2]

    p1_list = []
    for i in range(len(o1)):
        for j in range(i, len(o1)):
            sA, qAf, wAf, qAx, wAx = o1[i]
            sB, qBf, wBf, qBx, wBx = o1[j]
            p1_list.append(((sA, sB), (qAx, qBx), qAf+qBf, wAf+wBf, qAx+qBx, wAx+wBx))

    p2_list = []
    for i in range(len(o2)):
        for j in range(i, len(o2)):
            sA, qAf, wAf, qAx, wAx = o2[i]
            sB, qBf, wBf, qBx, wBx = o2[j]
            p2_list.append(((sA, sB), (qAx, qBx), qAf+qBf, wAf+wBf, qAx+qBx, wAx+wBx))

    cl_combos = [((), 0.0, 0.0, Fraction(0), Fraction(0))]
    for c in p:
        opts = [(s, Fraction(c, 48) - Fraction(s*s, 12*(48+4*c)), Fraction(s, 48+4*c)) for s in range(-c, c+1, 2)]
        cl_combos = [(ss+(s,), qf+float(qc), wf+float(wc), qx+qc, wx+wc) for ss, qf, wf, qx, wx in cl_combos for s, qc, wc in opts]

    # Combine p1_list and cl_combos (smaller) or p1+p2?
    # Wait: len(p1_list) is ~20-100, len(cl_combos) is ~10-200, len(p2_list) is ~100-1500.
    # Sort p2_list by qf for pruning!
    min_q2 = min(x[2] for x in p2_list)
    min_qc = min(x[1] for x in cl_combos)

    # Pre-combine p1 and cl_combos
    left = []
    for (s1, q1, qf1, wf1, qx1, wx1) in p1_list:
        if qf1 + min_q2 + min_qc > 1.0 + 1e-7: continue
        for (scl, qfc, wfc, qxc, wxc) in cl_combos:
            if qf1 + qfc + min_q2 > 1.0 + 1e-7: continue
            left.append((s1, q1, scl, qf1+qfc, wf1+wfc, qx1+qxc, wx1+wxc))

    # Vectorize matching left x p2_list using numpy!
    L_qf = np.array([x[3] for x in left])
    L_wf = np.array([x[4] for x in left])
    R_qf = np.array([x[2] for x in p2_list])
    R_wf = np.array([x[3] for x in p2_list])

    valid_profiles = set()
    # Chunk over L to keep memory tiny
    chunk = 512
    for start in range(0, len(left), chunk):
        end = min(len(left), start + chunk)
        qsum = L_qf[start:end, None] + R_qf[None, :]
        wsum = L_wf[start:end, None] + R_wf[None, :]
        val = qsum + (wsum * wsum) / alpha_f
        ii, jj = np.where(np.abs(val - 1.0) < 1e-6)
        for a_i, b_j in zip(ii.tolist(), jj.tolist()):
            s1, q1, scl, _, _, qx1, wx1 = left[start + a_i]
            s2, q2, _, _, qx2, wx2 = p2_list[b_j]
            wx = wx1 + wx2
            if qx1 + qx2 + (wx * wx) / alpha == 1:
                m1 = tuple(sorted(zip(s1, q1)))
                m2 = tuple(sorted(zip(s2, q2)))
                nm1 = tuple(sorted((-s, q) for s, q in zip(s1, q1)))
                nm2 = tuple(sorted((-s, q) for s, q in zip(s2, q2)))
                nscl = tuple(-s for s in scl)
                valid_profiles.add(min((m1, m2, scl), (nm1, nm2, nscl)))

    valid_profiles = sorted(valid_profiles)
    if len(valid_profiles) == 0:
        print(f"{sc_str} 2xZ_{v1}{S1}+2xZ_{v2}{S2}+K{p}: 0 profiles -> INFEASIBLE ({time.time()-t0:.2f}s)")
        continue

    # Build Stage-4 MILP!
    n_var = len(valid_profiles)
    rows_A, rhs_b = [], []
    # 1. sum n_t = 51
    rows_A.append([1.0] * n_var); rhs_b.append(51.0)
    # 2. H1 diag sum: sum (s1a^2 + s1b^2) = 2 * v1 * rg1
    rows_A.append([float(sum(s*s for s, q in pr[0])) for pr in valid_profiles]); rhs_b.append(float(2 * v1 * rg1))
    # 3. H1 cross: sum s1a*s1b = -v1*v1
    rows_A.append([float(pr[0][0][0] * pr[0][1][0]) for pr in valid_profiles]); rhs_b.append(float(-v1 * v1))
    # 4. H1 q-trace: sum (q1a + q1b)*den1 = 2 * (v1 - v1/rm1) * den1
    tq1 = Fraction(2) * (v1 - Fraction(v1, rm1)) * den1
    rows_A.append([float(sum(q * den1 for s, q in pr[0])) for pr in valid_profiles]); rhs_b.append(float(tq1))
    # 5. H2 diag sum: sum (s2a^2 + s2b^2) = 2 * v2 * rg2
    rows_A.append([float(sum(s*s for s, q in pr[1])) for pr in valid_profiles]); rhs_b.append(float(2 * v2 * rg2))
    # 6. H2 cross: sum s2a*s2b = -v2*v2
    rows_A.append([float(pr[1][0][0] * pr[1][1][0]) for pr in valid_profiles]); rhs_b.append(float(-v2 * v2))
    # 7. H2 q-trace
    tq2 = Fraction(2) * (v2 - Fraction(v2, rm2)) * den2
    rows_A.append([float(sum(q * den2 for s, q in pr[1])) for pr in valid_profiles]); rhs_b.append(float(tq2))
    # 8. H1-H2 cross: sum (s1a+s1b)*(s2a+s2b) = -4 * v1 * v2
    rows_A.append([float(sum(s for s, q in pr[0]) * sum(s for s, q in pr[1])) for pr in valid_profiles]); rhs_b.append(float(-4 * v1 * v2))
    # 9. Clique diag, cross, and H1/H2-clique cross
    nc = len(p)
    for b in range(nc):
        cb = p[b]
        rows_A.append([float(pr[2][b]**2) for pr in valid_profiles]); rhs_b.append(float(cb * (48 + 3*cb)))
        rows_A.append([float(sum(s for s, q in pr[0]) * pr[2][b]) for pr in valid_profiles]); rhs_b.append(float(-2 * v1 * cb))
        rows_A.append([float(sum(s for s, q in pr[1]) * pr[2][b]) for pr in valid_profiles]); rhs_b.append(float(-2 * v2 * cb))
    for b1 in range(nc):
        for b2 in range(b1 + 1, nc):
            rows_A.append([float(pr[2][b1] * pr[2][b2]) for pr in valid_profiles]); rhs_b.append(float(-p[b1] * p[b2]))

    A_eq = np.array(rows_A, dtype=float)
    b_eq = np.array(rhs_b, dtype=float)
    res = milp(c=np.zeros(n_var), integrality=np.ones(n_var), bounds=Bounds(0, 51), constraints=LinearConstraint(A_eq, b_eq, b_eq))
    print(f"{sc_str} 2xZ_{v1}{S1}+2xZ_{v2}{S2}+K{p}: {n_var:4d} profiles -> Stage-4 {'FEASIBLE!!' if res.success else 'INFEASIBLE'} ({time.time()-t0:.2f}s)")
