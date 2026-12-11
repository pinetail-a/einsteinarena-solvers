import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
import time

# Stage-4.5 MILP on G* = 3 x Cay(Z_12, [2, 3, 4, 6]) + K(3, 6, 6):
# Enforce NOT ONLY the all-ones moments (s = s_E + s_O),
# BUT ALSO the exact E/O splitting moments (d_EO = s_E - s_O, so s_E^2 + s_O^2 and s_E*s_O)
# AND the exact twin-pair norm sum_{i=0}^5 (x_i - x_{i+6})^2 = 4 * n_diff (where sum_cols n_diff = 6 * 24 = 144 per copy)!
#
# Check exact targets for ONE copy of M12 = Cay(Z_12, [2, 3, 4, 6]):
#   E = {0, 2, 4, 6, 8, 10} (a K_6 clique: 1_E^T G 1_E = 6*51 + 30*3 = 396)
#   O = {1, 3, 5, 7, 9, 11} (a K_6 clique: 1_O^T G 1_O = 396)
#   E vs O: each e in E has 2 neighbors (+3) and 4 non-neighbors (-1) in O -> 1_E^T G 1_O = 6*(2*3 + 4*(-1)) = 12!
#   Check: (1_E + 1_O)^T G (1_E + 1_O) = 396 + 396 + 2*12 = 816! (Matches 12*68 = 816!)
#   And (1_E - 1_O)^T G (1_E - 1_O) = 396 + 396 - 2*12 = 768!
#   So across all 51 columns and 3 copies of M12:
#     sum_cols (d_EO_1^2 + d_EO_2^2 + d_EO_3^2) = 3 * 768 = 2304!
#     sum_cols (n_diff_1 + n_diff_2 + n_diff_3) = 3 * (6 * 24) = 432!
#   WAIT: also for the 3-prism K_2 x K_3 on the 6 twin pairs:
#     Pair sums p_0 = x_0+x_6, p_1 = x_2+x_8, p_2 = x_4+x_10 (in E), q_0 = x_3+x_9, q_1 = x_5+x_11, q_2 = x_1+x_7 (in O).
#     Notice (p_i - q_i) has: (1_{E_i} - 1_{O_i})^T G (1_{E_i} - 1_{O_i}) = 2*(51+3) + 2*(51+3) - 2*(4*3) = 216 - 24 = 192!
#     Wait: each of the 4 entries between E_i and O_i is +3 -> 4*3 = 12, so -2*(12) = -24? Wait:
#     1_{E_i}^T G 1_{E_i} = 2*51 + 2*3 = 108. 1_{E_i}^T G 1_{O_i} = 4*3 = 12.
#     So (p_i - q_i)^2 sums over 51 cols to 108 + 108 - 24 = 192!
#     And sum_{i=0}^2 (p_i - q_i)^2 sums over 51 cols to 3 * 192 = 576 (and over 3 copies: 1728)!
#     And sum_{i=0}^2 (p_i + q_i)^2 sums over 51 cols to 3 * (108 + 108 + 24) = 720 (and over 3 copies: 2160)!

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
d_EO_sq = (s_E - s_O) ** 2
n_diff = (bits[:, :6] != bits[:, 6:]).sum(axis=1)
# Twin-pair sums: E0=(0,6), O0=(3,9); E1=(2,8), O1=(5,11); E2=(4,10), O2=(1,7)
p0 = bits[:, 0] + bits[:, 6]; q0 = bits[:, 3] + bits[:, 9]
p1 = bits[:, 2] + bits[:, 8]; q1 = bits[:, 5] + bits[:, 11]
p2 = bits[:, 4] + bits[:, 10]; q2 = bits[:, 1] + bits[:, 7]
pmq_sq = (p0 - q0)**2 + (p1 - q1)**2 + (p2 - q2)**2
ppq_sq = (p0 + q0)**2 + (p1 + q1)**2 + (p2 + q2)**2
q12_num = np.einsum('ij,jk,ik->i', bits, M12_inv_int, bits)

# Group by (s_all, q12_num, d_EO_sq, n_diff, pmq_sq, ppq_sq)
feats = sorted(set(zip(s_all.tolist(), q12_num.tolist(), d_EO_sq.tolist(), n_diff.tolist(), pmq_sq.tolist(), ppq_sq.tolist())))
print(f"Unique refined M12 feature tuples: {len(feats)}")

# Notice: we can first keep unique (s, q) to find valid (s1,q1,s2,q2,s3,q3,scl), THEN expand to refined features!
# Even simpler: check if (s, q) uniquely determines (d_EO_sq, n_diff, pmq_sq, ppq_sq) or how many refined tuples per (s, q)!
from collections import defaultdict
sq_to_feats = defaultdict(list)
for f in feats:
    sq_to_feats[(f[0], f[1])].append(f[2:])
max_mult = max(len(v) for v in sq_to_feats.values())
print(f"Unique (s, q): {len(sq_to_feats)}, max refined tuples per (s, q): {max_mult}")

# Build all valid Stage-4 (s, q) profiles, then expand each (s, q) into its refined features!
p = (3, 6, 6)
alpha = Fraction(1) - Fraction(36, 80) - sum(Fraction(c, 48 + 4*c) for c in p)
alpha_f = float(alpha)
clique_opts = [[(s, Fraction(c, 48) - Fraction(s*s, 12*(48+4*c)), Fraction(s, 48+4*c)) for s in range(-c, c+1, 2)] for c in p]
cl_combos = [((), 0.0, 0.0, Fraction(0), Fraction(0))]
for opts in clique_opts:
    cl_combos = [(ss+(s,), qf+float(qc), wf+float(wc), qx+qc, wx+wc) for ss, qf, wf, qx, wx in cl_combos for s, qc, wc in opts]

sq_list = sorted(sq_to_feats.keys())
m12_arr = [(s, q / den12, s / 80.0, Fraction(q, den12), Fraction(s, 80), q) for s, q in sq_list]
min_cl_q = min(x[1] for x in cl_combos)

valid_sq = set()
n12 = len(m12_arr)
for i in range(n12):
    s1, q1f, w1f, q1x, w1x, q1n = m12_arr[i]
    for j in range(i, n12):
        s2, q2f, w2f, q2x, w2x, q2n = m12_arr[j]
        for k in range(j, n12):
            s3, q3f, w3f, q3x, w3x, q3n = m12_arr[k]
            qf1 = q1f + q2f + q3f
            if qf1 + min_cl_q > 1.0 + 1e-8: continue
            wf1 = w1f + w2f + w3f
            for scl, qf2, wf2, qx2, wx2 in cl_combos:
                wf = wf1 + wf2
                if abs(qf1 + qf2 + (wf*wf)/alpha_f - 1.0) < 1e-7:
                    wx = w1x + w2x + w3x + wx2
                    if q1x + q2x + q3x + qx2 + (wx*wx)/alpha == 1:
                        m_part = tuple(sorted([(s1, q1n), (s2, q2n), (s3, q3n)]))
                        nm_part = tuple(sorted([(-s1, q1n), (-s2, q2n), (-s3, q3n)]))
                        nscl = tuple(-s for s in scl)
                        valid_sq.add(min((m_part, scl), (nm_part, nscl)))

# Expand valid_sq into refined profiles!
refined_profs = set()
for m_part, scl in valid_sq:
    f1s = sq_to_feats[m_part[0]]
    f2s = sq_to_feats[m_part[1]]
    f3s = sq_to_feats[m_part[2]]
    for f1 in f1s:
        for f2 in f2s:
            for f3 in f3s:
                # Aggregate sums across the 3 copies (d_EO_sq, n_diff, pmq_sq, ppq_sq)
                agg = tuple(f1[t] + f2[t] + f3[t] for t in range(4))
                refined_profs.add((m_part, scl, agg))

refined_profs = sorted(refined_profs)
n_var = len(refined_profs)
print(f"Expanded to {n_var} refined Stage-4.5 profiles in {time.time()-t0:.2f}s")

rows_A, rhs_b = [], []
rows_A.append([1.0]*n_var); rhs_b.append(51.0)
rows_A.append([float(sum(s*s for s, q in pr[0])) for pr in refined_profs]); rhs_b.append(2448.0)
rows_A.append([float(pr[0][0][0]*pr[0][1][0] + pr[0][0][0]*pr[0][2][0] + pr[0][1][0]*pr[0][2][0]) for pr in refined_profs]); rhs_b.append(-432.0)
target_qsum = int(Fraction(3)*(12 - Fraction(12, 80))*den12)
rows_A.append([float(sum(q for s, q in pr[0])) for pr in refined_profs]); rhs_b.append(float(target_qsum))
for b in range(3):
    cb = p[b]
    rows_A.append([float(pr[1][b]**2) for pr in refined_profs]); rhs_b.append(float(cb*(48 + 3*cb)))
for b1 in range(3):
    for b2 in range(b1+1, 3):
        rows_A.append([float(pr[1][b1]*pr[1][b2]) for pr in refined_profs]); rhs_b.append(float(-p[b1]*p[b2]))
for b in range(3):
    rows_A.append([float(sum(s for s, q in pr[0])*pr[1][b]) for pr in refined_profs]); rhs_b.append(float(-36*p[b]))

# NEW Stage-4.5 eigenvector moments!
# d_EO_sq: 3 * 768 = 2304
rows_A.append([float(pr[2][0]) for pr in refined_profs]); rhs_b.append(2304.0)
# n_diff: 3 * 144 = 432
rows_A.append([float(pr[2][1]) for pr in refined_profs]); rhs_b.append(432.0)
# pmq_sq: 3 * 576 = 1728
rows_A.append([float(pr[2][2]) for pr in refined_profs]); rhs_b.append(1728.0)
# ppq_sq: 3 * 720 = 2160
rows_A.append([float(pr[2][3]) for pr in refined_profs]); rhs_b.append(2160.0)

A_eq = np.array(rows_A, dtype=float)
b_eq = np.array(rhs_b, dtype=float)
res = milp(c=np.zeros(n_var), integrality=np.ones(n_var), bounds=Bounds(0, 51), constraints=LinearConstraint(A_eq, b_eq, b_eq))
print(f"Stage-4.5 MILP result: {'FEASIBLE!!' if res.success else 'INFEASIBLE!!'} ({time.time()-t0:.2f}s)")
