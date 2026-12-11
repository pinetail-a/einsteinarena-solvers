import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
import time

# Stage-4 exact column-profile MILP for G = 3 x Cay(Z_12, [2, 3, 4, 6]) + K(c1, c2, c3)
# Recall: for X X^T = G with X in {+-1}^{51x51}, each column x of X satisfies:
#   x^T G^{-1} x = 1!
# Wait: because G + J_51 = diag(M12, M12, M12, K_c1+J, K_c2+J, K_c3+J) is block-diagonal:
#   G^{-1} = M^{-1} + (M^{-1} 1)(M^{-1} 1)^T / (1 - 1^T M^{-1} 1)
#   So x^T G^{-1} x = sum_blocks x_b^T M_b^{-1} x_b + (sum_blocks 1^T M_b^{-1} x_b)^2 / (1 - 1^T M^{-1} 1) == 1!!
# Look how FAST that is to enumerate ALL valid column profiles!
# For each block b:
#   - Clique K_c: M_c = 48 I_c + 4 J_c => M_c^{-1} = (1/48) I_c - (1/(12*(48+4c))) J_c
#     So x_c^T M_c^{-1} x_c depends ONLY on s_c = sum(x_c) in {-c, -c+2, ..., c}!
#     Specifically: x_c^T M_c^{-1} x_c = c/48 - s_c^2 / (12*(48+4c)), and 1^T M_c^{-1} x_c = s_c / (48+4c)!
#   - M12 = Cay(Z_12, [2, 3, 4, 6]) + J_12 (diag 52, S={2,3,4,6,8,9,10} -> +4, else 0):
#     There are only 2^12 = 4096 binary vectors x_12 in {+-1}^12!
#     We can compute (q_12 = x_12^T M12^{-1} x_12, s_12 = sum(x_12)) for ALL 4096 vectors in 1ms!
#     Notice 1^T M12^{-1} x_12 = s_12 / 80 (since row sum of M12 is 52 + 7*4 = 80)!
#
# Let's compute the exact set of (q, s) pairs for M12, then find ALL exact tuples
# (p1, p2, p3, s_c1, s_c2, s_c3) with x^T G^{-1} x == 1, and run the exact Stage-4 moment MILP!

# Build M12
M12 = sp.zeros(12, 12)
S = {2, 3, 4, 6, 8, 9, 10}
for i in range(12):
    for j in range(12):
        if i == j: M12[i, j] = 52
        elif (j - i) % 12 in S: M12[i, j] = 4
M12_inv = M12.inv()
# Find common denominator of M12_inv
den12 = 1
for v in M12_inv:
    den12 = sp.ilcm(den12, v.q)
M12_inv_int = np.array([[int(M12_inv[i, j] * den12) for j in range(12)] for i in range(12)], dtype=np.int64)
print(f"den(M12_inv) = {den12}")

# Enumerate all 2^12 = 4096 vectors in {+-1}^12
bits = ((np.arange(4096)[:, None] >> np.arange(12)) & 1) * 2 - 1  # (4096, 12)
sums12 = bits.sum(axis=1)  # in {-12, -10, ..., 12}
q12_num = np.einsum('ij,jk,ik->i', bits, M12_inv_int, bits)  # x^T M12_inv x = q12_num / den12

# Unique (s12, q12_num) pairs!
pairs12 = sorted(set(zip(sums12.tolist(), q12_num.tolist())))
print(f"Unique (s12, q12) pairs for M12: {len(pairs12)}")

# Also check min q12_num
min_q12 = min(q for s, q in pairs12)

splits = [
    (3, 12),
    (3, 6, 6),
    (3, 5, 7),
    (3, 4, 8),
    (3, 3, 9),
    (2, 3, 10),
    (1, 3, 11),
]

for p in splits:
    t0 = time.time()
    # Exact alpha = 1 - 1^T M^{-1} 1 = 1 - 3*12/80 - sum c/(48+4c)
    alpha = Fraction(1) - Fraction(36, 80) - sum(Fraction(c, 48 + 4*c) for c in p)
    # Build clique (s_c, q_c, w_c) tables where w_c = s_c / (48 + 4c)
    clique_opts = []
    for c in p:
        opts = []
        for s in range(-c, c + 1, 2):
            qc = Fraction(c, 48) - Fraction(s * s, 12 * (48 + 4 * c))
            wc = Fraction(s, 48 + 4 * c)
            opts.append((s, qc, wc))
        clique_opts.append(opts)

    # M12 options: group by (s, q)
    m12_opts = [(s, Fraction(q, den12), Fraction(s, 80)) for s, q in pairs12]
    # Because 3 copies of M12 are symmetric, we can enumerate unordered triples (i <= j <= k)
    # Wait: even faster, meet-in-the-middle!
    # Left = 3 copies of M12 (only ~20 unique (s, q) pairs? Let's check len(pairs12)!)
    # Actually let's compute exact sum with float prefilter then Fraction verify!
    m12_arr = [(s, q / den12, s / 80.0, Fraction(q, den12), Fraction(s, 80)) for s, q in pairs12]

    # Precompute all combinations of cliques
    cl_combos = [((), 0.0, 0.0, Fraction(0), Fraction(0))]
    for opts in clique_opts:
        nxt = []
        for ss, qf, wf, qx, wx in cl_combos:
            for s, qc, wc in opts:
                nxt.append((ss + (s,), qf + float(qc), wf + float(wc), qx + qc, wx + wc))
        cl_combos = nxt

    # Build unordered triples of M12 options (i <= j <= k)
    alpha_f = float(alpha)
    min_cl_q = min(x[1] for x in cl_combos)
    max_cl_q = max(x[1] for x in cl_combos)
    m12_triples = []
    n12 = len(m12_arr)
    for i in range(n12):
        s1, q1f, w1f, q1x, w1x = m12_arr[i]
        for j in range(i, n12):
            s2, q2f, w2f, q2x, w2x = m12_arr[j]
            for k in range(j, n12):
                s3, q3f, w3f, q3x, w3x = m12_arr[k]
                qf = q1f + q2f + q3f
                if qf + min_cl_q > 1.0 + 1e-9:
                    continue
                m12_triples.append(((s1, s2, s3), (q1x, q2x, q3x), qf, w1f + w2f + w3f, q1x + q2x + q3x, w1x + w2x + w3x))

    # Match m12_triples with cl_combos
    # To avoid sign duplicates, require first nonzero sum > 0 (or just canonicalize sign at the end)
    valid_profiles = set()
    for (s12, q12s, qf1, wf1, qx1, wx1) in m12_triples:
        for (scl, qf2, wf2, qx2, wx2) in cl_combos:
            wf = wf1 + wf2
            val_f = qf1 + qf2 + (wf * wf) / alpha_f
            if abs(val_f - 1.0) < 1e-7:
                # Exact check!
                wx = wx1 + wx2
                if qx1 + qx2 + (wx * wx) / alpha == 1:
                    # Canonicalize under overall sign flip!
                    # Keep full profile: sorted M12 pairs (s_i, q_i) + clique sums scl
                    m_part = tuple(sorted(zip(s12, q12s)))
                    neg_m_part = tuple(sorted((-s, q) for s, q in zip(s12, q12s)))
                    neg_scl = tuple(-s for s in scl)
                    prof1 = (m_part, scl)
                    prof2 = (neg_m_part, neg_scl)
                    valid_profiles.add(min(prof1, prof2))

    valid_profiles = sorted(valid_profiles)
    # Now build Stage-4 MILP!
    # Variables: integer count n_t >= 0 for each profile t (Wait: we should include ALL permutations of the 3 M12 blocks
    # OR exploit symmetry: since the 3 M12 blocks are identical, in a symmetric/averaged moment system:
    #   sum_t n_t = 51
    #   For each clique block b (size c_b): sum_t n_t * s_{c_b}^2 = c_b * (48 + 4*c_b) = 1^T (K_{c_b}) 1!
    #   Wait: 1_c^T G_{cc} 1_c = c * 51 + c*(c-1)*3 = c*(48 + 3c)!
    #   Check! For X X^T = G, sum_{col k} (1_c^T x_k)^2 = 1_c^T X X^T 1_c = 1_c^T G_{cc} 1_c = c*(48 + 3c)!
    #   For distinct cliques b1 != b2: sum_{col k} s_{b1} * s_{b2} = 1_{b1}^T G_{b1,b2} 1_{b2} = - c_{b1} * c_{b2}!
    #   For M12 total sum (sum of the 3 M12 blocks, S_M = s1 + s2 + s3):
    #     sum_k (s1^2 + s2^2 + s3^2) = 3 * 1_12^T G_{M12} 1_12 = 3 * (12 * (51 + 7*3 - 4*1)) = 3 * (12 * 68) = 2448!
    #     Wait: row sum of G_{M12} is 51 + 7*3 + 4*(-1) = 68! So 1_12^T G_{M12} 1_12 = 12 * 68 = 816!
    #     And for two distinct M12 copies: 1_12^T (-J_12) 1_12 = -144!
    #     So sum_k (s1*s2 + s1*s3 + s2*s3) = 3 * (-144) = -432!
    #     And for M12 vs clique b: sum_k (s1 + s2 + s3) * s_b = 3 * (-12 * c_b) = -36 * c_b!
    #     And sum_k (q1 + q2 + q3) = 3 * tr(M12^{-1} G_{M12}) = 3 * tr(M12^{-1} (M12 - J_12)) = 3 * (12 - 12/80) = 3 * 11.85 = 35.55!
    #     (That's AUTOMATIC from sum_k x^T G^{-1} x = 51 if all clique and cross moments match, wait - let's include it too!)
    if len(valid_profiles) == 0:
        print(f"K{p}: 0 valid profiles -> INFEASIBLE ({time.time()-t0:.2f}s)")
        continue

    # Build linear constraints A_eq @ n = b_eq
    n_var = len(valid_profiles)
    rows_A = []
    rhs_b = []

    # 1. sum n_t = 51
    rows_A.append([1.0] * n_var)
    rhs_b.append(51.0)

    # 2. sum n_t * (s1^2 + s2^2 + s3^2) = 3 * 816 = 2448
    rows_A.append([float(sum(s*s for s, q in prof[0])) for prof in valid_profiles])
    rhs_b.append(2448.0)

    # 3. sum n_t * (s1*s2 + s1*s3 + s2*s3) = -432
    rows_A.append([float(prof[0][0][0]*prof[0][1][0] + prof[0][0][0]*prof[0][2][0] + prof[0][1][0]*prof[0][2][0]) for prof in valid_profiles])
    rhs_b.append(-432.0)

    # 4. sum n_t * (q1 + q2 + q3) * den12 = 3 * (12 - 12/80) * den12 = 3 * 11.85 * den12
    target_qsum = Fraction(3) * (12 - Fraction(12, 80)) * den12
    assert target_qsum.denominator == 1
    rows_A.append([float(sum(q * den12 for s, q in prof[0])) for prof in valid_profiles])
    rhs_b.append(float(int(target_qsum)))

    # 5. Clique diagonal moments: sum n_t * s_b^2 = c_b * (48 + 3*c_b)
    nc = len(p)
    for b in range(nc):
        cb = p[b]
        rows_A.append([float(prof[1][b] ** 2) for prof in valid_profiles])
        rhs_b.append(float(cb * (48 + 3 * cb)))

    # 6. Clique-clique cross moments: sum n_t * s_b1 * s_b2 = -c_b1 * c_b2
    for b1 in range(nc):
        for b2 in range(b1 + 1, nc):
            rows_A.append([float(prof[1][b1] * prof[1][b2]) for prof in valid_profiles])
            rhs_b.append(float(-p[b1] * p[b2]))

    # 7. M12-clique cross moments: sum n_t * (s1+s2+s3) * s_b = -36 * c_b
    for b in range(nc):
        rows_A.append([float(sum(s for s, q in prof[0]) * prof[1][b]) for prof in valid_profiles])
        rhs_b.append(float(-36 * p[b]))

    A_eq = np.array(rows_A, dtype=float)
    b_eq = np.array(rhs_b, dtype=float)
    res = milp(
        c=np.zeros(n_var),
        integrality=np.ones(n_var),
        bounds=Bounds(0, 51),
        constraints=LinearConstraint(A_eq, b_eq, b_eq),
    )
    status = "FEASIBLE!!" if res.success else "INFEASIBLE"
    print(f"K{str(p):12s}: {len(valid_profiles):4d} profiles -> Stage-4 MILP {status} ({time.time()-t0:.2f}s)")
