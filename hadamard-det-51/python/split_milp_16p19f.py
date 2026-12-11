import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
import time

# Exact Split Stage-4 MILP for 16-pair + 19-fixed Z_2 realization of G*:
#   51 columns = 19 FIXED columns (Z_2-invariant: x_a == x_b on all 16 pairs!)
#              + 16 PAIRED column pairs (x^{(m)}, x^{(m+16)}), where:
#                  - Each paired column x has EXACTLY 12 diffs across the 16 pairs (since E = W(16, 12) has 12 nonzeros per col!)
#                  - Notice: for M12_0 (6 pairs), M12_1 (6 pairs), K_6_0 (2 pairs), K_6_1 (2 pairs):
#                    n_diff_M12_0 + n_diff_M12_1 + n_diff_K6_0 + n_diff_K6_1 == 12!!
#                  - AND the two columns in a pair (x^{(m)}, x^{(m+16)}) have the EXACT SAME (s, q) on EVERY block!
#                    So EVERY paired-column profile appears with EVEN multiplicity (2 * m_t)!
#   Total fixed columns: sum f_t = 19 (from the 37 Z_2-invariant profiles!)
#   Total paired columns: sum 2 * m_t = 32 (so sum m_t = 16, from valid profiles with total n_diff == 12 on the 16 pairs!)
#
# Let's check if THIS exact integer MILP is FEASIBLE!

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

b12 = ((np.arange(4096)[:, None] >> np.arange(12)) & 1) * 2 - 1
s12 = b12.sum(axis=1)
q12 = np.einsum('ij,jk,ik->i', b12, M12_inv_int, b12)
nd12 = (b12[:, :6] != b12[:, 6:]).sum(axis=1)  # number of shift6 diffs in 0..6

# Unique (s, q, nd) for M12_0 and M12_1; unique (s, q) for M12_2
m_nd_pairs = sorted(set(zip(s12.tolist(), q12.tolist(), nd12.tolist())))
m_all_pairs = sorted(set(zip(s12.tolist(), q12.tolist())))
m_sh6_pairs = [(s, q) for s, q, nd in m_nd_pairs if nd == 0]
print(f"M12: {len(m_all_pairs)} (s,q), {len(m_nd_pairs)} (s,q,nd), {len(m_sh6_pairs)} shift6 (nd=0)")

# For K_6 with 2 pairs + 2 fixed:
#   sum s_6 = 2*a + b where a in {-2, 0, 2} (if 0 diffs), a in {-1, 1} (if 1 diff), a = 0 (if 2 diffs), b in {-2, 0, 2}
#   Let's enumerate all 2^6 = 64 vectors of K_6 and record (s_6, nd_k6) where nd_k6 = (x0!=x1) + (x2!=x3) in {0, 1, 2}!
b6 = ((np.arange(64)[:, None] >> np.arange(6)) & 1) * 2 - 1
sk6 = b6.sum(axis=1)
ndk6 = (b6[:, 0] != b6[:, 1]).astype(int) + (b6[:, 2] != b6[:, 3]).astype(int)
k6_nd_pairs = sorted(set(zip(sk6.tolist(), ndk6.tolist())))
print("K_6 (s, nd_k6) pairs:", len(k6_nd_pairs))

alpha = Fraction(1) - Fraction(36, 80) - Fraction(3, 60) - Fraction(6, 72) - Fraction(6, 72)
alpha_f = float(alpha)

k3_opts = [(s, Fraction(3, 48) - Fraction(s*s, 12*60), Fraction(s, 60)) for s in (-3, -1, 1, 3)]
k6_opts = [(s, nd, Fraction(6, 48) - Fraction(s*s, 12*72), Fraction(s, 72)) for s, nd in k6_nd_pairs]

# 1. Fixed columns (nd_total == 0 on M12_0, M12_1, K_6_0, K_6_1):
#    Record full unordered profile on (M12_0, M12_1) + M12_2 + (K_6_0, K_6_1) + K_3!
#    Wait: M12_0 & M12_1 are symmetric; M12_2 is distinct; K_6_0 & K_6_1 are symmetric; K_3 is distinct.
sh_arr = [(s, q/den12, s/80.0, Fraction(q, den12), Fraction(s, 80), q) for s, q in m_sh6_pairs]
al_arr = [(s, q/den12, s/80.0, Fraction(q, den12), Fraction(s, 80), q) for s, q in m_all_pairs]
k6_zero = [(s, q, w) for s, nd, q, w in k6_opts if nd == 0]

fixed_profs = set()
for i in range(len(sh_arr)):
    s1, q1f, w1f, q1x, w1x, q1n = sh_arr[i]
    for j in range(i, len(sh_arr)):
        s2, q2f, w2f, q2x, w2x, q2n = sh_arr[j]
        for s3, q3f, w3f, q3x, w3x, q3n in al_arr:
            qf123 = q1f + q2f + q3f
            if qf123 > 1.0 + 1e-6: continue
            wf123 = w1f + w2f + w3f
            for sk1, qk1, wk1 in k6_zero:
                for sk2, qk2, wk2 in k6_zero:
                    if sk2 < sk1: continue
                    for s3c, q3c, w3c in k3_opts:
                        wf = wf123 + float(wk1 + wk2 + w3c)
                        if abs(qf123 + float(qk1 + qk2 + q3c) + (wf*wf)/alpha_f - 1.0) < 1e-6:
                            wx = w1x + w2x + w3x + wk1 + wk2 + w3c
                            if q1x + q2x + q3x + qk1 + qk2 + q3c + (wx*wx)/alpha == 1:
                                p1 = (tuple(sorted([(s1, q1n), (s2, q2n)])), (s3, q3n), (sk1, sk2), s3c)
                                p2 = (tuple(sorted([(-s1, q1n), (-s2, q2n)])), (-s3, q3n), (-sk2, -sk1), -s3c)
                                fixed_profs.add(min(p1, p2))
fixed_profs = sorted(fixed_profs)
print(f"Fixed column profiles: {len(fixed_profs)}")

# 2. Paired columns: total nd = nd1 + nd2 + ndk1 + ndk2 == 12!
#    Notice: since nd1 <= 6, nd2 <= 6, ndk1 <= 2, ndk2 <= 2, nd1 + nd2 MUST be in {8, 9, 10, 11, 12}!
#    That cuts the search space by 95%!!
m_nd_arr = [(s, q/den12, s/80.0, Fraction(q, den12), Fraction(s, 80), q, nd) for s, q, nd in m_nd_pairs]
# Filter pairs (i <= j) with nd1 + nd2 >= 8!
m12_nd_pairs = []
for i in range(len(m_nd_arr)):
    s1, q1f, w1f, q1x, w1x, q1n, nd1 = m_nd_arr[i]
    for j in range(i, len(m_nd_arr)):
        s2, q2f, w2f, q2x, w2x, q2n, nd2 = m_nd_arr[j]
        if nd1 + nd2 >= 8:
            m12_nd_pairs.append(((s1, q1n), (s2, q2n), nd1+nd2, q1f+q2f, w1f+w2f, q1x+q2x, w1x+w2x))
print(f"Paired (M12_0, M12_1) combos with nd1+nd2>=8: {len(m12_nd_pairs)}")

# Group (K_6_0, K_6_1, K_3) by ndk = ndk1 + ndk2 in {0, 1, 2, 3, 4}
from collections import defaultdict
cl_by_nd = defaultdict(list)
for sk1, ndk1, qk1, wk1 in k6_opts:
    for sk2, ndk2, qk2, wk2 in k6_opts:
        if (sk2, ndk2) < (sk1, ndk1): continue
        for s3c, q3c, w3c in k3_opts:
            cl_by_nd[ndk1 + ndk2].append((tuple(sorted([sk1, sk2])), s3c, float(qk1+qk2+q3c), float(wk1+wk2+w3c), qk1+qk2+q3c, wk1+wk2+w3c))

paired_profs = set()
# Vectorize over (m12_nd_pairs x al_arr) grouped by required ndk = 12 - (nd1+nd2)
for ndk in range(5):
    req_nd12 = 12 - ndk
    sub12 = [x for x in m12_nd_pairs if x[2] == req_nd12]
    subcl = cl_by_nd[ndk]
    if not sub12 or not subcl: continue
    # Combine sub12 x al_arr
    # Actually combine subcl x al_arr (smaller!)
    R_list = []
    for sk, s3c, qfc, wfc, qxc, wxc in subcl:
        for s3, q3f, w3f, q3x, w3x, q3n in al_arr:
            R_list.append((sk, s3c, (s3, q3n), qfc+q3f, wfc+w3f, qxc+q3x, wxc+w3x))
    L_qf = np.array([x[3] for x in sub12])
    L_wf = np.array([x[4] for x in sub12])
    R_qf = np.array([x[3] for x in R_list])
    R_wf = np.array([x[4] for x in R_list])
    chunk = 512
    for start in range(0, len(sub12), chunk):
        end = min(len(sub12), start + chunk)
        val = L_qf[start:end, None] + R_qf[None, :] + ((L_wf[start:end, None] + R_wf[None, :])**2) / alpha_f
        ii, jj = np.where(np.abs(val - 1.0) < 1e-6)
        for ai, bj in zip(ii.tolist(), jj.tolist()):
            m1, m2, _, _, _, qx12, wx12 = sub12[start + ai]
            sk, s3c, m3, _, _, qxR, wxR = R_list[bj]
            wx = wx12 + wxR
            if qx12 + qxR + (wx*wx)/alpha == 1:
                p1 = (tuple(sorted([m1, m2])), m3, sk, s3c)
                p2 = (tuple(sorted([(-m1[0], m1[1]), (-m2[0], m2[1])])), (-m3[0], m3[1]), (-sk[1], -sk[0]), -s3c)
                paired_profs.add(min(p1, p2))

paired_profs = sorted(paired_profs)
print(f"Paired column profiles (nd_total==12): {len(paired_profs)} (found in {time.time()-t0:.2f}s)")

# 3. Build EXACT Split Stage-4 MILP!
# Variables:
#   f_0..f_{nf-1} >= 0 integer (sum = 19, weight 1 each)
#   m_0..m_{np-1} >= 0 integer (sum = 16, weight 2 each -> 32 paired columns!)
nf = len(fixed_profs)
np_ = len(paired_profs)
n_var = nf + np_
all_profs = fixed_profs + paired_profs
weights = [1.0]*nf + [2.0]*np_

rows_A, rhs_b = [], []
# Separate counts: sum f = 19, sum m = 16
rows_A.append([1.0]*nf + [0.0]*np_); rhs_b.append(19.0)
rows_A.append([0.0]*nf + [1.0]*np_); rhs_b.append(16.0)

def add_moment(fn, target):
    rows_A.append([weights[i] * fn(all_profs[i]) for i in range(n_var)])
    rhs_b.append(float(target))

# Moments separating (M12_0, M12_1) from M12_2!
# M12_0 + M12_1 diag sum: 2 * 816 = 1632
add_moment(lambda pr: pr[0][0][0]**2 + pr[0][1][0]**2, 1632)
# M12_0 * M12_1 cross: -144
add_moment(lambda pr: pr[0][0][0] * pr[0][1][0], -144)
# M12_0 + M12_1 q-trace: 2 * (12 - 12/80) * den12
tq1 = int(Fraction(1) * (12 - Fraction(12, 80)) * den12)
add_moment(lambda pr: pr[0][0][1] + pr[0][1][1], 2 * tq1)
# M12_2 diag sum: 816
add_moment(lambda pr: pr[1][0]**2, 816)
# M12_2 q-trace: tq1
add_moment(lambda pr: pr[1][1], tq1)
# (M12_0 + M12_1) * M12_2 cross: 2 * (-144) = -288
add_moment(lambda pr: (pr[0][0][0] + pr[0][1][0]) * pr[1][0], -288)
# K_6_0 + K_6_1 diag sum: 2 * 6 * (48 + 18) = 792
add_moment(lambda pr: pr[2][0]**2 + pr[2][1]**2, 792)
# K_6_0 * K_6_1 cross: -36
add_moment(lambda pr: pr[2][0] * pr[2][1], -36)
# K_3 diag sum: 3 * (48 + 9) = 171
add_moment(lambda pr: pr[3]**2, 171)
# (K_6_0 + K_6_1) * K_3 cross: 2 * (-18) = -36
add_moment(lambda pr: (pr[2][0] + pr[2][1]) * pr[3], -36)
# (M12_0 + M12_1) * (K_6_0 + K_6_1) cross: 4 * (-72) = -288
add_moment(lambda pr: (pr[0][0][0] + pr[0][1][0]) * (pr[2][0] + pr[2][1]), -288)
# M12_2 * (K_6_0 + K_6_1) cross: 2 * (-72) = -144
add_moment(lambda pr: pr[1][0] * (pr[2][0] + pr[2][1]), -144)
# (M12_0 + M12_1) * K_3 cross: 2 * (-36) = -72
add_moment(lambda pr: (pr[0][0][0] + pr[0][1][0]) * pr[3], -72)
# M12_2 * K_3 cross: -36
add_moment(lambda pr: pr[1][0] * pr[3], -36)

A_eq = np.array(rows_A, dtype=float)
b_eq = np.array(rhs_b, dtype=float)
res = milp(c=np.zeros(n_var), integrality=np.ones(n_var), bounds=Bounds(0, 19), constraints=LinearConstraint(A_eq, b_eq, b_eq))
print(f"\nEXACT SPLIT STAGE-4 MILP for 16-pair + 19-fixed: {'FEASIBLE!!' if res.success else 'INFEASIBLE!!'} ({time.time()-t0:.2f}s)")
if res.success:
    print("Fixed columns (sum=19):")
    for i in range(nf):
        if res.x[i] > 0.5:
            print(f"  f={int(round(res.x[i])):2d}  {fixed_profs[i]}")
    print("Paired column pairs (sum=16, each x2):")
    for i in range(np_):
        if res.x[nf + i] > 0.5:
            print(f"  m={int(round(res.x[nf+i])):2d}  {paired_profs[i]}")
