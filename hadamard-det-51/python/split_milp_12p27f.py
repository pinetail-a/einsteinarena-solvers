import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
from collections import defaultdict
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

b12 = ((np.arange(4096)[:, None] >> np.arange(12)) & 1) * 2 - 1
s12 = b12.sum(axis=1)
q12 = np.einsum('ij,jk,ik->i', b12, M12_inv_int, b12)
nd12 = (b12[:, :6] != b12[:, 6:]).sum(axis=1)

# Map (s, q) -> unique nd12 (we already verified max_mult==1!)
sq_to_nd = {}
for s, q, nd in zip(s12.tolist(), q12.tolist(), nd12.tolist()):
    sq_to_nd[(s, q)] = nd

alpha = Fraction(1) - Fraction(36, 80) - Fraction(3, 60) - Fraction(6, 72) - Fraction(6, 72)
alpha_f = float(alpha)

# --- CHECK 1: 12-pair + 27-fixed (M12_0 shift6 (6 pairs), K_6_0 (3 pairs), K_6_1 (3 pairs); M12_1, M12_2, K_3 FIXED!) ---
# For 12-pair + 27-fixed with 12 paired cols (A=H_12, B=-H_12):
#   - Every paired column has nd_M12_0 == 6 (so s_M12_0 == 0!), s_K6_0 == 0, s_K6_1 == 0!
#   - Every fixed column has nd_M12_0 == 0 (shift6-invariant), s_K6_0 in {-6,-2,2,6}, s_K6_1 in {-6,-2,2,6}!
m_all = sorted(sq_to_nd.keys())
m_sh6 = [sq for sq in m_all if sq_to_nd[sq] == 0]
m_nd6 = [sq for sq in m_all if sq_to_nd[sq] == 6]
print(f"M12: nd=0 has {len(m_sh6)} (s,q), nd=6 has {len(m_nd6)} (s,q): {m_nd6}")

k3_opts = [(s, Fraction(3, 48) - Fraction(s*s, 12*60), Fraction(s, 60)) for s in (-3, -1, 1, 3)]
k6_per = [(s, Fraction(6, 48) - Fraction(s*s, 12*72), Fraction(s, 72)) for s in (-6, -2, 2, 6)]
k6_zero_sum = [(0, Fraction(6, 48), Fraction(0))]

al_arr = [(s, q/den12, s/80.0, Fraction(q, den12), Fraction(s, 80), q) for s, q in m_all]
sh_arr = [(s, q/den12, s/80.0, Fraction(q, den12), Fraction(s, 80), q) for s, q in m_sh6]
nd6_arr = [(s, q/den12, s/80.0, Fraction(q, den12), Fraction(s, 80), q) for s, q in m_nd6]

# Build unordered pairs of M12_1, M12_2 (both free!)
al_pairs = []
for i in range(len(al_arr)):
    s1, q1f, w1f, q1x, w1x, q1n = al_arr[i]
    for j in range(i, len(al_arr)):
        s2, q2f, w2f, q2x, w2x, q2n = al_arr[j]
        al_pairs.append(((s1, q1n), (s2, q2n), q1f+q2f, w1f+w2f, q1x+q2x, w1x+w2x))
R_qf = np.array([x[2] for x in al_pairs])
R_wf = np.array([x[3] for x in al_pairs])

def find_profs(m0_list, k6_list):
    L = []
    for s0, q0f, w0f, q0x, w0x, q0n in m0_list:
        for i in range(len(k6_list)):
            sk1, qk1, wk1 = k6_list[i]
            for j in range(i, len(k6_list)):
                sk2, qk2, wk2 = k6_list[j]
                for s3c, q3c, w3c in k3_opts:
                    L.append(((s0, q0n), (sk1, sk2), s3c, q0f+float(qk1+qk2+q3c), w0f+float(wk1+wk2+w3c), q0x+qk1+qk2+q3c, w0x+wk1+wk2+w3c))
    L_qf = np.array([x[3] for x in L])
    L_wf = np.array([x[4] for x in L])
    profs = set()
    for start in range(0, len(L), 256):
        end = min(len(L), start + 256)
        val = L_qf[start:end, None] + R_qf[None, :] + ((L_wf[start:end, None] + R_wf[None, :])**2) / alpha_f
        ii, jj = np.where(np.abs(val - 1.0) < 1e-6)
        for ai, bj in zip(ii.tolist(), jj.tolist()):
            m0, sk, s3c, _, _, qxL, wxL = L[start + ai]
            m1, m2, _, _, qxR, wxR = al_pairs[bj]
            wx = wxL + wxR
            if qxL + qxR + (wx*wx)/alpha == 1:
                p1 = (m0, tuple(sorted([m1, m2])), sk, s3c)
                p2 = ((-m0[0], m0[1]), tuple(sorted([(-m1[0], m1[1]), (-m2[0], m2[1])])), (-sk[1], -sk[0]), -s3c)
                profs.add(min(p1, p2))
    return sorted(profs)

fixed12 = find_profs(sh_arr, k6_per)
paired12 = find_profs(nd6_arr, k6_zero_sum)
print(f"12-pair + 27-fixed: {len(fixed12)} fixed profiles, {len(paired12)} paired profiles ({time.time()-t0:.2f}s)")

if fixed12 and paired12:
    nf, np_ = len(fixed12), len(paired12)
    n_var = nf + np_
    all_p = fixed12 + paired12
    w_arr = [1.0]*nf + [2.0]*np_
    rows_A, rhs_b = [], []
    rows_A.append([1.0]*nf + [0.0]*np_); rhs_b.append(27.0)
    rows_A.append([0.0]*nf + [1.0]*np_); rhs_b.append(12.0)
    def add_m(fn, tgt):
        rows_A.append([w_arr[i]*fn(all_p[i]) for i in range(n_var)])
        rhs_b.append(float(tgt))
    tq1 = int(Fraction(1)*(12 - Fraction(12, 80))*den12)
    add_m(lambda pr: pr[0][0]**2, 816)
    add_m(lambda pr: pr[0][1], tq1)
    add_m(lambda pr: pr[1][0][0]**2 + pr[1][1][0]**2, 1632)
    add_m(lambda pr: pr[1][0][0] * pr[1][1][0], -144)
    add_m(lambda pr: pr[1][0][1] + pr[1][1][1], 2*tq1)
    add_m(lambda pr: pr[0][0] * (pr[1][0][0] + pr[1][1][0]), -288)
    add_m(lambda pr: pr[2][0]**2 + pr[2][1]**2, 792)
    add_m(lambda pr: pr[2][0] * pr[2][1], -36)
    add_m(lambda pr: pr[3]**2, 171)
    add_m(lambda pr: (pr[2][0] + pr[2][1]) * pr[3], -36)
    add_m(lambda pr: pr[0][0] * (pr[2][0] + pr[2][1]), -144)
    add_m(lambda pr: (pr[1][0][0] + pr[1][1][0]) * (pr[2][0] + pr[2][1]), -288)
    add_m(lambda pr: pr[0][0] * pr[3], -36)
    add_m(lambda pr: (pr[1][0][0] + pr[1][1][0]) * pr[3], -72)
    res = milp(c=np.zeros(n_var), integrality=np.ones(n_var), bounds=Bounds(0, 27),
               constraints=LinearConstraint(np.array(rows_A), np.array(rhs_b), np.array(rhs_b)))
    print(f"12-pair + 27-fixed (H_12) Split Stage-4 MILP: {'FEASIBLE!!' if res.success else 'INFEASIBLE!!'} ({time.time()-t0:.2f}s)")
    if res.success:
        print("  Fixed (sum=27):", [(int(round(res.x[i])), fixed12[i]) for i in range(nf) if res.x[i] > 0.5][:10])
        print("  Paired (sum=12):", [(int(round(res.x[nf+i])), paired12[i]) for i in range(np_) if res.x[nf+i] > 0.5][:10])
else:
    print("12-pair + 27-fixed: trivially INFEASIBLE (0 profiles)")
