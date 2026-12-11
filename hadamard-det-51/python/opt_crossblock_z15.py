import math, time, random
import numpy as np
import sympy as sp
from sympy.functions.combinatorial.numbers import legendre_symbol
from fractions import Fraction

TARGET = 43.34108292115729
P15 = 15

def is_square(n):
    if n <= 0: return False
    r = math.isqrt(n)
    return r * r == n

def det4_int(M):
    a, b, c, d = M[0]
    e, f, g, h = M[1]
    i, j, k, l = M[2]
    m, n, o, p = M[3]
    return (
        a * (f*(k*p - l*o) - g*(j*p - l*n) + h*(j*o - k*n))
      - b * (e*(k*p - l*o) - g*(i*p - l*m) + h*(i*o - k*m))
      + c * (e*(j*p - l*n) - f*(i*p - l*m) + h*(i*n - j*m))
      - d * (e*(j*o - k*n) - f*(i*o - k*m) + g*(i*n - j*m))
    )

def hilbert_symbol(a, b, p):
    if p == 2:
        va = 0
        while a % 2 == 0: a //= 2; va += 1
        vb = 0
        while b % 2 == 0: b //= 2; vb += 1
        ua, ub = a % 8, b % 8
        e = ((ua - 1) // 2) * ((ub - 1) // 2)
        if va & 1: e += (ub * ub - 1) // 8
        if vb & 1: e += (ua * ua - 1) // 8
        return -1 if (e & 1) else 1
    else:
        va = 0
        while a % p == 0: a //= p; va += 1
        vb = 0
        while b % p == 0: b //= p; vb += 1
        ua, ub = a % p, b % p
        res = 1
        if (va & 1) and (vb & 1) and (p % 4) == 3: res = -res
        if (va & 1) and legendre_symbol(ub, p) == -1: res = -res
        if (vb & 1) and legendre_symbol(ua, p) == -1: res = -res
        return res

# Precompute DFT basis for k = 1..7 on Z_15
ks = np.arange(1, 8)[:, None] # (7, 1)
ss = np.arange(15)[None, :]   # (1, 15)
E15 = np.exp(-2j * np.pi * ks * ss / 15.0) # (7, 15)

# All 128 symmetric shift sets on Z_15 \ {0}
sym_masks = []
sym_by_deg = {d: [] for d in range(0, 15, 2)}
for mask in range(128):
    vec = np.zeros(15)
    for b in range(7):
        if (mask >> b) & 1:
            vec[b + 1] = 1.0
            vec[14 - b] = 1.0
    d = int(vec.sum())
    diag_k = 52.0 + 4.0 * np.real(E15 @ vec) # (7,)
    sc = float(np.sum(np.log10(diag_k))) if np.all(diag_k > 0) else -1e9
    sym_by_deg[d].append((vec, diag_k, sc))
for d in sym_by_deg:
    sym_by_deg[d].sort(key=lambda x: -x[2])

# Precompute good cross-block shift sets of each cardinality d in 0..15:
# Notice that by Fischer, det(G_k) = d0*d1*d2 - d0*|c12|^2 - d1*|c02|^2 - d2*|c01|^2 + 2*Re(c01*c12*conj(c02))!
# So we want SMALL |c_ab(k)|^2 (i.e. near-difference-set / flat spectrum) OR positive triangle term 2*Re(c01*c12*conj(c02))!
# Let's precompute for each d in 0..15 the top 40 subsets of Z_15 (by smallest sum |c_k|^2 AND largest max |c_k|^2 + intervals + subgroups)!
from itertools import combinations
cross_by_deg = {d: [] for d in range(16)}
for d in range(16):
    # Canonicalize by fixing 0 in S if d > 0 (shifts just multiply c_k by phase e^{-2pi i k s/15}!)
    # Wait: relative phases matter for 2*Re(c01*c12*conj(c02)), so we'll optimize shifts separately!
    # First pick top 25 subsets containing 0 (for d>0) with diverse spectra:
    if d == 0:
        cross_by_deg[0] = [(np.zeros(15), np.zeros(7, dtype=complex))]
        continue
    if d == 15:
        v = np.ones(15)
        cross_by_deg[15] = [(v, 4.0 * (E15 @ v))]
        continue
    cands = []
    # Sample or enumerate subsets containing 0 of size d
    all_comb = list(combinations(range(1, 15), d - 1))
    if len(all_comb) > 800:
        random.seed(42 + d)
        sample = random.sample(all_comb, 600)
        # Also include intervals and arithmetic progressions!
        sample.append(tuple(range(1, d)))
        for step in (2, 3, 4, 5):
            st = sorted({(step * i) % 15 for i in range(d)} - {0})
            if len(st) == d - 1: sample.append(tuple(st))
    else:
        sample = all_comb
    for comb in sample:
        v = np.zeros(15)
        v[0] = 1.0
        for x in comb: v[x] = 1.0
        ck = 4.0 * (E15 @ v)
        l2 = float(np.sum(np.abs(ck)**2))
        l4 = float(np.sum(np.abs(ck)**4))
        cands.append((l2, l4, v, ck))
    # Sort by l4 (smallest variance of |c_k|^2) and also keep largest l4 (clique-like / triangle-rich!)
    cands.sort(key=lambda x: x[1])
    picked = cands[:12] + cands[-12:]
    cross_by_deg[d] = [(x[2], x[3]) for x in picked]

# Now generate all Z_15 K_6 exact-square Q_0 candidates passing Fischer bound
log10_48_5 = 5 * math.log10(48)
degs_even = [0, 2, 4, 6, 8, 10, 12, 14]
fisch_cands = []
for u_tuple in [(0,0,0), (1,0,0), (1,1,0), (1,1,1)]:
    u_vals = [-1 + 4*u for u in u_tuple]
    for d00 in degs_even:
        s0 = sym_by_deg[d00][0][2]
        for d11 in degs_even:
            s1 = sym_by_deg[d11][0][2]
            for d22 in degs_even:
                if u_tuple in ((0,0,0), (1,1,1)) and not (d00 <= d11 <= d22): continue
                if u_tuple == (1,0,0) and not (d11 <= d22): continue
                if u_tuple == (1,1,0) and not (d00 <= d11): continue
                s2 = sym_by_deg[d22][0][2]
                a00, a11, a22 = 37 + 4*d00, 37 + 4*d11, 37 + 4*d22
                for d01 in range(16):
                    a01 = -15 + 4*d01
                    for d02 in range(16):
                        a02 = -15 + 4*d02
                        for d12 in range(16):
                            a12 = -15 + 4*d12
                            M4 = [
                                [a00, a01, a02, 90*u_vals[0]],
                                [a01, a11, a12, 90*u_vals[1]],
                                [a02, a12, a22, 90*u_vals[2]],
                                [u_vals[0], u_vals[1], u_vals[2], 66]
                            ]
                            d4 = det4_int(M4)
                            if d4 <= 0 or not is_square(3 * d4): continue
                            fisch_ub = 0.5 * (log10_48_5 + math.log10(d4)) + s0 + s1 + s2
                            if fisch_ub <= TARGET: continue
                            if a00 * a11 - a01 * a01 <= 0: continue
                            det3 = a00*(a11*a22 - a12*a12) - a01*(a01*a22 - a12*a02) + a02*(a01*a12 - a11*a02)
                            if det3 <= 0: continue
                            fisch_cands.append((fisch_ub, u_tuple, (d00, d11, d22), (d01, d02, d12), d4))

fisch_cands.sort(reverse=True)
print(f"Total Z_15 K_6 Fischer survivors: {len(fisch_cands)}", flush=True)

# For each of the top 150 candidates (plus ALL with cross having 0 or 15!), optimize actual shift sets (S00, S11, S22, S01, S02, S12)
# using fast coordinate ascent over the 6 shift sets!
def eval_3x3_score(d0k, d1k, d2k, c01k, c02k, c12k, base_q0):
    # det of 3x3 Hermitian at each k=1..7:
    # det = d0*d1*d2 - d0*|c12|^2 - d1*|c02|^2 - d2*|c01|^2 + 2*Re(c01 * c12 * conj(c02))
    detk = (d0k * d1k * d2k
            - d0k * (c12k.real**2 + c12k.imag**2)
            - d1k * (c02k.real**2 + c02k.imag**2)
            - d2k * (c01k.real**2 + c01k.imag**2)
            + 2.0 * np.real(c01k * c12k * np.conj(c02k)))
    if np.any(detk <= 1e-6):
        return -1e9
    return base_q0 + float(np.sum(np.log10(detk)))

# Also check: how many fisch_cands have cross=(0,0,0) or any 0/15?
zero_cross = [x for x in fisch_cands if x[3] == (0,0,0)]
print(f"  Of which cross=(0,0,0): {len(zero_cross)}")
for x in zero_cross[:10]:
    print("   ", x)

# Optimize top 120 candidates via coordinate ascent over 6 shift sets (including cyclic shifts of c01, c02, c12!)
best_overall = (0.0, None)
beaters = []
t1 = time.time()

# Precompute phase multipliers for shifting a cross-block by r in 0..14
phases = E15 # phases[:, r] = e^{-2pi i k r / 15}

test_list = fisch_cands[:120] + [x for x in fisch_cands[120:] if sum(1 for c in x[3] if c in (0, 15)) >= 2][:50]

for idx_c, (fub, u_t, (d00, d11, d22), (d01, d02, d12), d4) in enumerate(test_list):
    base_q0 = 0.5 * (log10_48_5 + math.log10(d4))
    # Try best diagonal choices + optimize cross blocks via bit-swap SA/greedy!
    best_c_sc = -1e9
    best_c_cfg = None
    # Pick top 2 diagonal shift sets for each d_aa
    D0_list = sym_by_deg[d00][:3]
    D1_list = sym_by_deg[d11][:3]
    D2_list = sym_by_deg[d22][:3]
    # Start with best diagonals and greedy-optimize cross-block bit vectors v01, v02, v12!
    d0k = D0_list[0][1]
    d1k = D1_list[0][1]
    d2k = D2_list[0][1]
    for trial in range(4):
        # Init v01, v02, v12: trial 0 = intervals, trial 1 = subgroup/strided, trial 2,3 = random
        vecs = []
        for deg in (d01, d02, d12):
            v = np.zeros(15)
            if trial == 0:
                v[:deg] = 1.0
            elif trial == 1:
                for t in range(deg): v[(3 * t) % 15] = 1.0
                # if collision, fill
                i = 0
                while v.sum() < deg:
                    if v[i] == 0: v[i] = 1.0
                    i += 1
            else:
                idxs = random.sample(range(15), deg)
                v[idxs] = 1.0
            vecs.append(v)
        v01, v02, v12 = vecs
        c01 = 4.0 * (E15 @ v01)
        c02 = 4.0 * (E15 @ v02)
        c12 = 4.0 * (E15 @ v12)
        # Also allow swapping diagonal shift sets from sym_by_deg!
        cur_sc = eval_3x3_score(d0k, d1k, d2k, c01, c02, c12, base_q0)
        # Coordinate ascent: 1-swap in v01, v02, v12 + best choice in sym_by_deg for d0, d1, d2
        for it in range(12):
            improved = False
            # Optimize v01, v02, v12 by swapping a 1 with a 0
            for which in range(3):
                vv = [v01, v02, v12][which]
                ones = np.where(vv == 1)[0]
                zeros = np.where(vv == 0)[0]
                if len(ones) == 0 or len(zeros) == 0: continue
                best_sw = None
                for o in ones:
                    for z in zeros:
                        dc = 4.0 * (E15[:, z] - E15[:, o])
                        if which == 0: ns = eval_3x3_score(d0k, d1k, d2k, c01 + dc, c02, c12, base_q0)
                        elif which == 1: ns = eval_3x3_score(d0k, d1k, d2k, c01, c02 + dc, c12, base_q0)
                        else: ns = eval_3x3_score(d0k, d1k, d2k, c01, c02, c12 + dc, base_q0)
                        if ns > cur_sc + 1e-11:
                            cur_sc = ns
                            best_sw = (o, z, dc)
                if best_sw is not None:
                    o, z, dc = best_sw
                    vv[o] = 0.0; vv[z] = 1.0
                    if which == 0: c01 = c01 + dc
                    elif which == 1: c02 = c02 + dc
                    else: c12 = c12 + dc
                    improved = True
            # Optimize d0k, d1k, d2k over ALL sym_by_deg[d_aa] (<= 35 choices!)
            for which, (deg, cur_d) in enumerate([(d00, d0k), (d11, d1k), (d22, d2k)]):
                best_d = None
                for (sv, dk, _) in sym_by_deg[deg]:
                    if which == 0: ns = eval_3x3_score(dk, d1k, d2k, c01, c02, c12, base_q0)
                    elif which == 1: ns = eval_3x3_score(d0k, dk, d2k, c01, c02, c12, base_q0)
                    else: ns = eval_3x3_score(d0k, d1k, dk, c01, c02, c12, base_q0)
                    if ns > cur_sc + 1e-11:
                        cur_sc = ns
                        best_d = dk
                if best_d is not None:
                    if which == 0: d0k = best_d
                    elif which == 1: d1k = best_d
                    else: d2k = best_d
                    improved = True
            if not improved: break
        if cur_sc > best_c_sc:
            best_c_sc = cur_sc
            best_c_cfg = (u_t, (d00, d11, d22), (d01, d02, d12), d4, v01.copy(), v02.copy(), v12.copy())
    if best_c_sc > best_overall[0]:
        best_overall = (best_c_sc, best_c_cfg)
    if best_c_sc > TARGET:
        beaters.append((best_c_sc, best_c_cfg))
        print(f"  !!! BEATS #1 !!! score={best_c_sc:.12f} u={u_t} diag={(d00,d11,d22)} cross={(d01,d02,d12)} d4={d4}", flush=True)

print(f"\nDone optimizing {len(test_list)} Z_15 cross-block Grams in {time.time()-t1:.2f}s!", flush=True)
print(f"Best actual Z_15 cross-block score: {best_overall[0]:.12f}", flush=True)
if best_overall[1]:
    print("  Best cfg:", best_overall[1][:4])
print(f"Total beating #1 ({TARGET}): {len(beaters)}", flush=True)
