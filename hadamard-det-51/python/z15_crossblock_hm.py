import math, time, random, json
import numpy as np
import sympy as sp
from sympy.functions.combinatorial.numbers import legendre_symbol
from fractions import Fraction

TARGET = 43.34108292115729
TWO100 = 1 << 100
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

# Exact Hasse-Minkowski for a Z_15 Gram matrix (3 orbits of 15 + K_6)!
# Use EXACT Q-orthogonal splitting of Z_15!
# Wait: for ANY Hermitian 3x3 matrix H over Q(zeta_d) (d in {3, 5, 15}),
# the trace form Tr_{K/Q}(x^* H x) on K^3 is Q-congruent to the orthogonal sum of 3 1D trace forms:
#   Tr_{K/Q}(delta_1 |z_1|^2) + Tr_{K/Q}(delta_2 |z_2|^2) + Tr_{K/Q}(delta_3 |z_3|^2)
# where delta_1, delta_2, delta_3 in K^+ (the maximal real subfield!) are the LDL^T diagonal entries of H!!
# EVEN SIMPLER: Since we only have a handful of beaters (say 5-30), let's compute exact HM using
# the exact Q-orthogonal basis of Z_15:
#   V_0 (dim 4): 3 orbit sums + K_6 sum (plus 5 copies of 48 from K_6^perp)
#   V_3 (dim 6): 3 copies of ker(1 + T^5 + T^10) inside Z_3-invariant vectors (dim 2 each -> 6x6 integer matrix!)
#   V_5 (dim 12): 3 copies of ker(1 + T^3 + T^6 + T^9 + T^12) inside Z_5-invariant vectors (dim 4 each -> 12x12 integer matrix!)
#   V_15 (dim 24): 3 copies of the 8D primitive part (24x24 integer matrix!)
# Wait: 4x4, 6x6, 12x12, 24x24! Even 24x24 has tiny integers? Let's check!
# Actually, let's build the exact integer basis matrices B_3 (15x2), B_5 (15x4), B_15 (15x8) ONCE!

def build_z15_q_basis():
    # In Q[x]/(x^15 - 1):
    # Phi_1(x) = x - 1 -> dim 1: all-ones vector (15x1)
    # Phi_3(x) = x^2 + x + 1 -> vectors invariant under shift by 3 (period 3) with sum 0:
    #   b0 = [1,-1,0, 1,-1,0, ...], b1 = [0,1,-1, 0,1,-1, ...] (2 vectors, orthogonal to Phi_1, Phi_5, Phi_15!)
    # Phi_5(x) = x^4+x^3+x^2+x+1 -> vectors invariant under shift by 5 (period 5) with sum 0:
    #   4 vectors: e_i - e_{i+1} repeated 3 times (i=0,1,2,3)
    # Phi_15(x): vectors with BOTH period-3 projections = 0 AND period-5 projections = 0!
    #   Explicitly: take (e_a - e_{a+3})? Better: tensor product of B_3 (3x2) and B_5 (5x4) via CRT (i mod 3, i mod 5)!
    #   Since Z_15 ~= Z_3 x Z_5, EVERY vector in Q^{15} is a sum of:
    #     1_3 x 1_5 (dim 1 -> V_0)
    #     B_3 x 1_5 (dim 2 -> V_3)
    #     1_3 x B_5 (dim 4 -> V_5)
    #     B_3 x B_5 (dim 8 -> V_15)
    #   AND these 4 subspaces are MUTUALLY ORTHOGONAL for EVERY Z_15-circulant matrix!!
    B3_small = [[1, -1, 0], [0, 1, -1]]
    B5_small = [[1, -1, 0, 0, 0], [0, 1, -1, 0, 0], [0, 0, 1, -1, 0], [0, 0, 0, 1, -1]]
    V3 = [[B3_small[a][i % 3] for i in range(15)] for a in range(2)]
    V5 = [[B5_small[b][i % 5] for i in range(15)] for b in range(4)]
    V15 = [[B3_small[a][i % 3] * B5_small[b][i % 5] for i in range(15)] for a in range(2) for b in range(4)]
    return np.array(V3, dtype=np.int64), np.array(V5, dtype=np.int64), np.array(V15, dtype=np.int64)

V3, V5, V15 = build_z15_q_basis()

def ldl_diag_ints(Q_int):
    m = len(Q_int)
    M = [[Fraction(int(x)) for x in row] for row in Q_int]
    diag = []
    active = list(range(m))
    for _ in range(m):
        best_i = min(active, key=lambda idx: (M[idx][idx].numerator * M[idx][idx].denominator).bit_length())
        active.remove(best_i)
        piv = M[best_i][best_i]
        if piv <= 0: return None
        diag.append(piv.numerator * piv.denominator)
        inv_p = Fraction(1, 1) / piv
        for r in active:
            if M[r][best_i] != 0:
                fac = M[r][best_i] * inv_p
                for c in active:
                    if c >= r:
                        M[r][c] -= fac * M[best_i][c]
                        M[c][r] = M[r][c]
    return diag

def build_full_G_z15(u_t, sv0, sv1, sv2, v01, v02, v12):
    # Build 45x45 orbit part G45 (integer)
    G45 = np.full((45, 45), -1, dtype=np.int64)
    np.fill_diagonal(G45, 51)
    for b, sv in enumerate([sv0, sv1, sv2]):
        for i in range(15):
            for s in range(1, 15):
                if sv[s] > 0.5:
                    G45[15*b + i, 15*b + (i + s) % 15] = 3
    for (a, b, vab) in [(0, 1, v01), (0, 2, v02), (1, 2, v12)]:
        for i in range(15):
            for s in range(15):
                if vab[s] > 0.5:
                    G45[15*a + i, 15*b + (i + s) % 15] = 3
                    G45[15*b + (i + s) % 15, 15*a + i] = 3
    return G45

def hm_check_z15(u_t, d00, d11, d22, d01, d02, d12, sv0, sv1, sv2, v01, v02, v12):
    G45 = build_full_G_z15(u_t, sv0, sv1, sv2, v01, v02, v12)
    # 1. K_6^perp: 5 copies of 48*j*(j+1) for j=1..5 (actually congruent to 5 copies of 48 and 1*6 = 6? Wait: use exact j*(j+1)!)
    diag_ints = [48 * j * (j + 1) for j in range(1, 6)]
    # 2. V_0 (4x4 integer Gram of [1_{orb0}, 1_{orb1}, 1_{orb2}, 1_{K6}]):
    u_vals = [-1 + 4*u for u in u_t]
    Q0 = [
        [15*(37 + 4*d00), 15*(-15 + 4*d01), 15*(-15 + 4*d02), 90*u_vals[0]],
        [15*(-15 + 4*d01), 15*(37 + 4*d11), 15*(-15 + 4*d12), 90*u_vals[1]],
        [15*(-15 + 4*d02), 15*(-15 + 4*d12), 15*(37 + 4*d22), 90*u_vals[2]],
        [90*u_vals[0], 90*u_vals[1], 90*u_vals[2], 6*66]
    ]
    d0 = ldl_diag_ints(Q0)
    if d0 is None: return False, "Q0_not_pd"
    diag_ints.extend(d0)
    # 3. V_3 (6x6), V_5 (12x12), V_15 (24x24):
    for V in (V3, V5, V15):
        dim = V.shape[0]
        # Block-diagonal basis I_3 x V (shape (3*dim, 45))
        B = np.zeros((3 * dim, 45), dtype=np.int64)
        for orb in range(3):
            B[orb*dim:(orb+1)*dim, orb*15:(orb+1)*15] = V
        Q = B @ G45 @ B.T
        dd = ldl_diag_ints(Q)
        if dd is None: return False, "Vk_not_pd"
        diag_ints.extend(dd)

    # Factor out squares & check Hasse invariant!
    # Note: for V_15 (24x24), check max bit length first!
    ints = []
    primes = {2}
    for val in diag_ints:
        facs = sp.factorint(val)
        sf = 1
        for p, e in facs.items():
            if e & 1:
                sf *= p
                primes.add(p)
        ints.append(sf)
    tot = 1
    for x in ints:
        g = math.gcd(tot, x)
        tot = (tot // g) * (x // g)
    if tot != 1:
        return False, f"not_sq({tot})"
    for p in sorted(primes):
        c = 1
        pref = 1
        for x in ints:
            if pref != 1:
                c *= hilbert_symbol(pref, x, p)
            g = math.gcd(pref, x)
            pref = (pref // g) * (x // g)
        if c == -1:
            return False, p
    return True, None

# --- Run expanded Z_15 search! ---
ks = np.arange(1, 8)[:, None]
ss = np.arange(15)[None, :]
E15 = np.exp(-2j * np.pi * ks * ss / 15.0)

sym_by_deg = {d: [] for d in range(0, 15, 2)}
for mask in range(128):
    vec = np.zeros(15)
    for b in range(7):
        if (mask >> b) & 1:
            vec[b + 1] = 1.0
            vec[14 - b] = 1.0
    d = int(vec.sum())
    diag_k = 52.0 + 4.0 * np.real(E15 @ vec)
    sc = float(np.sum(np.log10(diag_k))) if np.all(diag_k > 0) else -1e9
    sym_by_deg[d].append((vec, diag_k, sc))
for d in sym_by_deg:
    sym_by_deg[d].sort(key=lambda x: -x[2])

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
# Prioritize: ALL with at least one 0 or 15 in cross, PLUS top 250 overall!
seen = set()
test_list = []
for x in fisch_cands:
    key = (x[1], x[2], x[3])
    if any(c in (0, 15) for c in x[3]):
        if key not in seen: seen.add(key); test_list.append(x)
for x in fisch_cands[:300]:
    key = (x[1], x[2], x[3])
    if key not in seen: seen.add(key); test_list.append(x)

print(f"Scanning {len(test_list)} Z_15 cross-block Q_0 candidates...", flush=True)

def eval_3x3_score(d0k, d1k, d2k, c01k, c02k, c12k, base_q0):
    detk = (d0k * d1k * d2k
            - d0k * (c12k.real**2 + c12k.imag**2)
            - d1k * (c02k.real**2 + c02k.imag**2)
            - d2k * (c01k.real**2 + c01k.imag**2)
            + 2.0 * np.real(c01k * c12k * np.conj(c02k)))
    if np.any(detk <= 1e-6): return -1e9
    return base_q0 + float(np.sum(np.log10(detk)))

beaters = []
t0 = time.time()
random.seed(123)
for fub, u_t, (d00, d11, d22), (d01, d02, d12), d4 in test_list:
    base_q0 = 0.5 * (log10_48_5 + math.log10(d4))
    best_c_sc = -1e9
    best_c_cfg = None
    for trial in range(3):
        sv0, d0k, _ = sym_by_deg[d00][0]
        sv1, d1k, _ = sym_by_deg[d11][0]
        sv2, d2k, _ = sym_by_deg[d22][0]
        vecs = []
        for deg in (d01, d02, d12):
            v = np.zeros(15)
            if trial == 0: v[:deg] = 1.0
            elif trial == 1:
                for t in range(deg): v[(3 * t) % 15] = 1.0
                i = 0
                while v.sum() < deg:
                    if v[i] == 0: v[i] = 1.0
                    i += 1
            else:
                v[random.sample(range(15), deg)] = 1.0
            vecs.append(v)
        v01, v02, v12 = vecs
        c01, c02, c12 = 4.0 * (E15 @ v01), 4.0 * (E15 @ v02), 4.0 * (E15 @ v12)
        cur_sc = eval_3x3_score(d0k, d1k, d2k, c01, c02, c12, base_q0)
        for it in range(10):
            improved = False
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
                            cur_sc = ns; best_sw = (o, z, dc)
                if best_sw is not None:
                    o, z, dc = best_sw
                    vv[o] = 0.0; vv[z] = 1.0
                    if which == 0: c01 = c01 + dc
                    elif which == 1: c02 = c02 + dc
                    else: c12 = c12 + dc
                    improved = True
            for which, deg in enumerate([d00, d11, d22]):
                best_d = None
                for (sv, dk, _) in sym_by_deg[deg]:
                    if which == 0: ns = eval_3x3_score(dk, d1k, d2k, c01, c02, c12, base_q0)
                    elif which == 1: ns = eval_3x3_score(d0k, dk, d2k, c01, c02, c12, base_q0)
                    else: ns = eval_3x3_score(d0k, d1k, dk, c01, c02, c12, base_q0)
                    if ns > cur_sc + 1e-11:
                        cur_sc = ns; best_d = (sv, dk)
                if best_d is not None:
                    if which == 0: sv0, d0k = best_d
                    elif which == 1: sv1, d1k = best_d
                    else: sv2, d2k = best_d
                    improved = True
            if not improved: break
        if cur_sc > best_c_sc:
            best_c_sc = cur_sc
            best_c_cfg = (u_t, (d00, d11, d22), (d01, d02, d12), d4, sv0.copy(), sv1.copy(), sv2.copy(), v01.copy(), v02.copy(), v12.copy())
    if best_c_sc > TARGET:
        beaters.append((best_c_sc, best_c_cfg))

beaters.sort(key=lambda x: -x[0])
print(f"Found {len(beaters)} Z_15 cross-block beaters above #1 in {time.time()-t0:.2f}s! Checking exact HM...", flush=True)
hm_pass = []
for i, (sc, cfg) in enumerate(beaters):
    u_t, (d00, d11, d22), (d01, d02, d12), d4, sv0, sv1, sv2, v01, v02, v12 = cfg
    t1 = time.time()
    ok, fp = hm_check_z15(u_t, d00, d11, d22, d01, d02, d12, sv0, sv1, sv2, v01, v02, v12)
    print(f"  [{i:2d}] {sc:.12f} u={u_t} diag={(d00,d11,d22)} cross={(d01,d02,d12)} -> HM={'PASS!!' if ok else f'FAIL(p={fp})'} ({time.time()-t1:.2f}s)", flush=True)
    if ok:
        hm_pass.append({
            "score": sc, "u": list(u_t), "diag": [d00, d11, d22], "cross": [d01, d02, d12],
            "sv0": [int(x) for x in sv0], "sv1": [int(x) for x in sv1], "sv2": [int(x) for x in sv2],
            "v01": [int(x) for x in v01], "v02": [int(x) for x in v02], "v12": [int(x) for x in v12]
        })
print(f"\nTOTAL Z_15 CROSS-BLOCK HM-PASSING ABOVE #1: {len(hm_pass)} / {len(beaters)}", flush=True)
with open("/tmp/z15_crossblock_hm_pass.json", "w") as f:
    json.dump(hm_pass, f)
