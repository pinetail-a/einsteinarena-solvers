import math, time, random, json
import numpy as np
import sympy as sp
from sympy.functions.combinatorial.numbers import legendre_symbol
from fractions import Fraction

TARGET = 43.34108292115729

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

def det3_int(a00, a01, a02, a11, a12, a22):
    return a00*(a11*a22 - a12*a12) - a01*(a01*a22 - a12*a02) + a02*(a01*a12 - a11*a02)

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

V4_16 = np.array([[1 if i%4==0 else (-1 if i%4==2 else 0) for i in range(16)],
                  [1 if i%4==1 else (-1 if i%4==3 else 0) for i in range(16)]], dtype=np.int64)
V8_16 = np.array([[1 if i%8==a else (-1 if i%8==a+4 else 0) for i in range(16)] for a in range(4)], dtype=np.int64)
V16_16 = np.array([[1 if i==a else (-1 if i==a+8 else 0) for i in range(16)] for a in range(8)], dtype=np.int64)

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

def hm_check_z16(u_t, d00, d11, d22, d01, d02, d12, sv0, sv1, sv2, v01, v02, v12):
    G48 = np.full((48, 48), -1, dtype=np.int64)
    np.fill_diagonal(G48, 51)
    for b, sv in enumerate([sv0, sv1, sv2]):
        for i in range(16):
            for s in range(1, 16):
                if sv[s] > 0.5:
                    G48[16*b + i, 16*b + (i + s) % 16] = 3
    for (a, b, vab) in [(0, 1, v01), (0, 2, v02), (1, 2, v12)]:
        for i in range(16):
            for s in range(16):
                if vab[s] > 0.5:
                    G48[16*a + i, 16*b + (i + s) % 16] = 3
                    G48[16*b + (i + s) % 16, 16*a + i] = 3
    diag_ints = [48 * 2, 48 * 6]
    u_vals = [-1 + 4*u for u in u_t]
    Q0 = [
        [16*(36 + 4*d00), 16*(-16 + 4*d01), 16*(-16 + 4*d02), 48*u_vals[0]],
        [16*(-16 + 4*d01), 16*(36 + 4*d11), 16*(-16 + 4*d12), 48*u_vals[1]],
        [16*(-16 + 4*d02), 16*(-16 + 4*d12), 16*(36 + 4*d22), 48*u_vals[2]],
        [48*u_vals[0], 48*u_vals[1], 48*u_vals[2], 3*57]
    ]
    d0 = ldl_diag_ints(Q0)
    if d0 is None: return False, "Q0_not_pd"
    diag_ints.extend(d0)
    alt = np.array([1 if i % 2 == 0 else -1 for i in range(16)], dtype=np.int64)
    Balt = np.zeros((3, 48), dtype=np.int64)
    for orb in range(3): Balt[orb, orb*16:(orb+1)*16] = alt
    Qalt = Balt @ G48 @ Balt.T
    da = ldl_diag_ints(Qalt)
    if da is None: return False, "Qalt_not_pd"
    diag_ints.extend(da)
    for V in (V4_16, V8_16, V16_16):
        dim = V.shape[0]
        B = np.zeros((3 * dim, 48), dtype=np.int64)
        for orb in range(3): B[orb*dim:(orb+1)*dim, orb*16:(orb+1)*16] = V
        Q = B @ G48 @ B.T
        dd = ldl_diag_ints(Q)
        if dd is None: return False, "Vk_not_pd"
        diag_ints.extend(dd)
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

ks = np.arange(1, 8)[:, None]
ss = np.arange(16)[None, :]
E16 = np.exp(-2j * np.pi * ks * ss / 16.0)
alt16 = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(16)])

# Group symmetric Z_16 shift sets by (deg, g8_diag)
sym16_by_deg_g8 = {}
sym16_best_sc = {}
for mask in range(256):
    vec = np.zeros(16)
    for b in range(7):
        if (mask >> b) & 1:
            vec[b + 1] = 1.0
            vec[15 - b] = 1.0
    if (mask >> 7) & 1:
        vec[8] = 1.0
    d = int(vec.sum())
    g8_diag = int(round(52 + 4 * np.dot(alt16, vec)))
    diag_k = 52.0 + 4.0 * np.real(E16 @ vec)
    if g8_diag > 0 and np.all(diag_k > 0):
        sc_k = float(np.sum(np.log10(diag_k)))
        sc_tot = sc_k + 0.5 * math.log10(g8_diag)
        sym16_by_deg_g8.setdefault((d, g8_diag), []).append((vec, diag_k, sc_k))
        if d not in sym16_best_sc or sc_tot > sym16_best_sc[d]:
            sym16_best_sc[d] = sc_tot

for key in sym16_by_deg_g8:
    sym16_by_deg_g8[key].sort(key=lambda x: -x[2])

sym16_g8_vals = {d: sorted({g8 for (dd, g8) in sym16_by_deg_g8 if dd == d}) for d in range(16)}

def sqfree_part(n):
    facs = sp.factorint(n)
    sf = 1
    for p, e in facs.items():
        if e & 1: sf *= p
    return sf

def eval_k16(d0k, d1k, d2k, c01k, c02k, c12k):
    detk = (d0k * d1k * d2k
            - d0k * (c12k.real**2 + c12k.imag**2)
            - d1k * (c02k.real**2 + c02k.imag**2)
            - d2k * (c01k.real**2 + c01k.imag**2)
            + 2.0 * np.real(c01k * c12k * np.conj(c02k)))
    if np.any(detk <= 1e-6): return -1e9
    return float(np.sum(np.log10(detk)))

# Explicit G_8-matched cross-block scan on sparse cross-blocks:
# Regime A: cross = (c, 0, 0) for ALL u_t in {(0,0,0), (1,0,0), (1,1,0), (1,1,1)}, ALL diag=(d00,d11,d22), c in {0..16}
# Regime B: cross = (c1, c2, 0) for u_t in {(0,0,0), (1,0,0)}, c1,c2 in {1..8}
# Regime C: symmetric diag=(d,d,d), cross=(c,c,c) for ALL u_t, d in {0..15}, c in {0..16}
t0 = time.time()
log10_48_2 = 2 * math.log10(48)

def parity_vals(deg):
    # Possible values of g8_ab = 4*(2*e - deg) for e in [max(0, deg-8), min(8, deg)]
    lo = max(0, deg - 8)
    hi = min(8, deg)
    return [(e, 4 * (2 * e - deg)) for e in range(lo, hi + 1)]

# Collect all exact (u_t, diag, cross, d4, g8_tuple, dg8, fub_exact_g8) where d4*dg8 is a PERFECT SQUARE and fub_exact_g8 > TARGET!
exact_sq_cands = []

def check_tuple(u_t, d00, d11, d22, d01, d02, d12):
    u_vals = [-1 + 4*u for u in u_t]
    a00, a11, a22 = 36 + 4*d00, 36 + 4*d11, 36 + 4*d22
    a01, a02, a12 = -16 + 4*d01, -16 + 4*d02, -16 + 4*d12
    M4 = [
        [a00, a01, a02, 48*u_vals[0]],
        [a01, a11, a12, 48*u_vals[1]],
        [a02, a12, a22, 48*u_vals[2]],
        [u_vals[0], u_vals[1], u_vals[2], 57]
    ]
    d4 = det4_int(M4)
    if d4 <= 0: return
    # Quick Fischer filter
    if 0.5 * (log10_48_2 + math.log10(d4)) + sym16_best_sc[d00] + sym16_best_sc[d11] + sym16_best_sc[d22] <= TARGET:
        return
    if det3_int(a00, a01, a02, a11, a12, a22) <= 0: return
    base_q0 = 0.5 * (log10_48_2 + math.log10(d4))
    p01 = parity_vals(d01)
    p02 = parity_vals(d02)
    p12 = parity_vals(d12)
    for g0 in sym16_g8_vals[d00]:
        sk0 = sym16_by_deg_g8[(d00, g0)][0][2]
        for g1 in sym16_g8_vals[d11]:
            sk1 = sym16_by_deg_g8[(d11, g1)][0][2]
            for g2 in sym16_g8_vals[d22]:
                sk2 = sym16_by_deg_g8[(d22, g2)][0][2]
                # Quick bound with max dg8 <= g0*g1*g2
                if base_q0 + 0.5 * math.log10(g0 * g1 * g2) + sk0 + sk1 + sk2 <= TARGET:
                    continue
                for (e01, g01) in p01:
                    if g0 * g1 - g01 * g01 <= 0: continue
                    for (e02, g02) in p02:
                        for (e12, g12) in p12:
                            dg8 = det3_int(g0, g01, g02, g1, g12, g2)
                            if dg8 <= 0: continue
                            fub_g8 = base_q0 + 0.5 * math.log10(dg8) + sk0 + sk1 + sk2
                            if fub_g8 <= TARGET: continue
                            if is_square(d4 * dg8):
                                exact_sq_cands.append((fub_g8, u_t, (d00,d11,d22), (d01,d02,d12), d4, dg8, (g0,g1,g2), (e01,e02,e12)))

# Regime A: cross = (c, 0, 0) (exact exhaustive over all u_t, all diag, all c in 0..16!)
for u_t in [(0,0,0), (1,0,0), (0,0,1), (1,1,0), (1,0,1), (1,1,1)]:
    for d00 in range(16):
        if d00 not in sym16_best_sc: continue
        for d11 in range(16):
            if d11 not in sym16_best_sc: continue
            for d22 in range(16):
                if d22 not in sym16_best_sc: continue
                if 5.8 + sym16_best_sc[d00] + sym16_best_sc[d11] + sym16_best_sc[d22] <= TARGET: continue
                for c in range(0, 17):
                    check_tuple(u_t, d00, d11, d22, c, 0, 0)

# Regime C: symmetric diag=(d,d,d), cross=(c,c,c)
for u_t in [(0,0,0), (1,0,0), (1,1,0), (1,1,1)]:
    for d in range(16):
        if d not in sym16_best_sc: continue
        for c in range(1, 17):
            check_tuple(u_t, d, d, d, c, c, c)

exact_sq_cands.sort(reverse=True)
print(f"Z_16 G_8-matched (Regimes A+C): Found {len(exact_sq_cands)} EXACT-SQUARE Fischer survivors in {time.time()-t0:.2f}s!", flush=True)
if exact_sq_cands:
    print(f"  Top fub_g8 = {exact_sq_cands[0][0]:.6f} (u={exact_sq_cands[0][1]}, diag={exact_sq_cands[0][2]}, cross={exact_sq_cands[0][3]})", flush=True)

# Now optimize shifts PRESERVING EXACT PARITY (e01, e02, e12) and (g0, g1, g2) for top 400!
even_idx = [0, 2, 4, 6, 8, 10, 12, 14]
odd_idx  = [1, 3, 5, 7, 9, 11, 13, 15]

def make_parity_vec(deg, e_cnt, rng):
    o_cnt = deg - e_cnt
    v = np.zeros(16)
    if e_cnt > 0:
        for idx in rng.sample(even_idx, e_cnt): v[idx] = 1.0
    if o_cnt > 0:
        for idx in rng.sample(odd_idx, o_cnt): v[idx] = 1.0
    return v

rng = random.Random(789)
beaters = []
t1 = time.time()
seen_keys = set()
for cand in exact_sq_cands[:600]:
    fub_g8, u_t, (d00,d11,d22), (d01,d02,d12), d4, dg8, (g0,g1,g2), (e01,e02,e12) = cand
    dedup = (u_t, (d00,d11,d22), (d01,d02,d12), (g0,g1,g2), (e01,e02,e12))
    if dedup in seen_keys: continue
    seen_keys.add(dedup)
    base = 0.5 * (log10_48_2 + math.log10(d4) + math.log10(dg8))
    L0 = sym16_by_deg_g8[(d00, g0)]
    L1 = sym16_by_deg_g8[(d11, g1)]
    L2 = sym16_by_deg_g8[(d22, g2)]
    sv0, d0k, _ = L0[0]
    sv1, d1k, _ = L1[0]
    sv2, d2k, _ = L2[0]
    best_sc = -1e9
    best_cfg = None
    for trial in range(4):
        v01 = make_parity_vec(d01, e01, rng)
        v02 = make_parity_vec(d02, e02, rng)
        v12 = make_parity_vec(d12, e12, rng)
        c01, c02, c12 = 4.0 * (E16 @ v01), 4.0 * (E16 @ v02), 4.0 * (E16 @ v12)
        cur_k = eval_k16(d0k, d1k, d2k, c01, c02, c12)
        for it in range(10):
            improved = False
            for which in range(3):
                vv = [v01, v02, v12][which]
                for pool in (even_idx, odd_idx):
                    ones = [idx for idx in pool if vv[idx] > 0.5]
                    zeros = [idx for idx in pool if vv[idx] < 0.5]
                    if not ones or not zeros: continue
                    best_sw = None
                    for o in ones:
                        for z in zeros:
                            dc = 4.0 * (E16[:, z] - E16[:, o])
                            if which == 0: nk = eval_k16(d0k, d1k, d2k, c01+dc, c02, c12)
                            elif which == 1: nk = eval_k16(d0k, d1k, d2k, c01, c02+dc, c12)
                            else: nk = eval_k16(d0k, d1k, d2k, c01, c02, c12+dc)
                            if nk > cur_k + 1e-11:
                                cur_k = nk; best_sw = (o, z, dc)
                    if best_sw is not None:
                        o, z, dc = best_sw
                        vv[o] = 0.0; vv[z] = 1.0
                        if which == 0: c01 = c01 + dc
                        elif which == 1: c02 = c02 + dc
                        else: c12 = c12 + dc
                        improved = True
            for which, L in enumerate([L0, L1, L2]):
                best_d = None
                for (sv, dk, _) in L[:10]:
                    if which == 0: nk = eval_k16(dk, d1k, d2k, c01, c02, c12)
                    elif which == 1: nk = eval_k16(d0k, dk, d2k, c01, c02, c12)
                    else: nk = eval_k16(d0k, d1k, dk, c01, c02, c12)
                    if nk > cur_k + 1e-11:
                        cur_k = nk; best_d = (sv, dk)
                if best_d is not None:
                    if which == 0: sv0, d0k = best_d
                    elif which == 1: sv1, d1k = best_d
                    else: sv2, d2k = best_d
                    improved = True
            if not improved: break
        tot_sc = base + cur_k
        if tot_sc > best_sc:
            best_sc = tot_sc
            best_cfg = (u_t, (d00,d11,d22), (d01,d02,d12), d4, dg8, sv0.copy(), sv1.copy(), sv2.copy(), v01.copy(), v02.copy(), v12.copy())
    if best_sc > TARGET:
        beaters.append((best_sc, best_cfg))

beaters.sort(key=lambda x: -x[0])
print(f"Found {len(beaters)} EXACT-SQUARE Z_16 cross-block beaters above #1 in {time.time()-t1:.2f}s! Checking exact HM...", flush=True)
hm_pass = []
for i, (sc, cfg) in enumerate(beaters):
    u_t, (d00,d11,d22), (d01,d02,d12), d4, dg8, sv0, sv1, sv2, v01, v02, v12 = cfg
    ok, fp = hm_check_z16(u_t, d00, d11, d22, d01, d02, d12, sv0, sv1, sv2, v01, v02, v12)
    print(f"  [{i:2d}] {sc:.12f} u={u_t} diag={(d00,d11,d22)} cross={(d01,d02,d12)} -> HM={'PASS!!' if ok else f'FAIL(p={fp})'}", flush=True)
    if ok:
        hm_pass.append({
            "score": sc, "u": list(u_t), "diag": [d00,d11,d22], "cross": [d01,d02,d12],
            "sv0": [int(x) for x in sv0], "sv1": [int(x) for x in sv1], "sv2": [int(x) for x in sv2],
            "v01": [int(x) for x in v01], "v02": [int(x) for x in v02], "v12": [int(x) for x in v12]
        })
print(f"\nTOTAL Z_16 G_8-MATCHED HM-PASSING ABOVE #1: {len(hm_pass)} / {len(beaters)}", flush=True)
with open("/tmp/z16_g8_hm_pass.json", "w") as f:
    json.dump(hm_pass, f)
