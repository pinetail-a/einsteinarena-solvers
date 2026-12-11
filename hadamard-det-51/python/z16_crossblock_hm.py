import math, time, random, json
import numpy as np
import sympy as sp
from sympy.functions.combinatorial.numbers import legendre_symbol
from fractions import Fraction

TARGET = 43.34108292115729
P16 = 16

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

# Exact Q-orthogonal basis for Z_16:
# x^16 - 1 = (x-1)(x+1)(x^2+1)(x^4+1)(x^8+1)
# V_0 (dim 1): all-1
# V_8 (dim 1): alternating (+1,-1,+1,-1,...)
# V_4 (dim 2): period-4 with T^2 = -1: [1,0,-1,0, ...] and [0,1,0,-1, ...]
# V_8_prim (dim 4): period-8 with T^4 = -1: e_i - e_{i+4} repeated twice (i=0..3)
# V_16_prim (dim 8): T^8 = -1: e_i - e_{i+8} (i=0..7)
# ALL 5 subspaces are MUTUALLY ORTHOGONAL for EVERY Z_16-circulant matrix!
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
    # Build 48x48 orbit Gram G48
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
    # 1. K_3^perp: j=1,2 -> 48*1*2, 48*2*3
    diag_ints = [48 * 2, 48 * 6]
    # 2. V_0 (4x4: [1_orb0, 1_orb1, 1_orb2, 1_K3])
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
    # 3. V_8 (3x3: alternating vector on each orbit)
    alt = np.array([1 if i % 2 == 0 else -1 for i in range(16)], dtype=np.int64)
    Balt = np.zeros((3, 48), dtype=np.int64)
    for orb in range(3): Balt[orb, orb*16:(orb+1)*16] = alt
    Qalt = Balt @ G48 @ Balt.T
    da = ldl_diag_ints(Qalt)
    if da is None: return False, "Qalt_not_pd"
    diag_ints.extend(da)
    # 4. V4 (6x6), V8_prim (12x12), V16_prim (24x24)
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

# Precompute all 256 symmetric shift sets on Z_16 \ {0}:
# pairs (1,15)..(7,9) + {8}
ks = np.arange(1, 8)[:, None]
ss = np.arange(16)[None, :]
E16 = np.exp(-2j * np.pi * ks * ss / 16.0) # (7, 16)
alt16 = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(16)])

sym16_by_deg = {d: [] for d in range(16)}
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
    diag_k = 52.0 + 4.0 * np.real(E16 @ vec) # (7,)
    if g8_diag > 0 and np.all(diag_k > 0):
        sc_nz = float(np.sum(np.log10(diag_k))) + 0.5 * math.log10(g8_diag)
        sym16_by_deg[d].append((vec, g8_diag, diag_k, sc_nz))

for d in sym16_by_deg:
    sym16_by_deg[d].sort(key=lambda x: -x[3])

# For Z_16 K_3:
# det(Q_0_full) = 48^2 * det(M4_int) where M4_int has:
#   a_ii = 36 + 4*d_ii, a_ij = -16 + 4*d_ij, [3,3] = 57, [a,3] = 48*u_a, [3,a] = u_a
# Note: 48^2 is already a square!
# So det(G) is a square iff det(M4_int) * det(G_8) is a square!
# For fixed (u_t, d00, d11, d22, d01, d02, d12):
# First filter by Fischer upper bound:
#   0.5*log10(48^2 * det4) + sum_{a} best_sc_nz(d_aa) > TARGET!
# Wait: since d_aa can take 16 values, let's check u_t in {(0,0,0), (1,0,0), (1,1,0), (1,1,1)}
# AND restrict to cases where det(M4_int) * det(G_8) is a square!
# Notice G_8 only depends on the parity balance b_ab = e_ab - o_ab!
# For diagonal a: e_aa in {0..7}, o_aa in {0..8} with e_aa + o_aa = d_aa, and e_aa - o_aa = 2*e_aa - d_aa!
# Even faster: first collect all (u_t, diag, cross, d4) with Fischer UB > TARGET,
# then for each, check which parity balances (b00, b11, b22, b01, b02, b12) make d4 * det(G_8) a square!

t0 = time.time()
log10_48_2 = 2 * math.log10(48)
# Focus on cross with at least one 0 or 16 OR symmetric diag=(d,d,d) (fast, clean, covers highest-det regime!)
# Actually, let's check ALL diag=(d00<=d11<=d22) with u=(0,0,0) and cross in {0..8} first!
# Wait: 816 * 17^3 = 4M would take ~15s in Python; let's check symmetric/near-symmetric AND sparse cross (cross <= 6 or 16)!
fisch_16 = []
for u_tuple in [(0,0,0), (1,0,0)]:
    u_vals = [-1 + 4*u for u in u_tuple]
    for d00 in range(0, 16):
        if not sym16_by_deg[d00]: continue
        s0 = sym16_by_deg[d00][0][3]
        for d11 in range(d00 if u_tuple==(0,0,0) else 0, 16):
            if not sym16_by_deg[d11]: continue
            s1 = sym16_by_deg[d11][0][3]
            for d22 in range(d11, 16):
                if not sym16_by_deg[d22]: continue
                s2 = sym16_by_deg[d22][0][3]
                # Quick bound: max possible d4 is roughly 57 * 100^3 ~ 5.7e7 -> 0.5*(3.36 + 7.8) = 5.6
                if 5.8 + s0 + s1 + s2 <= TARGET: continue
                a00, a11, a22 = 36 + 4*d00, 36 + 4*d11, 36 + 4*d22
                for d01 in range(0, 9):
                    a01 = -16 + 4*d01
                    if a00 * a11 - a01 * a01 <= 0: continue
                    for d02 in range(0, 9):
                        a02 = -16 + 4*d02
                        for d12 in range(0, 9):
                            a12 = -16 + 4*d12
                            M4 = [
                                [a00, a01, a02, 48*u_vals[0]],
                                [a01, a11, a12, 48*u_vals[1]],
                                [a02, a12, a22, 48*u_vals[2]],
                                [u_vals[0], u_vals[1], u_vals[2], 57]
                            ]
                            d4 = det4_int(M4)
                            if d4 <= 0: continue
                            fub = 0.5 * (log10_48_2 + math.log10(d4)) + s0 + s1 + s2
                            if fub <= TARGET: continue
                            if det3_int(a00, a01, a02, a11, a12, a22) <= 0: continue
                            fisch_16.append((fub, u_tuple, (d00, d11, d22), (d01, d02, d12), d4))

fisch_16.sort(reverse=True)
print(f"Z_16 K_3: Found {len(fisch_16)} Fischer-passing Q_0 tuples in {time.time()-t0:.2f}s (top fub={fisch_16[0][0] if fisch_16 else 0:.6f})", flush=True)

# Now for top 300 fisch_16 (plus all with cross=(0,0,0) or two 0s), optimize actual shift sets AND require d4*det(G_8) = square!
def eval_z16(d0k, d1k, d2k, g8_0, g8_1, g8_2, c01k, c02k, c12k, g8_01, g8_02, g8_12, base_q0):
    dg8 = det3_int(g8_0, g8_01, g8_02, g8_1, g8_12, g8_2)
    if dg8 <= 0: return -1e9, 0
    detk = (d0k * d1k * d2k
            - d0k * (c12k.real**2 + c12k.imag**2)
            - d1k * (c02k.real**2 + c02k.imag**2)
            - d2k * (c01k.real**2 + c01k.imag**2)
            + 2.0 * np.real(c01k * c12k * np.conj(c02k)))
    if np.any(detk <= 1e-6): return -1e9, 0
    return base_q0 + 0.5 * math.log10(dg8) + float(np.sum(np.log10(detk))), dg8

# Compute squarefree part of d4 for fast matching!
def sqfree_part(n):
    facs = sp.factorint(n)
    sf = 1
    for p, e in facs.items():
        if e & 1: sf *= p
    return sf

# Check exact-square hits by: for top 500 fisch_16, optimize shift sets freely, AND check if any exact-square G_8 achieves > TARGET!
beaters_16 = []
t1 = time.time()
random.seed(456)
# Prioritize those with d4 squarefree part <= 200 (much more likely to match det(G_8)!) + top 200 overall
cand_subset = []
for x in fisch_16[:1500]:
    sf = sqfree_part(x[4])
    if sf <= 500 or len(cand_subset) < 120:
        cand_subset.append((sf, x))
cand_subset = cand_subset[:400]
print(f"Testing {len(cand_subset)} prioritized Z_16 candidates...", flush=True)

for sf_d4, (fub, u_t, (d00, d11, d22), (d01, d02, d12), d4) in cand_subset:
    base_q0 = 0.5 * (log10_48_2 + math.log10(d4))
    # First check if unconstrained optimization even beats TARGET!
    sv0, g8_0, d0k, _ = sym16_by_deg[d00][0]
    sv1, g8_1, d1k, _ = sym16_by_deg[d11][0]
    sv2, g8_2, d2k, _ = sym16_by_deg[d22][0]
    best_sc = -1e9
    best_sq_sc = -1e9
    best_sq_cfg = None
    for trial in range(3):
        vecs = []
        for deg in (d01, d02, d12):
            v = np.zeros(16)
            if trial == 0: v[:deg] = 1.0
            elif trial == 1:
                for t in range(deg): v[(2 * t) % 16] = 1.0
                i = 0
                while v.sum() < deg:
                    if v[i] == 0: v[i] = 1.0
                    i += 1
            else:
                v[random.sample(range(16), deg)] = 1.0
            vecs.append(v)
        v01, v02, v12 = vecs
        c01, c02, c12 = 4.0 * (E16 @ v01), 4.0 * (E16 @ v02), 4.0 * (E16 @ v12)
        g8_01 = int(round(4 * np.dot(alt16, v01)))
        g8_02 = int(round(4 * np.dot(alt16, v02)))
        g8_12 = int(round(4 * np.dot(alt16, v12)))
        cur_sc, dg8 = eval_z16(d0k, d1k, d2k, g8_0, g8_1, g8_2, c01, c02, c12, g8_01, g8_02, g8_12, base_q0)
        if cur_sc > TARGET and dg8 > 0 and is_square(d4 * dg8):
            if cur_sc > best_sq_sc:
                best_sq_sc = cur_sc
                best_sq_cfg = (u_t, (d00,d11,d22), (d01,d02,d12), d4, dg8, sv0.copy(), sv1.copy(), sv2.copy(), v01.copy(), v02.copy(), v12.copy())
        for it in range(8):
            improved = False
            for which in range(3):
                vv = [v01, v02, v12][which]
                ones = np.where(vv == 1)[0]
                zeros = np.where(vv == 0)[0]
                if len(ones) == 0 or len(zeros) == 0: continue
                best_sw = None
                for o in ones:
                    for z in zeros:
                        dc = 4.0 * (E16[:, z] - E16[:, o])
                        dg = int(round(4 * (alt16[z] - alt16[o])))
                        if which == 0: ns, ndg = eval_z16(d0k, d1k, d2k, g8_0, g8_1, g8_2, c01+dc, c02, c12, g8_01+dg, g8_02, g8_12, base_q0)
                        elif which == 1: ns, ndg = eval_z16(d0k, d1k, d2k, g8_0, g8_1, g8_2, c01, c02+dc, c12, g8_01, g8_02+dg, g8_12, base_q0)
                        else: ns, ndg = eval_z16(d0k, d1k, d2k, g8_0, g8_1, g8_2, c01, c02, c12+dc, g8_01, g8_02, g8_12+dg, base_q0)
                        if ns > TARGET and ndg > 0 and is_square(d4 * ndg) and ns > best_sq_sc:
                            # Record exact square hit!
                            tv = [v01.copy(), v02.copy(), v12.copy()]
                            tv[which][o] = 0.0; tv[which][z] = 1.0
                            best_sq_sc = ns
                            best_sq_cfg = (u_t, (d00,d11,d22), (d01,d02,d12), d4, ndg, sv0.copy(), sv1.copy(), sv2.copy(), tv[0], tv[1], tv[2])
                        if ns > cur_sc + 1e-11:
                            cur_sc = ns; best_sw = (o, z, dc, dg)
                if best_sw is not None:
                    o, z, dc, dg = best_sw
                    vv[o] = 0.0; vv[z] = 1.0
                    if which == 0: c01 = c01 + dc; g8_01 += dg
                    elif which == 1: c02 = c02 + dc; g8_02 += dg
                    else: c12 = c12 + dc; g8_12 += dg
                    improved = True
            for which, deg in enumerate([d00, d11, d22]):
                best_d = None
                for (sv, g8v, dk, _) in sym16_by_deg[deg][:12]:
                    if which == 0: ns, ndg = eval_z16(dk, d1k, d2k, g8v, g8_1, g8_2, c01, c02, c12, g8_01, g8_02, g8_12, base_q0)
                    elif which == 1: ns, ndg = eval_z16(d0k, dk, d2k, g8_0, g8v, g8_2, c01, c02, c12, g8_01, g8_02, g8_12, base_q0)
                    else: ns, ndg = eval_z16(d0k, d1k, dk, g8_0, g8_1, g8v, c01, c02, c12, g8_01, g8_02, g8_12, base_q0)
                    if ns > TARGET and ndg > 0 and is_square(d4 * ndg) and ns > best_sq_sc:
                        ts = [sv0.copy(), sv1.copy(), sv2.copy()]
                        ts[which] = sv.copy()
                        best_sq_sc = ns
                        best_sq_cfg = (u_t, (d00,d11,d22), (d01,d02,d12), d4, ndg, ts[0], ts[1], ts[2], v01.copy(), v02.copy(), v12.copy())
                    if ns > cur_sc + 1e-11:
                        cur_sc = ns; best_d = (sv, g8v, dk)
                if best_d is not None:
                    if which == 0: sv0, g8_0, d0k = best_d
                    elif which == 1: sv1, g8_1, d1k = best_d
                    else: sv2, g8_2, d2k = best_d
                    improved = True
            if not improved: break
        if cur_sc > best_sc: best_sc = cur_sc
    if best_sq_cfg is not None:
        beaters_16.append((best_sq_sc, best_sq_cfg))

beaters_16.sort(key=lambda x: -x[0])
print(f"Found {len(beaters_16)} exact-square Z_16 cross-block beaters above #1 in {time.time()-t1:.2f}s! Checking exact HM...", flush=True)
hm_pass_16 = []
for i, (sc, cfg) in enumerate(beaters_16):
    u_t, (d00, d11, d22), (d01, d02, d12), d4, dg8, sv0, sv1, sv2, v01, v02, v12 = cfg
    ok, fp = hm_check_z16(u_t, d00, d11, d22, d01, d02, d12, sv0, sv1, sv2, v01, v02, v12)
    print(f"  [{i:2d}] {sc:.12f} u={u_t} diag={(d00,d11,d22)} cross={(d01,d02,d12)} -> HM={'PASS!!' if ok else f'FAIL(p={fp})'}", flush=True)
    if ok:
        hm_pass_16.append({
            "score": sc, "u": list(u_t), "diag": [d00, d11, d22], "cross": [d01, d02, d12],
            "sv0": [int(x) for x in sv0], "sv1": [int(x) for x in sv1], "sv2": [int(x) for x in sv2],
            "v01": [int(x) for x in v01], "v02": [int(x) for x in v02], "v12": [int(x) for x in v12]
        })
print(f"\nTOTAL Z_16 CROSS-BLOCK HM-PASSING ABOVE #1: {len(hm_pass_16)} / {len(beaters_16)}", flush=True)
with open("/tmp/z16_crossblock_hm_pass.json", "w") as f:
    json.dump(hm_pass_16, f)
