import math, time
import numpy as np
import sympy as sp
from sympy.functions.combinatorial.numbers import legendre_symbol
from fractions import Fraction

TARGET = 43.34108292115729
TWO100 = 1 << 100

def is_square(n):
    if n <= 0: return False
    r = math.isqrt(n)
    return r * r == n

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

def hasse_minkowski_51(G_int):
    """Exact Hasse-Minkowski for 51x51 symmetric PD integer matrix with square det."""
    n = 51
    M = [[Fraction(x) for x in row] for row in G_int]
    diag_ints = []
    active = list(range(n))
    for _ in range(n):
        best_i = min(active, key=lambda idx: (M[idx][idx].numerator * M[idx][idx].denominator).bit_length())
        active.remove(best_i)
        piv = M[best_i][best_i]
        if piv <= 0: return False, "not_pd"
        diag_ints.append(piv.numerator * piv.denominator)
        inv_p = Fraction(1, 1) / piv
        for r in active:
            if M[r][best_i] != 0:
                fac = M[r][best_i] * inv_p
                for c in active:
                    if c >= r:
                        M[r][c] -= fac * M[best_i][c]
                        M[c][r] = M[r][c]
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
        return False, "not_sq"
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

# ==============================================================================
# PART 1: 3 x 15 + 6 (Z_15) Cross-Block Gram Scan
# ==============================================================================
print("=== PART 1: 3 x 15 + 6 (Z_15) Cross-Block Gram Scan ===", flush=True)
t0 = time.time()

# Precompute all 128 symmetric shift sets on Z_15 \ {0}:
# pairs: (1,14), (2,13), (3,12), (4,11), (5,10), (6,9), (7,8)
P15 = 15
w15 = np.exp(-2j * np.pi * np.arange(P15)[:, None] * np.arange(P15)[None, :] / P15)
sym15_by_deg = {d: [] for d in range(0, 15, 2)}
for mask in range(128):
    shifts = []
    for b in range(7):
        if (mask >> b) & 1:
            shifts.append(b + 1)
            shifts.append(15 - (b + 1))
    d = len(shifts)
    # eigenvalues for k = 1..7: 52 + 4 * sum_{s in shifts} cos(2pi*k*s/15)
    ev = np.array([52.0 + 4.0 * sum(math.cos(2 * math.pi * k * s / 15.0) for s in shifts) for k in range(1, 8)])
    # Score contribution of 1 copy: sum_{k=1}^7 log10(ev_k) (since each k appears twice: k and 15-k, det contribution is prod ev_k^2, sqrt is prod ev_k!)
    sym15_by_deg[d].append((shifts, ev, float(np.sum(np.log10(ev))) if np.all(ev > 0) else -1e9))

# Sort each degree's shift sets by single-copy spectral score descending
for d in sym15_by_deg:
    sym15_by_deg[d].sort(key=lambda x: -x[2])

# Check Q_0 for border = K_6 (compressed to 4x4: 3 orbits + 1 K_6 sum)
# K_6 contributes 5 eigenvalues of 48 -> factor 48^5 = 254803968 = 48 * (48^2)^2 -> squarefree part is 3!
# So det(Q_0_full) = 48^5 * det(Q4) / 6! Wait:
# On K_6, G_ff = 48 I_6 + 3 J_6. Orthogonal basis: 5 vectors of norm^2 48, and (1/sqrt(6))*1_6 of norm^2 48 + 18 = 66!
# Cross term between (1/sqrt(15))*1_{orbit_a} and (1/sqrt(6))*1_{K6} is:
#   sqrt(15*6) * (-1 + 4*u_a) = sqrt(90) * (-1 + 4*u_a)  (where u_a in {0, 1} if orbit a is uniform to K_6)!
# Let's compute EXACT det(Q_0_full) = 48^5 * det(M4) where:
#   M4[a, a] = 37 + 4*d_aa (a=0,1,2)
#   M4[a, b] = -15 + 4*d_ab (a!=b in 0..2)
#   M4[3, 3] = 66
#   M4[a, 3] = M4[3, a] = sqrt(90) * (-1 + 4*u_a)
# Wait: multiplying row 3 and col 3 by sqrt(90) is NOT needed: det(M4) is an integer because (sqrt(90))^2 = 90!
# Specifically, if we scale row 3 by 1/sqrt(90) and col 3 by sqrt(90):
#   M4_int has M4_int[3,3] = 66, M4_int[a,3] = 90*(-1+4*u_a), M4_int[3,a] = (-1+4*u_a)!
# Let's verify det(M4_int) == det(M4) and det(Q_0_full) = 48^5 * det(M4_int)!

def det4_int(M):
    # exact 4x4 integer determinant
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

# Enumerate Q_0 for Z_15 with K_6 border and u in {(0,0,0), (1,0,0), (1,1,0), (1,1,1)}
# Require: 48^5 * det4 is a positive perfect square (i.e. 3 * det4 is a positive perfect square!)
# AND AM-GM bound on non-zero modes gives score > TARGET!
log10_48_5 = 5 * math.log10(48)
q0_cands = []
degs_even = [0, 2, 4, 6, 8, 10, 12, 14]

for u_tuple in [(0,0,0), (1,0,0), (1,1,0), (1,1,1)]:
    u_vals = [-1 + 4*u for u in u_tuple]
    for d00 in degs_even:
        for d11 in degs_even:
            for d22 in degs_even:
                # break symmetry only when u values allow
                if u_tuple == (0,0,0) or u_tuple == (1,1,1):
                    if not (d00 <= d11 <= d22): continue
                elif u_tuple == (1,0,0):
                    if not (d11 <= d22): continue
                elif u_tuple == (1,1,0):
                    if not (d00 <= d11): continue
                tr_nz = 2184 - 4 * (d00 + d11 + d22)
                if tr_nz <= 0: continue
                amgm_nz = 42.0 * math.log10(tr_nz / 42.0) # upper bound on log10(prod_{k=1}^{14} det G_k)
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
                            if d4 <= 0: continue
                            if not is_square(3 * d4): continue
                            # Check AM-GM upper bound!
                            ub = 0.5 * (log10_48_5 + math.log10(d4) + amgm_nz)
                            if ub <= TARGET: continue
                            # Also check positive definiteness of M4 (principal minors)
                            if a00 * a11 - a01 * a01 <= 0: continue
                            det3 = a00*(a11*a22 - a12*a12) - a01*(a01*a22 - a12*a02) + a02*(a01*a12 - a11*a02)
                            if det3 <= 0: continue
                            q0_cands.append((ub, u_tuple, (d00, d11, d22), (d01, d02, d12), d4))

q0_cands.sort(reverse=True)
print(f"Z_15 K_6: Found {len(q0_cands)} exact-square Q_0 candidates above AM-GM bound in {time.time()-t0:.2f}s!", flush=True)
for x in q0_cands[:15]:
    print(f"  ub={x[0]:.6f} u={x[1]} diag={x[2]} cross={x[3]} d4={x[4]}")

# Now for the top Q_0 candidates with cross=(0,0,0) OR small cross degrees (where cross-block interference is small!):
# Note: when cross = (d01, d02, d12) has nonzero entries, off-diagonal G_k entries REDUCE det(G_k) (by Fischer's inequality: det(G_k) <= prod (G_k)_aa)!
# WAIT A SECOND!! BY FISCHER'S INEQUALITY:
#   det(G_k) <= (G_k)_{00} * (G_k)_{11} * (G_k)_{22} ALWAYS!!
# With EQUALITY iff (G_k)_{ab} == 0 for all a != b (which happens iff d_ab = 0 or d_ab = 15)!!
# THEREFORE, for ANY fixed (d00, d11, d22), the EXACT MAXIMUM possible prod_{k=1}^{14} det(G_k) is AT MOST:
#   best_diag_score(d00) + best_diag_score(d11) + best_diag_score(d22) !!
# Let's filter q0_cands by THIS EXACT FISCHER UPPER BOUND RIGHT NOW!!

fischer_survivors = []
for ub, u_tuple, (d00, d11, d22), (d01, d02, d12), d4 in q0_cands:
    s0 = sym15_by_deg[d00][0][2]
    s1 = sym15_by_deg[d11][0][2]
    s2 = sym15_by_deg[d22][0][2]
    # Note: 0.5 * log10(det(G)) = 0.5*(log10(48^5 * d4)) + (s0 + s1 + s2) - penalty_from_offdiag
    fisch_ub = 0.5 * (log10_48_5 + math.log10(d4)) + s0 + s1 + s2
    if fisch_ub > TARGET:
        fischer_survivors.append((fisch_ub, u_tuple, (d00, d11, d22), (d01, d02, d12), d4))

fischer_survivors.sort(reverse=True)
print(f"\nAfter EXACT Fischer inequality filter: {len(fischer_survivors)} survivors out of {len(q0_cands)}!", flush=True)
for x in fischer_survivors[:25]:
    print(f"  fisch_ub={x[0]:.9f} u={x[1]} diag={x[2]} cross={x[3]} d4={x[4]}")
