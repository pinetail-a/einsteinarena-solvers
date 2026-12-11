import numpy as np
import sympy as sp
import math
from math import gcd
from functools import reduce
from scipy.optimize import milp, LinearConstraint, Bounds
import time

# Import hits by re-running the fast filter (takes 2s) and filtering connected graphs (gcd(S + [v]) == 1)
LOG10_TARGET = 43.34108292115729

def bareiss_det(M):
    n = len(M)
    A = [list(row) for row in M]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            swap_r = -1
            for r in range(k + 1, n):
                if A[r][k] != 0:
                    swap_r = r
                    break
            if swap_r == -1:
                return 0
            A[k], A[swap_r] = A[swap_r], A[k]
            sign = -sign
        piv = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * piv - aik * A[k][j]) // prev
        prev = piv
    return sign * A[n - 1][n - 1]

def exact_circulant_det(row):
    v = len(row)
    M = [[int(row[(j - i) % v]) for j in range(v)] for i in range(v)]
    return bareiss_det(M)

def partitions(n, max_parts=4, min_val=1):
    if n == 0:
        yield ()
        return
    if max_parts == 0:
        return
    for x in range(min_val, n + 1):
        for rest in partitions(n - x, max_parts - 1, x):
            yield (x,) + rest

def hilbert(a, b, p):
    a = sp.Rational(a)
    b = sp.Rational(b)
    def red(x):
        num, den = x.p, x.q
        v = 0
        while num % p == 0: num //= p; v += 1
        while den % p == 0: den //= p; v -= 1
        return v % 2, num * den
    va, ua = red(a)
    vb, ub = red(b)
    if p == 2:
        e = ((ua - 1)//2) * ((ub - 1)//2) + va * ((ub*ub - 1)//8) + vb * ((ua*ua - 1)//8)
        return -1 if (e % 2) else 1
    else:
        res = -1 if (va * vb * ((p - 1)//2)) % 2 else 1
        if vb: res *= sp.legendre_symbol(ua % p, p)
        if va: res *= sp.legendre_symbol(ub % p, p)
        return res

def hasse_ok(G_int):
    """Check if 51x51 integer symmetric matrix G_int is Q_p-congruent to I_51 for all primes p."""
    n = len(G_int)
    # Exact congruence diagonalization over Q using Fractions (faster than sympy!)
    from fractions import Fraction
    A = [[Fraction(int(G_int[i][j])) for j in range(n)] for i in range(n)]
    D = []
    for i in range(n):
        piv = A[i][i]
        assert piv > 0
        D.append(piv)
        for j in range(i + 1, n):
            f = A[j][i] / piv
            if f != 0:
                row_i = A[i]
                row_j = A[j]
                for k in range(i, n):
                    row_j[k] -= f * row_i[k]
    # Collect all primes dividing any numerator/denominator of D
    pset = {2, 3, 5, 7}
    for d in D:
        for pr in sp.factorint(abs(d.numerator)): pset.add(pr)
        for pr in sp.factorint(abs(d.denominator)): pset.add(pr)
    # Check Hasse invariant == 1 for all p (since I_51 has Hasse invariant 1 for all p)
    # Use O(n) product formula: prod_{i=0..n-2} (d_i, prod_{j>i} d_j)_p
    for p in sorted(pset):
        # Compute suffix square-free products? Even simpler: reduce each d_i to (v%2, u mod p/8)
        # Just multiply Hilbert symbols directly: O(n^2) = 1275 calls, wait: with O(n) suffix it's 50 calls!
        # Let's reduce each d_i to (v_i, u_i) for prime p
        vals = []
        for d in D:
            num, den = d.numerator, d.denominator
            v = 0
            while num % p == 0: num //= p; v += 1
            while den % p == 0: den //= p; v -= 1
            if p == 2:
                u = (num * den) % 8
            else:
                # square class mod p: need u mod p, so num * inv(den) mod p
                u = (num * pow(den % p, p - 2, p)) % p
            vals.append((v % 2, u))
        prod = 1
        sv, su = 0, 1
        for i in range(n - 1, -1, -1):
            vi, ui = vals[i]
            if i < n - 1:
                if p == 2:
                    e = ((ui - 1)//2) * ((su - 1)//2) + vi * ((su*su - 1)//8) + sv * ((ui*ui - 1)//8)
                    if e % 2: prod = -prod
                else:
                    if (vi * sv * ((p - 1)//2)) % 2: prod = -prod
                    if sv: prod *= sp.legendre_symbol(ui, p)
                    if vi: prod *= sp.legendre_symbol(su, p)
            sv = (sv + vi) % 2
            su = (su * ui) % (8 if p == 2 else p)
        if prod != 1:
            return False, p
    return True, None

def build_G(m, v, S_half, p_cliques):
    G = np.full((51, 51), -1, dtype=int)
    S_full = set()
    for s in S_half:
        S_full.add(s)
        S_full.add(v - s)
    off = 0
    for _ in range(m):
        for i in range(v):
            for j in range(v):
                if i == j: G[off + i, off + j] = 51
                elif (j - i) % v in S_full: G[off + i, off + j] = 3
        off += v
    for c in p_cliques:
        for i in range(c):
            for j in range(c):
                G[off + i, off + j] = 51 if i == j else 3
        off += c
    assert off == 51
    return G

# Run fast scan
clique_cache = {}
for rem in range(0, 26):
    lst = []
    for p in partitions(rem, max_parts=4, min_val=1):
        ld_c = sum((c - 1) * math.log10(48) + math.log10(48 + 4*c) for c in p)
        q_c = sum(c / (48 + 4*c) for c in p)
        lst.append((p, ld_c, q_c))
    clique_cache[rem] = lst

pairs = [
    (2, 25), (2, 24), (2, 22), (2, 21), (2, 20), (2, 19), (2, 18), (2, 17), (2, 16), (2, 15), (2, 14),
    (3, 17), (3, 16), (3, 15), (3, 14), (3, 13), (3, 12),
    (4, 12), (4, 11), (4, 10), (4, 9), (4, 8),
    (5, 10), (5, 9), (5, 8),
    (6, 8), (6, 7),
    (7, 7),
    (8, 6),
    (10, 5),
]

hits = []
for m, v in pairs:
    rem = 51 - m * v
    if rem < 0 or rem > 25: continue
    half = v // 2
    if half > 12: continue
    cliques = clique_cache[rem]
    n_masks = 1 << half
    masks = np.arange(1, n_masks - 1, dtype=np.int32)
    if len(masks) == 0: continue
    rows = np.zeros((len(masks), v), dtype=np.float64)
    rows[:, 0] = 52.0
    for s in range(1, half + 1):
        bit = ((masks >> (s - 1)) & 1).astype(np.float64) * 4.0
        rows[:, s] += bit
        if v - s != s: rows[:, v - s] += bit
    eigs = np.fft.rfft(rows, axis=1).real
    valid = np.all(eigs > 0.5, axis=1)
    masks, rows, eigs = masks[valid], rows[valid], eigs[valid]
    if len(masks) == 0: continue
    mult = np.full(eigs.shape[1], 2.0)
    mult[0] = 1.0
    if v % 2 == 0: mult[-1] = 1.0
    ld_H = np.sum(np.log10(eigs) * mult[None, :], axis=1)
    q_H = (m * v) / rows.sum(axis=1)
    for p, ld_c, q_c in cliques:
        fac = 1.0 - q_H - q_c
        ok = fac > 1e-9
        if not np.any(ok): continue
        scores = np.full(len(masks), -1.0)
        scores[ok] = 0.5 * (m * ld_H[ok] + ld_c + np.log10(fac[ok]))
        for idx in np.where(scores > LOG10_TARGET + 1e-11)[0]:
            S_half = [s for s in range(1, half + 1) if (int(masks[idx]) >> (s - 1)) & 1]
            # Check connectivity: gcd(S_half + [v]) == 1
            if reduce(gcd, S_half + [v]) != 1:
                continue
            row_int = rows[idx].astype(int)
            d = (int(row_int.sum()) - 52) // 4
            det_H = exact_circulant_det(row_int)
            det_cliques = 1
            for c in p: det_cliques *= (48 ** (c - 1)) * (48 + 4 * c)
            q_ex = sp.Rational(m * v, 52 + 4 * d) + sum(sp.Rational(c, 48 + 4 * c) for c in p)
            det_G = sp.Integer(det_H)**m * sp.Integer(det_cliques) * (1 - q_ex)
            if not det_G.is_integer: continue
            det_G = int(det_G)
            if det_G <= 0 or (det_G & ((1 << 100) - 1)) != 0: continue
            rt = math.isqrt(det_G)
            if rt * rt != det_G: continue
            exact_score = 0.5 * math.log10(det_G)
            if exact_score > LOG10_TARGET + 1e-12:
                hits.append((exact_score, m, v, tuple(S_half), p, det_G))

hits.sort(reverse=True)
seen = set()
uniq = []
for h in hits:
    key = (h[1], h[2], h[4], h[5])
    if key not in seen:
        seen.add(key)
        uniq.append(h)

print(f"Connected unique exact-square+2^100 hits: {len(uniq)}")
hm_pass = []
for score, m, v, S_half, p, det_G in uniq:
    G = build_G(m, v, S_half, p)
    ok, fail_p = hasse_ok(G)
    status = "HM=PASS!" if ok else f"HM=FAIL(p={fail_p})"
    print(f"  {status:16s} score={score:.12f}  {m}xCay(Z_{v},{list(S_half)}) + K{p}")
    if ok:
        hm_pass.append((score, m, v, S_half, p))
print(f"\nTOTAL CONNECTED HM=PASS: {len(hm_pass)}")
