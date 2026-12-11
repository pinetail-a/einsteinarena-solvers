import numpy as np
import sympy as sp
import math
from fractions import Fraction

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
            if swap_r == -1: return 0
            A[k], A[swap_r] = A[swap_r], A[k]
            sign = -sign
        piv = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * piv - aik * A[k][j]) // prev
        prev = piv
    return sign * A[n - 1][n - 1]

def hasse_ok(G_int, target_diag=None):
    n = len(G_int)
    A = [[Fraction(int(G_int[i][j])) for j in range(n)] for i in range(n)]
    D = []
    for i in range(n):
        piv = A[i][i]
        assert piv > 0
        D.append(piv)
        for j in range(i + 1, n):
            f = A[j][i] / piv
            if f != 0:
                ri, rj = A[i], A[j]
                for k in range(i, n): rj[k] -= f * ri[k]
    pset = {2, 3, 5, 7}
    for d in D:
        for pr in sp.factorint(abs(d.numerator)): pset.add(pr)
        for pr in sp.factorint(abs(d.denominator)): pset.add(pr)
    def h_inv(dlist, p):
        vals = []
        for d in dlist:
            num, den = d.numerator, d.denominator
            v = 0
            while num % p == 0: num //= p; v += 1
            while den % p == 0: den //= p; v -= 1
            u = (num * den) % 8 if p == 2 else (num * pow(den % p, p - 2, p)) % p
            vals.append((v % 2, u))
        prod, sv, su = 1, 0, 1
        for i in range(len(vals) - 1, -1, -1):
            vi, ui = vals[i]
            if i < len(vals) - 1:
                if p == 2:
                    e = ((ui - 1)//2) * ((su - 1)//2) + vi * ((su*su - 1)//8) + sv * ((ui*ui - 1)//8)
                    if e % 2: prod = -prod
                else:
                    if (vi * sv * ((p - 1)//2)) % 2: prod = -prod
                    if sv: prod *= sp.legendre_symbol(ui, p)
                    if vi: prod *= sp.legendre_symbol(su, p)
            sv = (sv + vi) % 2
            su = (su * ui) % (8 if p == 2 else p)
        return prod
    for p in sorted(pset):
        h1 = h_inv(D, p)
        h2 = 1 if target_diag is None else h_inv(target_diag, p)
        if h1 != h2:
            return False, p
    return True, None

# --- PART A: Check 22-pair + 7-fixed Z_2 involution on 3xCay(Z_12,[2,3,4,6]) + K(3,6,6) ---
G = np.full((51, 51), -1, dtype=int)
S = {2, 3, 4, 6, 8, 9, 10}
for p in range(3):
    o = 12 * p
    for i in range(12):
        for j in range(12):
            if i == j: G[o+i, o+j] = 51
            elif (j - i) % 12 in S: G[o+i, o+j] = 3
for o, c in [(36, 6), (42, 6), (48, 3)]:
    for i in range(c):
        for j in range(c):
            G[o+i, o+j] = 51 if i == j else 3

pairs = []
fixed = []
# M12_0: refl0 (fixed 0, 6; pairs (1,11),(2,10),(3,9),(4,8),(5,7))
fixed += [0, 6]
pairs += [(1,11),(2,10),(3,9),(4,8),(5,7)]
# M12_1: refl0 (fixed 12, 18)
fixed += [12, 18]
pairs += [(13,23),(14,22),(15,21),(16,20),(17,19)]
# M12_2: shift6 (0 fixed, 6 pairs)
pairs += [(24+i, 24+i+6) for i in range(6)]
# K_6_0, K_6_1: 3 pairs each
pairs += [(36+i, 36+i+3) for i in range(3)]
pairs += [(42+i, 42+i+3) for i in range(3)]
# K_3: 3 fixed
fixed += [48, 49, 50]
assert len(pairs) == 22 and len(fixed) == 7

# G_- (22x22): (e_a - e_b) dot (e_c - e_d) = G[a,c] - G[a,d] - G[b,c] + G[b,d] = 2*(G[a,c] - G[a,d])
# Wait: for X = [A, B, U; B, A, U; V, V, D], (A-B)(A-B)^T = G_minus where G_minus[p,q] = G[a,c] - G[a,d]!
Gm = np.zeros((22, 22), dtype=int)
for p1, (a, b) in enumerate(pairs):
    for p2, (c, d) in enumerate(pairs):
        Gm[p1, p2] = G[a, c] - G[a, d]
ok_m, fp_m = hasse_ok(Gm)
print(f"PART A: 22-pair G_- (22x22) Hasse-Minkowski: {'PASS!' if ok_m else f'FAIL(p={fp_m})'}")

# H_+ (29x29) congruent to diag(I_22, 2 I_7):
Hp = np.zeros((29, 29), dtype=int)
for p1, (a, b) in enumerate(pairs):
    for p2, (c, d) in enumerate(pairs):
        Hp[p1, p2] = G[a, c] + G[a, d]
for p1, (a, b) in enumerate(pairs):
    for f1, f in enumerate(fixed):
        Hp[p1, 22+f1] = 2 * G[a, f]
        Hp[22+f1, p1] = 2 * G[a, f]
for f1, r1 in enumerate(fixed):
    for f2, r2 in enumerate(fixed):
        Hp[22+f1, 22+f2] = 2 * G[r1, r2]
ok_p, fp_p = hasse_ok(Hp, [Fraction(1)]*22 + [Fraction(2)]*7)
print(f"PART A: 29x29 H_+ Hasse-Minkowski: {'PASS!' if ok_p else f'FAIL(p={fp_p})'}")

# --- PART B: Scan non-cyclic abelian Cayley graphs m * Cay(G_ab, S) + cliques ---
def partitions(n, max_parts=4, min_val=1):
    if n == 0: yield (); return
    if max_parts == 0: return
    for x in range(min_val, n + 1):
        for rest in partitions(n - x, max_parts - 1, x): yield (x,) + rest

clique_cache = {}
for rem in range(0, 26):
    clique_cache[rem] = [(p, sum((c-1)*math.log10(48)+math.log10(48+4*c) for c in p), sum(c/(48+4*c) for c in p)) for p in partitions(rem, 4, 1)]

def abelian_orbits(dims):
    # Return list of symmetric pairs {g, -g} for g != 0 in prod Z_{d_i}, plus group addition table
    v = 1
    for d in dims: v *= d
    def dec(x):
        r = []
        for d in reversed(dims): r.append(x % d); x //= d
        return tuple(reversed(r))
    def enc(t):
        x = 0
        for val, d in zip(t, dims): x = x * d + val
        return x
    elems = [dec(i) for i in range(v)]
    seen = {0}
    orbs = []
    for i in range(1, v):
        if i in seen: continue
        neg = enc(tuple((dims[k] - elems[i][k]) % dims[k] for k in range(len(dims))))
        seen.add(i); seen.add(neg)
        orbs.append((i,) if neg == i else (i, neg))
    # Character table (v x v)
    char = np.ones((v, v), dtype=np.complex128)
    for r in range(v):
        er = elems[r]
        for c in range(v):
            ec = elems[c]
            ang = -2.0 * math.pi * sum(er[k] * ec[k] / dims[k] for k in range(len(dims)))
            char[r, c] = complex(math.cos(ang), math.sin(ang))
    # Diff table
    diff = [[enc(tuple((elems[j][k] - elems[i][k]) % dims[k] for k in range(len(dims)))) for j in range(v)] for i in range(v)]
    return v, orbs, char, diff

ab_tests = [
    (4, (2, 6)), (3, (2, 6)),
    (3, (2, 8)), (3, (4, 4)), (3, (2, 2, 4)),
    (2, (2, 8)), (2, (4, 4)), (2, (2, 2, 4)),
    (2, (3, 6)), (2, (2, 10)),
    (5, (3, 3)), (4, (3, 3)), (3, (3, 3)),
    (6, (2, 4)), (5, (2, 4)), (4, (2, 4)),
    (6, (2, 2, 2)), (5, (2, 2, 2)), (4, (2, 2, 2)),
]

print("\nPART B: Scanning non-cyclic abelian Cayley graphs...")
found_ab = []
for m, dims in ab_tests:
    v, orbs, char, diff = abelian_orbits(dims)
    rem = 51 - m * v
    if rem < 0 or rem > 25 or len(orbs) > 12: continue
    n_orbs = len(orbs)
    n_masks = 1 << n_orbs
    masks = np.arange(1, n_masks - 1, dtype=np.int32)
    rows = np.zeros((len(masks), v), dtype=np.float64)
    rows[:, 0] = 52.0
    for idx_o, orb in enumerate(orbs):
        bit = ((masks >> idx_o) & 1).astype(np.float64) * 4.0
        for g in orb:
            rows[:, g] += bit
    eigs = (rows @ char.T).real
    valid = np.all(eigs > 0.5, axis=1)
    masks, rows, eigs = masks[valid], rows[valid], eigs[valid]
    if len(masks) == 0: continue
    ld_H = np.sum(np.log10(eigs), axis=1)
    q_H = (m * v) / rows.sum(axis=1)
    for p, ld_c, q_c in clique_cache[rem]:
        fac = 1.0 - q_H - q_c
        ok = fac > 1e-9
        if not np.any(ok): continue
        scores = np.full(len(masks), -1.0)
        scores[ok] = 0.5 * (m * ld_H[ok] + ld_c + np.log10(fac[ok]))
        for idx in np.where(scores > LOG10_TARGET + 1e-11)[0]:
            row_int = rows[idx].astype(int)
            # Check connectivity via BFS from 0
            adj = [g for g in range(1, v) if row_int[g] == 4]
            vis = {0}; q = [0]
            while q:
                u = q.pop()
                for g in adj:
                    # find j such that diff[u][j] == g
                    for j in range(v):
                        if diff[u][j] == g and j not in vis:
                            vis.add(j); q.append(j)
            if len(vis) < v: continue
            d = (int(row_int.sum()) - 52) // 4
            M_H = [[int(row_int[diff[i][j]]) for j in range(v)] for i in range(v)]
            det_H = bareiss_det(M_H)
            det_cliques = 1
            for c in p: det_cliques *= (48**(c-1)) * (48 + 4*c)
            q_ex = sp.Rational(m * v, 52 + 4 * d) + sum(sp.Rational(c, 48 + 4 * c) for c in p)
            det_G = sp.Integer(det_H)**m * sp.Integer(det_cliques) * (1 - q_ex)
            if not det_G.is_integer: continue
            det_G = int(det_G)
            if det_G <= 0 or (det_G & ((1 << 100) - 1)) != 0: continue
            rt = math.isqrt(det_G)
            if rt * rt != det_G: continue
            exact_score = 0.5 * math.log10(det_G)
            if exact_score > LOG10_TARGET + 1e-12:
                found_ab.append((exact_score, m, dims, adj, p, det_G, diff, row_int))

found_ab.sort(key=lambda x: x[0], reverse=True)
seen = set()
for item in found_ab:
    exact_score, m, dims, adj, p, det_G, diff, row_int = item
    key = (m, dims, p, det_G)
    if key in seen: continue
    seen.add(key)
    # Build 51x51 G and check HM!
    G51 = np.full((51, 51), -1, dtype=int)
    v = len(row_int)
    off = 0
    for _ in range(m):
        for i in range(v):
            for j in range(v):
                G51[off+i, off+j] = 51 if i == j else (3 if row_int[diff[i][j]] == 4 else -1)
        off += v
    for c in p:
        for i in range(c):
            for j in range(c):
                G51[off+i, off+j] = 51 if i == j else 3
        off += c
    ok, fp = hasse_ok(G51)
    print(f"  {'HM=PASS!' if ok else f'HM=FAIL(p={fp})':15s} score={exact_score:.12f}  {m}xCay({dims}, deg={len(adj)}) + K{p}")
print(f"Total unique non-cyclic abelian hits checked: {len(seen)}")
