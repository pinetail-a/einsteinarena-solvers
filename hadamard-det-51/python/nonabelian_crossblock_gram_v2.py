import math, time, random
import numpy as np
import sympy as sp
from sympy.functions.combinatorial.numbers import legendre_symbol
from fractions import Fraction

TARGET = 43.34108292115729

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

def exact_hm_matrix(G_int):
    n = len(G_int)
    M = [[Fraction(int(x)) for x in row] for row in G_int]
    diag = []
    active = list(range(n))
    for _ in range(n):
        best_i = min(active, key=lambda idx: (M[idx][idx].numerator * M[idx][idx].denominator).bit_length())
        active.remove(best_i)
        piv = M[best_i][best_i]
        if piv <= 0: return False, "not_pd"
        diag.append(piv.numerator * piv.denominator)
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
    for val in diag:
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
    if tot != 1: return False, f"not_sq({tot})"
    for p in sorted(primes):
        c = 1
        pref = 1
        for x in ints:
            if pref != 1: c *= hilbert_symbol(pref, x, p)
            g = math.gcd(pref, x)
            pref = (pref // g) * (x // g)
        if c == -1: return False, p
    return True, None

def mul_Dn(n):
    m = 2 * n
    tab = [[0]*m for _ in range(m)]
    for a1 in range(2):
        for b1 in range(n):
            for a2 in range(2):
                for b2 in range(n):
                    tab[n*a1 + b1][n*a2 + b2] = n*(a1 ^ a2) + (((-1 if a2 else 1)*b1 + b2) % n)
    return tab

def mul_A4():
    from itertools import permutations
    elems = [p for p in permutations(range(4)) if sum(1 for i in range(4) for j in range(i+1,4) if p[i]>p[j]) % 2 == 0]
    idx = {p: i for i, p in enumerate(elems)}
    return [[idx[tuple(p[q[k]] for k in range(4))] for q in elems] for p in elems]

def build_catalog(tab):
    m = len(tab)
    inv = [next(j for j in range(m) if tab[i][j] == 0) for i in range(m)]
    orbs, seen = [], {0}
    for i in range(1, m):
        if i in seen: continue
        if inv[i] == i: orbs.append((i,)); seen.add(i)
        else: orbs.append((i, inv[i])); seen.add(i); seen.add(inv[i])
    orb_mats = []
    for orb in orbs:
        A = np.zeros((m, m), dtype=np.int64)
        for g in range(m):
            for s in orb: A[g, tab[g][s]] = 1
        orb_mats.append(A)
    I_m = 52 * np.eye(m, dtype=np.int64)
    cands = {}
    for mask in range(1 << len(orbs)):
        M = I_m.copy(); deg = 0
        for b in range(len(orbs)):
            if (mask >> b) & 1: M += 4 * orb_mats[b]; deg += len(orbs[b])
        sg, ld = np.linalg.slogdet(M.astype(float))
        if sg > 0: cands.setdefault(deg, []).append((ld / math.log(10), mask))
    out, seen_dd = [], set()
    for deg, lst in cands.items():
        lst.sort(reverse=True)
        top = lst[0][0]; sf = set()
        for l10, mask in lst:
            if l10 < top - 0.025: break
            fk = round(l10, 9)
            if fk in sf: continue
            sf.add(fk)
            M = I_m.copy()
            for b in range(len(orbs)):
                if (mask >> b) & 1: M += 4 * orb_mats[b]
            d_int = int(sp.Matrix(M.tolist()).det_bareis())
            if (deg, d_int) not in seen_dd:
                seen_dd.add((deg, d_int))
                out.append((deg, d_int, math.log10(d_int), mask, M))
    out.sort(key=lambda x: -x[2])
    return out

def search_cross(gname, tab):
    t0 = time.time()
    blks = build_catalog(tab)
    P = []
    for s in range(12):
        M = np.zeros((12, 12), dtype=np.int64)
        for g in range(12): M[g, tab[g][s]] = 1
        P.append(M)
    det_k3 = 48 * 48 * 60
    l10_k3 = math.log10(det_k3)
    # Best possible remaining 2 blocks + K_3 contribution:
    # 2*K_12 has l10 = 2*blks[0][2], inv_sum = 24/96 + 3/60 = 0.30
    best_2blk_l10 = 2 * blks[0][2] + l10_k3
    rng = random.Random(2026)

    # Filter pairs by ACTUAL score upper bound: 0.5*(l10_p + best_2blk_l10 + log10(1 - inv_p - 0.30)) > TARGET!
    pair_catalog = []
    seen_p = set()
    top_blks = blks[:16]
    for i in range(len(top_blks)):
        for j in range(i, len(top_blks)):
            M0, M1 = top_blks[i][4], top_blks[j][4]
            d0, d1 = top_blks[i][0], top_blks[j][0]
            for c in (1, 2, 3, 4, 6):
                trials = 5 if c in (2, 3, 4) else 3
                for tr in range(trials):
                    if c == 1: S = [tr % 12]
                    elif tr == 0: S = list(range(c))
                    elif c == 6 and tr == 1: S = [0,2,4,6,8,10]
                    else: S = sorted(rng.sample(range(12), c))
                    C = sum(P[s] for s in S)
                    Mp = np.zeros((24, 24), dtype=np.int64)
                    Mp[:12, :12] = M0; Mp[12:, 12:] = M1
                    Mp[:12, 12:] = 4 * C; Mp[12:, :12] = 4 * C.T
                    sg, ld = np.linalg.slogdet(Mp.astype(float))
                    if sg <= 0: continue
                    l10_p = ld / math.log(10)
                    inv_p = float(np.sum(np.linalg.solve(Mp.astype(float), np.ones(24))))
                    schur_ub = 1.0 - inv_p - 0.30
                    if schur_ub <= 0: continue
                    sc_ub = 0.5 * (l10_p + best_2blk_l10 + math.log10(schur_ub))
                    if sc_ub <= TARGET: continue
                    fk = (d0, d1, c, round(l10_p, 8), round(inv_p, 8))
                    if fk in seen_p: continue
                    seen_p.add(fk)
                    pair_catalog.append((sc_ub, l10_p, inv_p, Mp, (d0, d1, c)))

    pair_catalog.sort(key=lambda x: -x[0])
    print(f"{gname}: Found {len(pair_catalog)} viable 24x24 cross-block pairs (sc_ub > #1) in {time.time()-t0:.2f}s (top sc_ub={pair_catalog[0][0] if pair_catalog else 0:.6f})", flush=True)

    hits = []
    exact_cache = {}
    for pi, (sc_ub, l10_p, inv_p, Mp, desc) in enumerate(pair_catalog[:200]):
        for a in range(len(blks)):
            da, deta, la, _, Ma = blks[a]
            ra = 52 + 4 * da
            for b in range(a, len(blks)):
                db, detb, lb, _, Mb = blks[b]
                rb = 52 + 4 * db
                schur_f = 1.0 - inv_p - 12.0/ra - 12.0/rb - 3.0/60.0
                if schur_f <= 0: continue
                sc = 0.5 * (l10_p + la + lb + l10_k3 + math.log10(schur_f))
                if sc <= TARGET: continue
                if pi not in exact_cache:
                    Ms = sp.Matrix(Mp.tolist())
                    dp_ex = int(Ms.det_bareis())
                    isum_ex = sum(Ms.LUsolve(sp.ones(24, 1)))
                    exact_cache[pi] = (dp_ex, Fraction(isum_ex.p, isum_ex.q))
                dp_ex, isum_ex = exact_cache[pi]
                schur_ex = Fraction(1) - isum_ex - Fraction(12, ra) - Fraction(12, rb) - Fraction(3, 60)
                td_frac = dp_ex * deta * detb * det_k3 * schur_ex
                td = int(td_frac.numerator)
                if (td & ((1 << 100) - 1)) == 0 and is_square(td):
                    hits.append((sc, pi, a, b, td, desc))

    hits.sort(key=lambda x: -x[0])
    seen_td = set()
    hm_pass = 0
    print(f"  {gname}: {len(hits)} exact-square + 2^100 cross-block hits above #1!", flush=True)
    for sc, pi, a, b, td, desc in hits:
        if td in seen_td: continue
        seen_td.add(td)
        Mp = pair_catalog[pi][3]
        G51 = np.full((51, 51), -1, dtype=np.int64)
        G51[:24, :24] = Mp - 1
        G51[24:36, 24:36] = blks[a][4] - 1
        G51[36:48, 36:48] = blks[b][4] - 1
        for r1 in range(48, 51):
            for r2 in range(48, 51):
                G51[r1, r2] = 51 if r1 == r2 else 3
        ok, fp = exact_hm_matrix(G51)
        print(f"    {sc:.12f} pair={desc} + ({blks[a][0]}, {blks[b][0]}) -> HM={'PASS!!' if ok else f'FAIL(p={fp})'}", flush=True)
        if ok: hm_pass += 1
    print(f"  {gname} TOTAL CROSS-BLOCK HM-PASS: {hm_pass} / {len(seen_td)}", flush=True)

search_cross("A_4", mul_A4())
search_cross("D_12", mul_Dn(6))
