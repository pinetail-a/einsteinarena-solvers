import math, time
import numpy as np
import sympy as sp
from sympy.ntheory.residue_ntheory import legendre_symbol
from fractions import Fraction

TARGET = 43.34108292115729
TWO100 = 1 << 100
PRIMES = [1000000007, 1000000009, 1000000021, 1000000033, 1000000087,
          1000000093, 1000000097, 1000000103, 1000000123, 1000000181]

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

def hasse_minkowski_fast(parts, v_blocks, delta_mat):
    """Exact Hasse-Minkowski using exact block-reduction of untouched clique vertices!
    Inside each clique b with u_b untouched vertices:
      The orthogonal complement of 1_{u_b} gives (u_b - 1) eigenvalues equal to 48 (squarefree part = 3),
      and the remaining 1D vector 1_{u_b} has norm u_b and inner product 48*u_b + 3*u_b*(u_b-1) = u_b*(48 + 4*u_b - u_b)?
      Wait: in G = 48*I - J + 4*diag(J_{r_i}) + Delta:
      On u_b untouched vertices in block b, G_{uu} = 48*I_{u_b} + 3*J_{u_b}.
      Change basis on those u_b vertices to: v_0 = (1,...,1), and v_1 = (1,-1,0,...), v_2 = (1,1,-2,0,...), ..., v_{u_b-1}!
      Notice v_1..v_{u_b-1} are orthogonal to v_0 AND to ALL other vertices (since untouched vertices have identical off-block entries)!
      Their Gram matrix is 48 * diag(1*2, 2*3, ..., (u_b-1)*u_b), which is congruent over Q to:
      (u_b - 1) entries of 48? NO! Wait:
      In Q-congruence, v_j^T (48 I) v_j = 48 * j*(j+1)!
      And product of j*(j+1) for j=1..u_b-1 is (u_b-1)! * u_b! = u_b * ((u_b-1)!)^2, which is congruent to u_b!
      EVEN SIMPLER: Just do exact congruence on u_b untouched vertices:
      48 I_{u_b} + 3 J_{u_b} has exact orthogonal basis:
        v_j = (1,...,1, -j, 0,...) for j=1..u_b-1 -> norm^2 = 48 * j * (j+1)
        v_0 = (1,...,1) -> norm^2 = u_b * (48 + 3*u_b) (and off-block inner product with another block sum v_0' is -u_b*u_b', or +3*u_b with touched vertex in same block!).
      Even simpler: use exact Basis matrix P where P = [v_0 / 1, touched vertices] (size <= s + k <= 20!),
      and the untouched orthogonal complement gives exact diagonal entries [48 * j * (j+1) for j in range(1, u_b)]!
    """
    s = len(parts)
    touched_cnt = [0] * s
    for b in v_blocks:
        touched_cnt[b] += 1
    diag_ints = []
    # 1. Orthogonal complement of untouched vertices in each block
    for b in range(s):
        ub = parts[b] - touched_cnt[b]
        for j in range(1, ub):
            diag_ints.append(48 * j * (j + 1))
    # 2. Compressed basis: one vector (sum of untouched vertices) for each block with ub > 0, plus the k touched vertices
    comp_blocks = [b for b in range(s) if parts[b] - touched_cnt[b] > 0]
    nb = len(comp_blocks)
    k = len(v_blocks)
    m = nb + k
    # Build exact m x m Gram matrix Q = B^T G B
    Q = [[Fraction(0)] * m for _ in range(m)]
    # Block-block
    for i, bi in enumerate(comp_blocks):
        ui = parts[bi] - touched_cnt[bi]
        for j, bj in enumerate(comp_blocks):
            uj = parts[bj] - touched_cnt[bj]
            if i == j:
                Q[i][j] = Fraction(ui * (48 + 3 * ui)) # = 51*ui + 3*ui*(ui-1)
            else:
                Q[i][j] = Fraction(-ui * uj)
    # Block-touched
    for i, bi in enumerate(comp_blocks):
        ui = parts[bi] - touched_cnt[bi]
        for t in range(k):
            bt = v_blocks[t]
            val = 3 * ui if bt == bi else -ui
            Q[i][nb + t] = Q[nb + t][i] = Fraction(val)
    # Touched-touched
    for a in range(k):
        ba = v_blocks[a]
        for b in range(k):
            bb = v_blocks[b]
            if a == b:
                Q[nb + a][nb + b] = Fraction(51)
            else:
                base = 3 if ba == bb else -1
                Q[nb + a][nb + b] = Fraction(base + delta_mat[a][b])
    # Exact LDL^T on m x m (m <= 18 -> milliseconds!)
    for i in range(m):
        piv = Q[i][i]
        if piv <= 0: return False, "not_pd"
        diag_ints.append(piv.numerator * piv.denominator)
        inv_p = Fraction(1, 1) / piv
        for r in range(i + 1, m):
            if Q[r][i] != 0:
                fac = Q[r][i] * inv_p
                for c in range(r, m):
                    Q[r][c] -= fac * Q[i][c]
    # Factor out squares & collect primes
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
    # Verify total product is a square!
    tot_sf = 1
    for x in ints:
        g = math.gcd(tot_sf, x)
        tot_sf = (tot_sf // g) * (x // g)
    assert tot_sf == 1, f"Non-square total product {tot_sf}!"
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

def mod_det(M, p):
    k = len(M)
    A = [row[:] for row in M]
    det = 1
    for col in range(k):
        piv = col
        while piv < k and A[piv][col] == 0: piv += 1
        if piv == k: return 0
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = (p - det) % p
        pv = A[col][col]
        det = (det * pv) % p
        invp = pow(pv, p - 2, p)
        for r in range(col + 1, k):
            if A[r][col] != 0:
                fac = (A[r][col] * invp) % p
                Ar, Ac = A[r], A[col]
                for c in range(col + 1, k): Ar[c] = (Ar[c] - fac * Ac[c]) % p
    return det

def ehlich_params_mod(parts):
    s = len(parts)
    prod_val = 1
    for r in parts: prod_val *= (48 + 4 * r)
    num = prod_val
    for r in parts: num -= r * (prod_val // (48 + 4 * r))
    det0 = (48 ** (51 - s)) * num
    l10 = math.log10(det0) if det0 > 0 else -1e9
    alpha_f = num / prod_val
    idg_f = [1.0/48.0 - 1.0/(12.0*(48+4*r)) + 1.0/(alpha_f*(48+4*r)**2) for r in parts]
    ism_f = [-1.0/(12.0*(48+4*r)) + 1.0/(alpha_f*(48+4*r)**2) for r in parts]
    idf_f = [[1.0/(alpha_f*(48+4*ri)*(48+4*rj)) for rj in parts] for ri in parts]
    mod_tbl = []
    for p in PRIMES:
        d0_p = det0 % p
        inv_alpha = (prod_val % p) * pow(num % p, p - 2, p) % p
        inv48 = pow(48, p - 2, p)
        inv12 = pow(12, p - 2, p)
        invs = [pow((48 + 4 * r) % p, p - 2, p) for r in parts]
        idg_p = [(inv48 - inv12 * invs[i] + inv_alpha * invs[i] * invs[i]) % p for i in range(s)]
        ism_p = [(-inv12 * invs[i] + inv_alpha * invs[i] * invs[i]) % p for i in range(s)]
        idf_p = [[(inv_alpha * invs[i] * invs[j]) % p for j in range(s)] for i in range(s)]
        mod_tbl.append((p, d0_p, idg_p, ism_p, idf_p))
    return det0, l10, prod_val, num, idg_f, ism_f, idf_f, mod_tbl

def exact_det_perturbed(parts, det0, prod_val, num, v_blocks, delta_mat):
    alpha = Fraction(num, prod_val)
    inv_diag = [Fraction(1, 48) - Fraction(1, 12*(48+4*r)) + Fraction(1, 1)/(alpha*(48+4*r)**2) for r in parts]
    inv_same = [-Fraction(1, 12*(48+4*r)) + Fraction(1, 1)/(alpha*(48+4*r)**2) for r in parts]
    inv_diff = [[Fraction(1, 1)/(alpha*(48+4*ri)*(48+4*rj)) for rj in parts] for ri in parts]
    k = len(v_blocks)
    Ginv = [[inv_diag[v_blocks[a]] if a == b else (inv_same[v_blocks[a]] if v_blocks[a] == v_blocks[b] else inv_diff[v_blocks[a]][v_blocks[b]])
             for b in range(k)] for a in range(k)]
    M = [[Fraction(1 if a == b else 0) + sum(Ginv[a][c] * delta_mat[c][b] for c in range(k) if delta_mat[c][b] != 0)
          for b in range(k)] for a in range(k)]
    detM = Fraction(1)
    for col in range(k):
        piv = col
        while piv < k and M[piv][col] == 0: piv += 1
        if piv == k: return 0
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            detM = -detM
        p = M[col][col]
        detM *= p
        for r in range(col + 1, k):
            if M[r][col] != 0:
                fac = M[r][col] / p
                for c in range(col + 1, k): M[r][c] -= fac * M[col][c]
    res = det0 * detM
    assert res.denominator == 1
    return res.numerator

def gen_partitions(n, max_part, min_parts, max_parts, cur=[]):
    if n == 0:
        if len(cur) >= min_parts: yield tuple(cur)
        return
    if len(cur) == max_parts: return
    rem_slots = max_parts - len(cur)
    start = min(n, max_part)
    if start * rem_slots < n: return
    for x in range(start, 0, -1):
        if x * rem_slots < n: break
        yield from gen_partitions(n - x, x, min_parts, max_parts, cur + [x])

t0 = time.time()
good_parts = []
for s in range(4, 12):
    for p in gen_partitions(51, 18, s, s):
        s_len = len(p)
        prod_val = 1
        for r in p: prod_val *= (48 + 4 * r)
        num = prod_val
        for r in p: num -= r * (prod_val // (48 + 4 * r))
        det0 = (48 ** (51 - s_len)) * num
        if det0 > 0 and 0.5 * math.log10(det0) > 43.341:
            good_parts.append((0.5 * math.log10(det0), p))
good_parts.sort(reverse=True)
print(f"Found {len(good_parts)} Ehlich partitions > 43.341 in {time.time()-t0:.2f}s (scanning top 1000)", flush=True)

hits = []
checked = 0

def test_cand(parts, params, desc, v_blocks, delta_mat):
    global checked
    checked += 1
    det0, l10, prod_val, num, idg_f, ism_f, idf_f, mod_tbl = params
    k = len(v_blocks)
    for (p, d0_p, idg_p, ism_p, idf_p) in mod_tbl:
        M = [[0]*k for _ in range(k)]
        for a in range(k):
            ba = v_blocks[a]
            for b in range(k):
                s = 1 if a == b else 0
                for c in range(k):
                    dc = delta_mat[c][b]
                    if dc != 0:
                        gac = idg_p[ba] if a == c else (ism_p[ba] if ba == v_blocks[c] else idf_p[ba][v_blocks[c]])
                        s += gac * dc
                M[a][b] = s % p
        dm_p = (d0_p * mod_det(M, p)) % p
        if dm_p != 0 and pow(dm_p, (p - 1) >> 1, p) != 1:
            return
    Ginv = np.empty((k, k), dtype=np.float64)
    for a in range(k):
        ba = v_blocks[a]
        for b in range(k):
            bb = v_blocks[b]
            Ginv[a, b] = idg_f[ba] if a == b else (ism_f[ba] if ba == bb else idf_f[ba][bb])
    detM_f = np.linalg.det(np.eye(k) + Ginv @ np.array(delta_mat, dtype=np.float64))
    if detM_f <= 0 or 0.5 * (l10 + math.log10(detM_f)) <= TARGET - 1e-9:
        return
    d = exact_det_perturbed(parts, det0, prod_val, num, v_blocks, delta_mat)
    if d > 0 and 0.5 * math.log10(d) > TARGET and d % TWO100 == 0 and is_square(d // TWO100):
        hits.append((0.5 * math.log10(d), parts, desc, v_blocks, delta_mat, d))

for sc_base, parts in good_parts[:1000]:
    params = ehlich_params_mod(parts)
    uniq = {}
    for idx, sz in enumerate(parts): uniq.setdefault(sz, []).append(idx)
    rep_blocks = [idxs[0] for sz, idxs in uniq.items()]
    pair_blocks = []
    sz_list = list(uniq.keys())
    for a_i, sza in enumerate(sz_list):
        if len(uniq[sza]) >= 2: pair_blocks.append((uniq[sza][0], uniq[sza][1]))
        for b_i in range(a_i + 1, len(sz_list)): pair_blocks.append((uniq[sza][0], uniq[sz_list[b_i]][0]))

    for bi in rep_blocks:
        sz = parts[bi]
        for m in range(1, min(5, sz // 2 + 1)):
            vb = [bi] * (2 * m)
            dm = [[0]*(2*m) for _ in range(2*m)]
            for e in range(m): dm[2*e][2*e+1] = dm[2*e+1][2*e] = -4
            test_cand(parts, params, f"del_match(b={bi},m={m})", vb, dm)
        for r in range(2, min(7, sz)):
            vb = [bi] * (r + 1)
            dm = [[0]*(r+1) for _ in range(r+1)]
            for t in range(1, r + 1): dm[0][t] = dm[t][0] = -4
            test_cand(parts, params, f"del_star(b={bi},r={r})", vb, dm)

    for bi, bj in pair_blocks:
        for m in range(1, min(5, parts[bi] + 1, parts[bj] + 1)):
            vb = [bi]*m + [bj]*m
            dm = [[0]*(2*m) for _ in range(2*m)]
            for e in range(m): dm[e][m+e] = dm[m+e][e] = 4
            test_cand(parts, params, f"add_match(b={bi},{bj},m={m})", vb, dm)
        for (u_b, v_b) in ([(bi, bj), (bj, bi)] if parts[bi] != parts[bj] else [(bi, bj)]):
            for r in range(2, min(7, parts[v_b] + 1)):
                vb = [u_b] + [v_b]*r
                dm = [[0]*(r+1) for _ in range(r+1)]
                for t in range(1, r + 1): dm[0][t] = dm[t][0] = 4
                test_cand(parts, params, f"add_star(u={u_b}->v={v_b},r={r})", vb, dm)
            for r1 in range(1, min(4, parts[v_b] + 1)):
                for r2 in range(1, min(4, parts[u_b])):
                    k = 1 + r1 + r2
                    vb = [u_b] + [v_b]*r1 + [u_b]*r2
                    dm = [[0]*k for _ in range(k)]
                    for t in range(1, 1 + r1): dm[0][t] = dm[t][0] = 4
                    for t in range(1 + r1, k): dm[0][t] = dm[t][0] = -4
                    test_cand(parts, params, f"swap_star(u={u_b},+r1={r1}@b{v_b},-r2={r2})", vb, dm)
        for a in (2, 3):
            for b in (2, 3):
                if a <= parts[bi] and b <= parts[bj]:
                    vb = [bi]*a + [bj]*b
                    dm = [[0]*(a+b) for _ in range(a+b)]
                    for u in range(a):
                        for v in range(b): dm[u][a+v] = dm[a+v][u] = 4
                    test_cand(parts, params, f"add_K{a},{b}(b={bi},{bj})", vb, dm)

print(f"\nDone in {time.time()-t0:.2f}s! Checked {checked} perturbed Ehlich Grams. Exact-square + 2^100 hits: {len(hits)}", flush=True)
hm_pass = []
for sc, parts, desc, vb, dm, d in sorted(hits, reverse=True):
    ok, fail_p = hasse_minkowski_fast(parts, vb, dm)
    print(f"  score={sc:.12f} parts={parts} {desc} -> HM={'PASS!!' if ok else f'FAIL(p={fail_p})'}", flush=True)
    if ok:
        hm_pass.append((sc, parts, desc, vb, dm))
print(f"\nTOTAL HM-PASSING PERTURBED EHLICH GRAMS ABOVE #1: {len(hm_pass)}", flush=True)
