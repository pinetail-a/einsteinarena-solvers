#!/usr/bin/env python3
"""
Fast exact Gram-first scan for ALL unexplored group orders on n=51:
  - Order 13: 3x13 + B_12 (Z_13, 14 unique sym circulant blocks)
  - Order 11: 4x11 + B_7  (Z_11, 8 unique sym circulant blocks)
  - Order 10: 5x10 + K_1  (Z_10, 20 unique; D_10, 20 unique)
  - Order 9:  5x9  + B_6  (Z_9, 8 unique; Z_3^2, 5 unique)
  - Order 7:  7x7  + B_2  (Z_7, 4 unique)
  - Order 5:  10x5 + K_1  (Z_5, 3 unique)

Uses exact Witt-cancellation identity for Hasse-Minkowski:
  G + <1>  ~_Q  (B_1+J) + ... + (B_k+J) + <1 - sum 1^T (B_i+J)^{-1} 1>
so LDL^T only runs on each small block (size <= 13)!
"""
import math
import time
import itertools
from fractions import Fraction
import sympy as sp

TARGET_SCORE = 43.34108292115729
TARGET_LOG10_DET = 2.0 * TARGET_SCORE  # 86.68216584231458

def sym_circulant_blocks(p):
    half = p // 2
    seen = {}
    for bits in itertools.product([0, 1], repeat=half):
        row = [0] * p
        row[0] = 52
        for k in range(1, half + 1):
            val = 4 * bits[k - 1]
            row[k] = val
            row[p - k] = val
        M = sp.Matrix(p, p, lambda i, j: row[(j - i) % p])
        r = sum(row)
        d = int(M.det_bareis())
        if d <= 0:
            continue
        sc = Fraction(p, r)
        key = (d, sc)
        if key not in seen:
            seen[key] = (bits, d, sc, row)
    return list(seen.values())

def z3xz3_blocks():
    elems = [(a, b) for a in range(3) for b in range(3)]
    pairs = [((0,1),(0,2)), ((1,0),(2,0)), ((1,1),(2,2)), ((1,2),(2,1))]
    seen = {}
    for bits in itertools.product([0, 1], repeat=4):
        s = set()
        for bit, (u, v) in zip(bits, pairs):
            if bit:
                s.add(u); s.add(v)
        M = sp.Matrix(9, 9, lambda i, j: 52 if i == j else (4 if ((elems[j][0]-elems[i][0])%3, (elems[j][1]-elems[i][1])%3) in s else 0))
        r = 52 + 8 * sum(bits)
        d = int(M.det_bareis())
        if d <= 0:
            continue
        sc = Fraction(9, r)
        key = (d, sc)
        if key not in seen:
            seen[key] = (bits, d, sc, M)
    return list(seen.values())

def d10_blocks():
    def mul(a, b):
        if a < 5 and b < 5: return (a + b) % 5
        if a < 5 and b >= 5: return 5 + (b - 5 - a) % 5
        if a >= 5 and b < 5: return 5 + (a - 5 + b) % 5
        return (b - a) % 5
    def inv(a):
        return (5 - a) % 5 if a < 5 else a
    gens = [(1, 4), (2, 3), (5,), (6,), (7,), (8,), (9,)]
    seen = {}
    for bits in itertools.product([0, 1], repeat=7):
        S = set()
        for bit, g in zip(bits, gens):
            if bit:
                S.update(g)
        M = sp.Matrix(10, 10, lambda i, j: 52 if i == j else (4 if mul(inv(i), j) in S else 0))
        r = 52 + 4 * len(S)
        d = int(M.det_bareis())
        if d <= 0:
            continue
        sc = Fraction(10, r)
        key = (d, sc)
        if key not in seen:
            seen[key] = (bits, d, sc, M)
    return list(seen.values())

def clique_block_info(sizes):
    d = 1
    sc = Fraction(0)
    for m in sizes:
        d *= (48 ** (m - 1)) * (48 + 4 * m)
        sc += Fraction(m, 48 + 4 * m)
    return d, sc

def build_border_pool(R):
    def partitions(n, max_v=None):
        if max_v is None: max_v = n
        if n == 0:
            yield ()
            return
        for first in range(min(n, max_v), 0, -1):
            for rest in partitions(n - first, first):
                yield (first,) + rest
    pool = []
    for part in partitions(R):
        d, sc = clique_block_info(part)
        pool.append((f"cliques{part}", d, sc, part))
    if R == 12:
        d_m12 = 84 * (60**2) * (48**8) * 36
        pool.append(("M12_deg8", d_m12, Fraction(12, 84), "M12_deg8"))
        row = [52 if k == 0 else (4 if k in {2,3,4,6,8,9,10} else 0) for k in range(12)]
        M_gstar = sp.Matrix(12, 12, lambda i, j: row[(j - i) % 12])
        pool.append(("CayZ12_gstar", int(M_gstar.det_bareis()), Fraction(12, sum(row)), "CayZ12_gstar"))
    return pool

def hilbert_symbol(a, b, p):
    def strip_p(x, p):
        v = 0
        while x % p == 0:
            x //= p
            v += 1
        return v, x
    va, ua = strip_p(a, p)
    vb, ub = strip_p(b, p)
    va %= 2; vb %= 2
    if p > 2:
        res = 1
        if va and vb and (p % 4) == 3:
            res = -res
        if va:
            res *= sp.legendre_symbol(ub, p)
        if vb:
            res *= sp.legendre_symbol(ua, p)
        return int(res)
    else:
        e = ((ua - 1) // 2) * ((ub - 1) // 2)
        if va:
            e += (ub * ub - 1) // 8
        if vb:
            e += (ua * ua - 1) // 8
        return -1 if (e % 2) else 1

def squarefree_part(frac):
    fac_n = sp.factorint(frac.numerator)
    fac_d = sp.factorint(frac.denominator)
    sf = 1
    ps = set()
    for pr in set(fac_n) | set(fac_d):
        if (fac_n.get(pr, 0) + fac_d.get(pr, 0)) % 2 == 1:
            sf *= pr
            ps.add(pr)
    return sf, ps

def block_ldlt_diag(M):
    n = M.shape[0]
    A = [[Fraction(int(M[i, j])) for j in range(n)] for i in range(n)]
    diag = []
    for i in range(n):
        piv = A[i][i]
        assert piv > 0
        diag.append(piv)
        inv_piv = Fraction(1) / piv
        for j in range(i + 1, n):
            if A[j][i] != 0:
                f = A[j][i] * inv_piv
                for k in range(j, n):
                    val = A[j][k] - f * A[i][k]
                    A[j][k] = val
                    A[k][j] = val
    return diag

def check_hm_witt(blocks_MpJ, schur_frac):
    """Exact Hasse-Minkowski via Witt cancellation:
    G + <1> ~_Q (B_1+J) + ... + (B_k+J) + <schur_frac>.
    """
    d_ints = []
    primes = {2}
    for M in blocks_MpJ:
        for d in block_ldlt_diag(M):
            sf, ps = squarefree_part(d)
            d_ints.append(sf)
            primes.update(ps)
    sf, ps = squarefree_part(schur_frac)
    d_ints.append(sf)
    primes.update(ps)

    failed = []
    m = len(d_ints)
    for p in sorted(primes):
        cp = 1
        for i in range(m):
            for j in range(i + 1, m):
                cp *= hilbert_symbol(d_ints[i], d_ints[j], p)
        if cp != 1:
            failed.append(p)
    return failed

def build_matrix_from_desc(desc, p):
    if isinstance(desc, tuple) and len(desc) == 4:
        _, _, _, row_or_M = desc
        if isinstance(row_or_M, sp.Matrix):
            return row_or_M
        return sp.Matrix(p, p, lambda i, j: row_or_M[(j - i) % p])
    elif isinstance(desc, tuple):
        R = sum(desc)
        M = sp.zeros(R, R)
        off = 0
        for m in desc:
            for i in range(m):
                for j in range(m):
                    M[off+i, off+j] = 52 if i == j else 4
            off += m
        return M
    elif desc == "M12_deg8":
        M = sp.zeros(12, 12)
        for i in range(12):
            bi = i // 3
            for j in range(12):
                bj = j // 3
                if i == j:
                    M[i, j] = 52
                elif bi == bj or (bi in (0,1) and bj in (2,3)) or (bi in (2,3) and bj in (0,1)):
                    M[i, j] = 4
        return M
    elif desc == "CayZ12_gstar":
        row = [52 if k == 0 else (4 if k in {2,3,4,6,8,9,10} else 0) for k in range(12)]
        return sp.Matrix(12, 12, lambda i, j: row[(j - i) % 12])
    raise ValueError(desc)

def scan_family(name, B, p, R, blocks, borders):
    t0 = time.time()
    blk_data = sorted(
        [(math.log10(b[1]), float(b[2]), b[1], b[2], b) for b in blocks],
        reverse=True, key=lambda x: x[0]
    )
    bd_data = sorted(
        [(math.log10(bd[1]), float(bd[2]), bd[1], bd[2], bd[0], bd[3]) for bd in borders],
        reverse=True, key=lambda x: x[0]
    )
    n_blk = len(blk_data)
    max_bd_ld = bd_data[0][0]
    min_blk_sc = min(x[1] for x in blk_data)
    min_bd_sc = min(x[1] for x in bd_data)
    max_schur_ld = math.log10(max(1e-12, 1.0 - B * min_blk_sc - min_bd_sc))

    checked = 0
    above_1 = 0
    sq_hits = []
    chosen_idx = [0] * B

    def dfs(depth, start_idx, cur_ld, cur_scf):
        nonlocal checked, above_1
        rem = B - depth
        if rem == 0:
            max_schur_here = math.log10(max(1e-12, 1.0 - cur_scf - min_bd_sc))
            for bd_ld, bd_scf, bd_det, bd_sc, bd_name, bd_desc in bd_data:
                if cur_ld + bd_ld + max_schur_here <= TARGET_LOG10_DET - 1e-7:
                    break
                checked += 1
                schur_f = 1.0 - cur_scf - bd_scf
                if schur_f <= 0.0:
                    continue
                if cur_ld + bd_ld + math.log10(schur_f) <= TARGET_LOG10_DET - 1e-7:
                    continue
                cur_det = 1
                cur_sc = Fraction(0)
                for idx in chosen_idx:
                    cur_det *= blk_data[idx][2]
                    cur_sc += blk_data[idx][3]
                schur = Fraction(1) - (cur_sc + bd_sc)
                if schur <= 0:
                    continue
                exact_det_frac = Fraction(cur_det * bd_det) * schur
                assert exact_det_frac.denominator == 1
                exact_det = exact_det_frac.numerator
                score = 0.5 * math.log10(exact_det)
                if score <= TARGET_SCORE:
                    continue
                above_1 += 1
                if exact_det % (1 << 100) != 0:
                    continue
                isqrt_d = math.isqrt(exact_det)
                if isqrt_d * isqrt_d != exact_det:
                    continue
                sq_hits.append((score, exact_det, schur, [blk_data[idx][4] for idx in chosen_idx], (bd_name, bd_desc)))
            return
        for i in range(start_idx, n_blk):
            ld_i = blk_data[i][0]
            if cur_ld + rem * ld_i + max_bd_ld + max_schur_ld <= TARGET_LOG10_DET - 1e-6:
                break
            chosen_idx[depth] = i
            dfs(depth + 1, i, cur_ld + ld_i, cur_scf + blk_data[i][1])

    dfs(0, 0, 0.0, 0.0)
    dt = time.time() - t0
    print(f"[{name}] B={B} p={p} R={R} | uniq_blks={n_blk} borders={len(borders)} | checked={checked} >#1={above_1} sq&2^100={len(sq_hits)} ({dt:.2f}s)", flush=True)
    hm_pass = 0
    for score, exact_det, schur, chosen, (bd_name, bd_desc) in sorted(sq_hits, reverse=True, key=lambda x: x[0]):
        mats = [build_matrix_from_desc(c, p) for c in chosen] + [build_matrix_from_desc(bd_desc, p)]
        failed = check_hm_witt(mats, schur)
        status = "HM_PASS!!" if not failed else f"HM_FAIL(p={failed})"
        if not failed:
            hm_pass += 1
        bits_str = [c[0] for c in chosen]
        print(f"  HIT score={score:.12f} (+{score-TARGET_SCORE:.6f}) border={bd_name} blks={bits_str} -> {status}", flush=True)
    if sq_hits:
        print(f"  => {name}: {hm_pass}/{len(sq_hits)} HM survivors", flush=True)

def main():
    families = [
        ("3x13+B12 (Z_13)", 3, 13, 12, sym_circulant_blocks(13), build_border_pool(12)),
        ("4x11+B7  (Z_11)", 4, 11, 7,  sym_circulant_blocks(11), build_border_pool(7)),
        ("5x10+K1  (Z_10)", 5, 10, 1,  sym_circulant_blocks(10), build_border_pool(1)),
        ("5x10+K1  (D_10)", 5, 10, 1,  d10_blocks(),             build_border_pool(1)),
        ("5x9+B6   (Z_9)",  5, 9,  6,  sym_circulant_blocks(9),  build_border_pool(6)),
        ("5x9+B6   (Z_3^2)",5, 9,  6,  z3xz3_blocks(),           build_border_pool(6)),
        ("7x7+B2   (Z_7)",  7, 7,  2,  sym_circulant_blocks(7),  build_border_pool(2)),
        ("10x5+K1  (Z_5)",  10, 5, 1,  sym_circulant_blocks(5),  build_border_pool(1)),
    ]
    for args in families:
        scan_family(*args)

if __name__ == "__main__":
    main()
