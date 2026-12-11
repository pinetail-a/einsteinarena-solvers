#!/usr/bin/env python3
"""
Ultra-fast exact Gram-first scan allowing {-5, -1, +3} off-diagonal entries!
Uses pure numpy FFT eigenvalues for block generation & branch-and-bound DFS,
and calls sympy.Matrix.det_bareis() + Witt-cancellation HM ONLY on candidates > #1!
"""
import math
import time
import itertools
from fractions import Fraction
import numpy as np
import sympy as sp

TARGET_SCORE = 43.34108292115729
TARGET_LOG10_DET = 2.0 * TARGET_SCORE

def sym_circulant_blocks_m5_fast(p, max_neg=None):
    """Fast vectorized FFT block generator (NO sympy calls yet!).
    Returns list of (ld_float, sc_float, r_sum, bits_tuple) sorted by ld descending.
    """
    half = p // 2
    ms = np.arange(p // 2 + 1)
    ks = np.arange(1, half + 1)
    wk = np.array([1.0 if (p % 2 == 0 and k == half) else 2.0 for k in ks])
    Cmat = np.cos(2.0 * np.pi * np.outer(ms, ks) / p) * wk[None, :]
    mult = np.array([1 if (m == 0 or (p % 2 == 0 and m == p // 2)) else 2 for m in ms], dtype=float)

    grid = np.array(list(itertools.product([-4, 0, 4], repeat=half)), dtype=np.int8)
    if max_neg is not None:
        grid = grid[np.sum(grid == -4, axis=1) <= max_neg]
    evals = 52.0 + grid.astype(float) @ Cmat.T
    pd_mask = np.all(evals > 1e-6, axis=1)
    grid = grid[pd_mask]
    evals = evals[pd_mask]
    if len(grid) == 0:
        return []
    r_sums = np.rint(evals[:, 0]).astype(int)
    lds = np.sum(np.log10(evals) * mult[None, :], axis=1)

    # Deduplicate by (r_sum, round(ld, 9))
    seen = {}
    for idx in range(len(grid)):
        ld = float(lds[idx])
        r = int(r_sums[idx])
        key = (r, round(ld, 9))
        if key not in seen:
            seen[key] = (ld, p / float(r), r, tuple(int(x) for x in grid[idx]))
    res = list(seen.values())
    res.sort(reverse=True, key=lambda x: x[0])
    return res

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
        pool.append((math.log10(d), float(sc), d, sc, f"cliques{part}", part))
    pool.sort(reverse=True, key=lambda x: x[0])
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

def build_circ_mat(bits, p):
    half = p // 2
    row = [0] * p
    row[0] = 52
    for k in range(1, half + 1):
        v = bits[k - 1]
        row[k] = v
        row[p - k] = v
    return sp.Matrix(p, p, lambda i, j: row[(j - i) % p])

def build_clique_mat(part):
    R = sum(part)
    M = sp.zeros(R, R)
    off = 0
    for m in part:
        for i in range(m):
            for j in range(m):
                M[off+i, off+j] = 52 if i == j else 4
        off += m
    return M

def scan_family(name, B, p, R, max_neg=None):
    t0 = time.time()
    blocks = sym_circulant_blocks_m5_fast(p, max_neg=max_neg)
    borders = build_border_pool(R)
    n_blk = len(blocks)
    # Precompute tightest possible upper bound on log10(det(B_i+J)) + log10(1 - sum sc)
    # Even tighter: for each block, we also have ld_eff = ld_i, and max_schur_ld from min_sc
    max_bd_ld = borders[0][0] if borders else 0.0
    min_blk_sc = min(x[1] for x in blocks)
    min_bd_sc = min(x[1] for x in borders) if borders else 0.0
    max_schur_ld = math.log10(max(1e-12, 1.0 - B * min_blk_sc - min_bd_sc))

    # Filter out blocks that can NEVER participate even with (B-1) copies of top block!
    top_ld = blocks[0][0]
    min_needed_ld = TARGET_LOG10_DET - 1e-5 - (B - 1) * top_ld - max_bd_ld - max_schur_ld
    blocks = [b for b in blocks if b[0] >= min_needed_ld]
    n_blk = len(blocks)

    det_cache = {}
    def get_exact_block(bits, r):
        if bits not in det_cache:
            M = build_circ_mat(bits, p)
            det_cache[bits] = (int(M.det_bareis()), Fraction(p, r), M)
        return det_cache[bits]

    cand_above = 0
    sq_hits = []
    chosen_idx = [0] * B
    has_m5_flags = [(-4 in b[3]) for b in blocks]

    def dfs(depth, start_idx, cur_ld, cur_scf, has_m5):
        nonlocal cand_above
        rem = B - depth
        if rem == 0:
            if not has_m5:
                return
            max_schur_here = math.log10(max(1e-12, 1.0 - cur_scf - min_bd_sc))
            for bd_ld, bd_scf, bd_det, bd_sc, bd_name, bd_part in borders:
                if cur_ld + bd_ld + max_schur_here <= TARGET_LOG10_DET - 1e-6:
                    break
                schur_f = 1.0 - cur_scf - bd_scf
                if schur_f <= 1e-9:
                    continue
                if cur_ld + bd_ld + math.log10(schur_f) <= TARGET_LOG10_DET - 1e-6:
                    continue
                # Exact check!
                cur_det = 1
                cur_sc = Fraction(0)
                for idx in chosen_idx:
                    d_i, sc_i, _ = get_exact_block(blocks[idx][3], blocks[idx][2])
                    cur_det *= d_i
                    cur_sc += sc_i
                schur = Fraction(1) - (cur_sc + bd_sc)
                if schur <= 0:
                    continue
                exact_det_frac = Fraction(cur_det * bd_det) * schur
                assert exact_det_frac.denominator == 1
                exact_det = exact_det_frac.numerator
                score = 0.5 * math.log10(exact_det)
                if score <= TARGET_SCORE:
                    continue
                cand_above += 1
                if exact_det % (1 << 100) != 0:
                    continue
                isqrt_d = math.isqrt(exact_det)
                if isqrt_d * isqrt_d != exact_det:
                    continue
                sq_hits.append((score, exact_det, schur, [blocks[idx][3] for idx in chosen_idx], (bd_name, bd_part)))
            return
        # Note: if cur_scf already >= 1.0 - min_bd_sc - rem*min_blk_sc, skip
        if cur_scf + rem * min_blk_sc + min_bd_sc >= 1.0 - 1e-9:
            return
        # Suffix max_schur_ld using current cur_scf
        sc_ub = math.log10(max(1e-12, 1.0 - cur_scf - rem * min_blk_sc - min_bd_sc))
        for i in range(start_idx, n_blk):
            ld_i = blocks[i][0]
            if cur_ld + rem * ld_i + max_bd_ld + sc_ub <= TARGET_LOG10_DET - 1e-5:
                break
            chosen_idx[depth] = i
            dfs(depth + 1, i, cur_ld + ld_i, cur_scf + blocks[i][1], has_m5 or has_m5_flags[i])

    dfs(0, 0, 0.0, 0.0, False)
    dt = time.time() - t0
    print(f"[{name}] active_blks={n_blk} exact_evals={len(det_cache)} | >#1={cand_above} sq&2^100={len(sq_hits)} ({dt:.2f}s)", flush=True)
    hm_pass = 0
    seen_hits = set()
    for score, exact_det, schur, chosen_bits, (bd_name, bd_part) in sorted(sq_hits, reverse=True, key=lambda x: x[0]):
        hkey = (exact_det, bd_name, tuple(chosen_bits))
        if hkey in seen_hits:
            continue
        seen_hits.add(hkey)
        mats = [det_cache[b][2] for b in chosen_bits]
        if R > 0:
            mats.append(build_clique_mat(bd_part))
        failed = check_hm_witt(mats, schur)
        status = "HM_PASS!!" if not failed else f"HM_FAIL(p={failed})"
        if not failed:
            hm_pass += 1
        print(f"  HIT score={score:.12f} (+{score-TARGET_SCORE:.6f}) border={bd_name} blks={chosen_bits} -> {status}", flush=True)
    if sq_hits:
        print(f"  => {name}: {hm_pass}/{len(seen_hits)} HM survivors", flush=True)

def main():
    scan_family("3x17    (Z_17, {-5,-1,+3})", 3, 17, 0)
    scan_family("3x16+B3 (Z_16, {-5,-1,+3})", 3, 16, 3)
    scan_family("3x15+B6 (Z_15, {-5,-1,+3})", 3, 15, 6)
    scan_family("3x13+B12(Z_13, {-5,-1,+3})", 3, 13, 12)
    scan_family("4x12+B3 (Z_12, {-5,-1,+3})", 4, 12, 3)
    scan_family("4x11+B7 (Z_11, {-5,-1,+3})", 4, 11, 7)
    scan_family("5x10+K1 (Z_10, {-5,-1,+3})", 5, 10, 1)

if __name__ == "__main__":
    main()
