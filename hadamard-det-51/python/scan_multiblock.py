import numpy as np
import sympy as sp
import math
import time

LOG10_TARGET = 43.34108292115729  # #1 kgrey

def bareiss_det(M):
    """Exact integer determinant via Bareiss algorithm in pure Python."""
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

t0 = time.time()
clique_cache = {}
for rem in range(0, 26):
    lst = []
    for p in partitions(rem, max_parts=4, min_val=1):
        ld_c = 0.0
        q_c = 0.0
        for c in p:
            ld_c += (c - 1) * math.log10(48) + math.log10(48 + 4*c)
            q_c += c / (48 + 4*c)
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
float_hits = 0

for m, v in pairs:
    rem = 51 - m * v
    if rem < 0 or rem > 25:
        continue
    half = v // 2
    if half > 12:
        continue
    cliques = clique_cache[rem]
    # Vectorized over all masks!
    n_masks = 1 << half
    # Build matrix of all first rows (n_masks, v)
    # Skip mask=0 (empty) and mask=n_masks-1 (complete graph)
    masks = np.arange(1, n_masks - 1, dtype=np.int32)
    if len(masks) == 0:
        continue
    rows = np.zeros((len(masks), v), dtype=np.float64)
    rows[:, 0] = 52.0
    for s in range(1, half + 1):
        bit = ((masks >> (s - 1)) & 1).astype(np.float64) * 4.0
        rows[:, s] += bit
        if v - s != s:
            rows[:, v - s] += bit
    # Compute rfft along axis 1
    eigs = np.fft.rfft(rows, axis=1).real
    # Filter positive eigenvalues
    valid = np.all(eigs > 0.5, axis=1)
    masks = masks[valid]
    rows = rows[valid]
    eigs = eigs[valid]
    if len(masks) == 0:
        continue
    # Multiplicities for rfft
    mult = np.full(eigs.shape[1], 2.0)
    mult[0] = 1.0
    if v % 2 == 0:
        mult[-1] = 1.0
    ld_H = np.sum(np.log10(eigs) * mult[None, :], axis=1)
    row_sums = rows.sum(axis=1)  # 52 + 4*d
    q_H = (m * v) / row_sums

    # Check against all cliques
    for p, ld_c, q_c in cliques:
        fac = 1.0 - q_H - q_c
        ok = fac > 1e-9
        if not np.any(ok):
            continue
        scores = np.full(len(masks), -1.0)
        scores[ok] = 0.5 * (m * ld_H[ok] + ld_c + np.log10(fac[ok]))
        cand_idx = np.where(scores > LOG10_TARGET + 1e-11)[0]
        for idx in cand_idx:
            float_hits += 1
            row_int = rows[idx].astype(int)
            d = (int(row_int.sum()) - 52) // 4
            det_H = exact_circulant_det(row_int)
            det_cliques = 1
            for c in p:
                det_cliques *= (48 ** (c - 1)) * (48 + 4 * c)
            # 1 - m*v/(52+4d) - sum c/(48+4c) as exact Rational
            q_ex = sp.Rational(m * v, 52 + 4 * d)
            for c in p:
                q_ex += sp.Rational(c, 48 + 4 * c)
            det_G = sp.Integer(det_H)**m * sp.Integer(det_cliques) * (1 - q_ex)
            if not det_G.is_integer:
                continue
            det_G = int(det_G)
            if det_G <= 0:
                continue
            # Check 2^100 | det_G and perfect square
            if (det_G & ((1 << 100) - 1)) != 0:
                continue
            rt = math.isqrt(det_G)
            if rt * rt != det_G:
                continue
            S_half = [s for s in range(1, half + 1) if (int(masks[idx]) >> (s - 1)) & 1]
            # Exact log10
            exact_score = 0.5 * math.log10(det_G)
            if exact_score > LOG10_TARGET + 1e-12:
                hits.append((exact_score, m, v, S_half, p, det_G, det_H))

hits.sort(reverse=True)
seen = set()
uniq = []
for h in hits:
    key = (h[1], h[2], h[4], h[5])
    if key not in seen:
        seen.add(key)
        uniq.append(h)

print(f"Done in {time.time()-t0:.2f}s! float_hits={float_hits}, unique exact-square+2^100 hits={len(uniq)}")
for score, m, v, S_half, p, det_G, det_H in uniq:
    print(f"  score={score:.12f}  {m}xCay(Z_{v},{S_half}) + K{p}  det_H={sp.factorint(det_H)}")
