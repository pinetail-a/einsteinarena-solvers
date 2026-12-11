import numpy as np
import sympy as sp
import math
from math import gcd
from functools import reduce
from fractions import Fraction
import time

LOG10_TARGET = 43.34108292115729  # #1 kgrey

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

def hasse_ok(G_int):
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
    for p in sorted(pset):
        vals = []
        for d in D:
            num, den = d.numerator, d.denominator
            v = 0
            while num % p == 0: num //= p; v += 1
            while den % p == 0: den //= p; v -= 1
            u = (num * den) % 8 if p == 2 else (num * pow(den % p, p - 2, p)) % p
            vals.append((v % 2, u))
        prod, sv, su = 1, 0, 1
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

def partitions(n, max_parts=3, min_val=1):
    if n == 0: yield (); return
    if max_parts == 0: return
    for x in range(min_val, n + 1):
        for rest in partitions(n - x, max_parts - 1, x): yield (x,) + rest

# Build library of connected non-clique regular graphs (v <= 17)
# Store: (name, v, d, ld_H, det_H, adj_matrix)
graphs = []
seen_spec = set()

def add_graph(name, adj):
    v = len(adj)
    degs = adj.sum(axis=1)
    assert np.all(degs == degs[0])
    d = int(degs[0])
    if d == 0 or d == v - 1: return
    # Check connected
    vis = {0}; q = [0]
    while q:
        u = q.pop()
        for w in range(v):
            if adj[u, w] and w not in vis:
                vis.add(w); q.append(w)
    if len(vis) < v: return
    M = 52 * np.eye(v, dtype=int) + 4 * adj
    eigs = np.linalg.eigvalsh(M.astype(float))
    if np.any(eigs <= 0.5): return
    ld = float(np.sum(np.log10(eigs)))
    # Dedup by (v, d, round(ld, 9))
    key = (v, d, round(ld, 9))
    if key in seen_spec: return
    seen_spec.add(key)
    det_H = bareiss_det(M.tolist())
    graphs.append((name, v, d, ld, det_H, adj))

# 1. Circulants on v = 5..12 (all connected non-clique)
for v in range(5, 13):
    half = v // 2
    for mask in range(1, (1 << half) - 1):
        S_half = [s + 1 for s in range(half) if (mask >> s) & 1]
        if reduce(gcd, S_half + [v]) != 1: continue
        S = set()
        for s in S_half: S.add(s); S.add(v - s)
        adj = np.zeros((v, v), dtype=int)
        for i in range(v):
            for j in range(v):
                if (j - i) % v in S: adj[i, j] = 1
        add_graph(f"Cay(Z_{v},{S_half})", adj)

# 2. Classic non-circulant / SRG graphs: Petersen(10), complement of Petersen(10),
#    K_{k,k} (k=3..8), Crown(2k), Rook(3,3), Rook(4,4), Q_3(8), Q_4(16), Shrikhande(16), Clebsch(16),
#    K_2 x K_5 (prism), K_2 x K_6, K_3 x K_4, K_3 x K_5, Paley(13), Paley(17)
# Petersen(10)
pet = np.zeros((10, 10), dtype=int)
for i in range(5):
    pet[i, (i+1)%5] = pet[(i+1)%5, i] = 1
    pet[i, 5+i] = pet[5+i, i] = 1
    pet[5+i, 5+(i+2)%5] = pet[5+(i+2)%5, 5+i] = 1
add_graph("Petersen(10)", pet)
add_graph("CompPetersen(10)", 1 - np.eye(10, dtype=int) - pet)

# K_{k,k} and Crown(2k)
for k in range(3, 9):
    adj = np.zeros((2*k, 2*k), dtype=int)
    adj[:k, k:] = 1; adj[k:, :k] = 1
    add_graph(f"K_{k},{k}", adj)
    cr = adj.copy()
    for i in range(k): cr[i, k+i] = cr[k+i, i] = 0
    add_graph(f"Crown({2*k})", cr)

# Cartesian products K_a x K_b (Rook graphs & prisms)
for a, b in [(2, 4), (2, 5), (2, 6), (2, 7), (2, 8), (3, 3), (3, 4), (3, 5), (4, 4)]:
    v = a * b
    adj = np.zeros((v, v), dtype=int)
    for i in range(v):
        r1, c1 = i // b, i % b
        for j in range(v):
            r2, c2 = j // b, j % b
            if (r1 == r2) != (c1 == c2): adj[i, j] = 1
    add_graph(f"K_{a}xK_{b}", adj)
    add_graph(f"Comp(K_{a}xK_{b})", 1 - np.eye(v, dtype=int) - adj)

# Hypercubes Q_3, Q_4 and complements
for dim in (3, 4):
    v = 1 << dim
    adj = np.zeros((v, v), dtype=int)
    for i in range(v):
        for j in range(v):
            if bin(i ^ j).count('1') == 1: adj[i, j] = 1
    add_graph(f"Q_{dim}", adj)
    add_graph(f"Comp(Q_{dim})", 1 - np.eye(v, dtype=int) - adj)

# Shrikhande(16) and Clebsch(16)
shrik = np.zeros((16, 16), dtype=int)
sh_dirs = [(1,0),(3,0),(0,1),(0,3),(1,1),(3,3)]
for i in range(16):
    r1, c1 = i // 4, i % 4
    for dr, dc in sh_dirs:
        j = ((r1+dr)%4)*4 + ((c1+dc)%4)
        shrik[i, j] = 1
add_graph("Shrikhande(16)", shrik)
add_graph("Comp(Shrikhande)", 1 - np.eye(16, dtype=int) - shrik)

cleb = np.zeros((16, 16), dtype=int)
for i in range(16):
    for j in range(16):
        if bin(i ^ j).count('1') in (1, 4): cleb[i, j] = 1
add_graph("Clebsch(16)", cleb)
add_graph("Comp(Clebsch)", 1 - np.eye(16, dtype=int) - cleb)

# Paley(13), Paley(17)
for p in (13, 17):
    qr = {(x*x) % p for x in range(1, p)}
    adj = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(p):
            if (j - i) % p in qr: adj[i, j] = 1
    add_graph(f"Paley({p})", adj)

t0 = time.time()
print(f"Loaded {len(graphs)} distinct connected regular graphs.")

clique_cache = {}
for rem in range(0, 35):
    clique_cache[rem] = [(p, sum((c-1)*math.log10(48)+math.log10(48+4*c) for c in p), sum(c/(48+4*c) for c in p)) for p in partitions(rem, 3, 1)]

hits = []

# A. Single non-circulant graph m * H + cliques (for graphs with v >= 6, m >= 2)
for idx, (name, v, d, ld, det_H, adj) in enumerate(graphs):
    if name.startswith("Cay("): continue
    for m in range(2, 51 // v + 1):
        rem = 51 - m * v
        if rem > 34: continue
        q_H = m * v / (52 + 4 * d)
        for p, ld_c, q_c in clique_cache[rem]:
            fac = 1.0 - q_H - q_c
            if fac <= 1e-9: continue
            sc = 0.5 * (m * ld + ld_c + math.log10(fac))
            if sc > LOG10_TARGET + 1e-11:
                det_cl = 1
                for c in p: det_cl *= (48**(c-1))*(48+4*c)
                q_ex = sp.Rational(m * v, 52 + 4 * d) + sum(sp.Rational(c, 48 + 4*c) for c in p)
                det_G = sp.Integer(det_H)**m * sp.Integer(det_cl) * (1 - q_ex)
                if det_G.is_integer:
                    det_G = int(det_G)
                    if det_G > 0 and (det_G & ((1<<100)-1)) == 0:
                        rt = math.isqrt(det_G)
                        if rt * rt == det_G:
                            hits.append((0.5*math.log10(det_G), [(m, idx)], p, det_G))

# B. Two distinct graphs: m1 * H1 + m2 * H2 + cliques (m1 >= 2, m2 >= 2, m1*v1 + m2*v2 <= 51)
# Filter to graphs with highest ld/v ratio (top 60 graphs) for speed, or all if fast!
# Wait: 120 graphs -> ~7000 pairs -> with m1,m2 in {2,3} it's tiny!
ng = len(graphs)
for i in range(ng):
    n1, v1, d1, ld1, det1, _ = graphs[i]
    for j in range(i + 1, ng):
        n2, v2, d2, ld2, det2, _ = graphs[j]
        for m1 in (2, 3):
            for m2 in (2, 3):
                rem = 51 - m1 * v1 - m2 * v2
                if rem < 0 or rem > 25: continue
                q12 = m1 * v1 / (52 + 4 * d1) + m2 * v2 / (52 + 4 * d2)
                if q12 >= 1.0: continue
                base_ld = m1 * ld1 + m2 * ld2
                for p, ld_c, q_c in clique_cache[rem]:
                    fac = 1.0 - q12 - q_c
                    if fac <= 1e-9: continue
                    sc = 0.5 * (base_ld + ld_c + math.log10(fac))
                    if sc > LOG10_TARGET + 1e-11:
                        det_cl = 1
                        for c in p: det_cl *= (48**(c-1))*(48+4*c)
                        q_ex = sp.Rational(m1*v1, 52+4*d1) + sp.Rational(m2*v2, 52+4*d2) + sum(sp.Rational(c, 48+4*c) for c in p)
                        det_G = sp.Integer(det1)**m1 * sp.Integer(det2)**m2 * sp.Integer(det_cl) * (1 - q_ex)
                        if det_G.is_integer:
                            det_G = int(det_G)
                            if det_G > 0 and (det_G & ((1<<100)-1)) == 0:
                                rt = math.isqrt(det_G)
                                if rt * rt == det_G:
                                    hits.append((0.5*math.log10(det_G), [(m1, i), (m2, j)], p, det_G))

hits.sort(key=lambda x: x[0], reverse=True)
print(f"Scan done in {time.time()-t0:.2f}s! Exact-square+2^100 hits: {len(hits)}")

seen = set()
hm_pass = []
for sc, blocks, p, det_G in hits:
    key = (tuple((m, graphs[idx][1], graphs[idx][2]) for m, idx in blocks), p, det_G)
    if key in seen: continue
    seen.add(key)
    G51 = np.full((51, 51), -1, dtype=int)
    off = 0
    for m, idx in blocks:
        adj = graphs[idx][5]
        v = len(adj)
        for _ in range(m):
            for r in range(v):
                for c in range(v):
                    G51[off+r, off+c] = 51 if r == c else (3 if adj[r, c] else -1)
            off += v
    for c in p:
        for r in range(c):
            for cc in range(c):
                G51[off+r, off+cc] = 51 if r == cc else 3
        off += c
    ok, fp = hasse_ok(G51)
    desc = " + ".join(f"{m}x{graphs[idx][0]}" for m, idx in blocks) + (f" + K{p}" if p else "")
    if ok:
        hm_pass.append((sc, desc))
        print(f"  HM=PASS!! score={sc:.12f}  {desc}")
    else:
        if len(seen) <= 25:
            print(f"  HM=FAIL(p={fp:2d}) score={sc:.12f}  {desc}")

print(f"\nTOTAL UNIQUE CHECKED: {len(seen)}, TOTAL HM=PASS: {len(hm_pass)}")
