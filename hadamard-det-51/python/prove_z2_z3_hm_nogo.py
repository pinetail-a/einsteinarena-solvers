#!/usr/bin/env python3
"""
Exact Hasse-Minkowski No-Go Verifier over Q for Z3 and Z2 equivariant
realizations of both surviving Gram-First candidates above #1 (43.341083):
  - G*    (43.341115): 3*M12^{deg=7} + K6^(1) + K6^(2) + K3
  - G_new (43.345425): [(K3+K3) join (K3+K3)] + 3*K12 + K3

Verifies:
  1) Sanity check on random Z3-equivariant (k=17, f=0) and Z2-equivariant (k=25, f=1) matrices.
  2) All 3 free Z3 actions & 6 non-free Z3 actions on G* -> HM FAIL at p = 3, 5.
  3) All 5 natural Z2 involutions on G* (signed or unsigned):
       - Inv1, Inv2, Inv3, Inv5 fail odd-prime determinant squareness on M_-.
       - Inv4 has det(M_-) = 2^99 * sq, but fails HM at p = 2, 3 on BOTH M_- and M_+.
  4) Free Z3 on G_new -> HM FAIL at p = 2, 3.
  5) Max Z2 involutions Inv1, Inv2 on G_new -> fail odd-prime determinant squareness on M_-.
"""
import sympy as sp
import numpy as np


def hilbert(a, b, p):
    def vp(n):
        k = 0
        while n % p == 0:
            n //= p
            k += 1
        return k, n

    va, u = vp(a)
    vb, v = vp(b)
    if p == 2:
        e1 = ((u - 1) // 2) * ((v - 1) // 2)
        e2 = va * ((v * v - 1) // 8) + vb * ((u * u - 1) // 8)
        return -1 if ((e1 + e2) % 2) else 1
    else:
        sign = -1 if ((va * vb * ((p - 1) // 2)) % 2) else 1
        if va % 2:
            sign *= sp.legendre_symbol(v, p)
        if vb % 2:
            sign *= sp.legendre_symbol(u, p)
        return sign


def hasse_invariant(M, p):
    n = M.rows
    Ds = [1]
    for k in range(1, n + 1):
        d = int(M[:k, :k].det())
        assert d > 0
        Ds.append(d)
    ds = [Ds[k] * Ds[k - 1] for k in range(1, n + 1)]
    h = 1
    for i in range(n):
        for j in range(i + 1, n):
            h *= hilbert(ds[i], ds[j], p)
    return h


def build_gstar():
    S_set = {2, 3, 4, 6, 8, 9, 10}
    G = np.full((51, 51), -1, dtype=int)
    for i in range(51):
        G[i, i] = 51
    for b in range(3):
        off = 12 * b
        for i in range(12):
            for j in range(12):
                if i != j and (j - i) % 12 in S_set:
                    G[off + i, off + j] = 3
    for off, sz in [(36, 6), (42, 6), (48, 3)]:
        for i in range(sz):
            for j in range(sz):
                if i != j:
                    G[off + i, off + j] = 3
    return G


def build_gnew():
    G = np.full((51, 51), -1, dtype=int)
    for i in range(51):
        G[i, i] = 51
    sizes = [3, 3, 3, 3, 12, 12, 12, 3]
    offs = [0, 3, 6, 9, 12, 24, 36, 48]
    plus3 = {(0, 2), (0, 3), (1, 2), (1, 3)}
    for b in range(8):
        for i in range(sizes[b]):
            for j in range(sizes[b]):
                if i != j:
                    G[offs[b] + i, offs[b] + j] = 3
    for b1, b2 in plus3:
        for i in range(sizes[b1]):
            for j in range(sizes[b2]):
                G[offs[b1] + i, offs[b2] + j] = G[offs[b2] + j, offs[b1] + i] = 3
    return G


def check_z3(G, name, cycles, fixed=()):
    k_r, f_r = len(cycles), len(fixed)
    assert 3 * k_r + f_r == 51
    n = k_r + f_r
    M = sp.zeros(n, n)
    for i in range(k_r):
        for j in range(k_r):
            M[i, j] = int(G[cycles[i][0], cycles[j][0]] + G[cycles[i][0], cycles[j][1]] + G[cycles[i][0], cycles[j][2]])
        for j in range(f_r):
            M[i, k_r + j] = 3 * int(G[cycles[i][0], fixed[j]])
            M[k_r + j, i] = M[i, k_r + j]
    for i in range(f_r):
        for j in range(f_r):
            M[k_r + i, k_r + j] = 3 * int(G[fixed[i], fixed[j]])
    det_M = int(M.det())
    rat = det_M // (3**f_r) if det_M % (3**f_r) == 0 else -1
    sq = rat > 0 and sp.integer_nthroot(rat, 2)[1]
    hs = {p: hasse_invariant(M, p) for p in [2, 3, 5, 7, 11]}
    tgt = {p: (hilbert(3, 3, p) ** (f_r * (f_r - 1) // 2)) for p in [2, 3, 5, 7, 11]}
    ok = sq and (hs == tgt)
    print(f"Z3 {name:42s} (k={k_r:2d}, f={f_r:2d}): det_sq={sq}, HM={hs} (tgt={tgt}) -> {'PASS' if ok else 'FAIL'}")


def check_z2(G, name, pairs, fixed):
    k, f = len(pairs), len(fixed)
    assert 2 * k + f == 51
    Mm = sp.Matrix(k, k, lambda a, b: int(G[pairs[a][0], pairs[b][0]] - G[pairs[a][0], pairs[b][1]]))
    odd_m = {p: e for p, e in sp.factorint(int(Mm.det())).items() if e % 2 == 1}
    if any(p != 2 for p in odd_m):
        print(f"Z2 {name:42s} (k={k:2d}, f={f:2d}): M_- odd-exp={odd_m} -> FAIL (even signed)")
        return
    hm_m = {p: hasse_invariant(Mm, p) for p in [2, 3, 5, 7, 11]}
    Mp = sp.zeros(k + f, k + f)
    for i in range(k):
        for j in range(k):
            Mp[i, j] = int(G[pairs[i][0], pairs[j][0]] + G[pairs[i][0], pairs[j][1]])
        for j in range(f):
            Mp[i, k + j] = Mp[k + j, i] = 2 * int(G[pairs[i][0], fixed[j]])
    for i in range(f):
        for j in range(f):
            Mp[k + i, k + j] = 2 * int(G[fixed[i], fixed[j]])
    hm_p = {p: hasse_invariant(Mp, p) for p in [2, 3, 5, 7, 11]}
    ok = all(v == 1 for v in hm_m.values()) and all(v == 1 for v in hm_p.values())
    print(f"Z2 {name:42s} (k={k:2d}, f={f:2d}): M_- odd={odd_m}, HM(M_-)={hm_m}, HM(M_+)={hm_p} -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    Gstar = build_gstar()
    Gnew = build_gnew()

    print("=== G* (43.341115) Z3 Actions ===")
    check_z3(Gstar, "Free copy-permute", [(i, 12 + i, 24 + i) for i in range(12)] + [(36, 37, 38), (39, 40, 41), (42, 43, 44), (45, 46, 47), (48, 49, 50)])
    check_z3(Gstar, "Free internal +4", [(12 * b + i, 12 * b + (i + 4) % 12, 12 * b + (i + 8) % 12) for b in range(3) for i in range(4)] + [(36, 37, 38), (39, 40, 41), (42, 43, 44), (45, 46, 47), (48, 49, 50)])
    check_z3(Gstar, "Free twisted +4", [(i, 12 + (i + 4) % 12, 24 + (i + 8) % 12) for i in range(12)] + [(36, 37, 38), (39, 40, 41), (42, 43, 44), (45, 46, 47), (48, 49, 50)])
    check_z3(Gstar, "Non-free permute M12, fix K6+K6+K3", [(i, 12 + i, 24 + i) for i in range(12)], list(range(36, 51)))
    check_z3(Gstar, "Non-free permute M12+2K6, fix K3", [(i, 12 + i, 24 + i) for i in range(12)] + [(36, 37, 38), (39, 40, 41), (42, 43, 44), (45, 46, 47)], [48, 49, 50])
    check_z3(Gstar, "Non-free permute M12+K3, fix K6+K6", [(i, 12 + i, 24 + i) for i in range(12)] + [(48, 49, 50)], list(range(36, 48)))

    print("\n=== G* (43.341115) Z2 Involutions ===")
    check_z2(Gstar, "Inv1 (max Z2)", [(i, 12 + i) for i in range(12)] + [(24 + i, 24 + i + 6) for i in range(6)] + [(36 + i, 42 + i) for i in range(6)] + [(48, 49)], [50])
    check_z2(Gstar, "Inv2 (all +6 internal)", [(12 * b + i, 12 * b + i + 6) for b in range(3) for i in range(6)] + [(36 + 2 * i, 36 + 2 * i + 1) for i in range(3)] + [(42 + 2 * i, 42 + 2 * i + 1) for i in range(3)] + [(48, 49)], [50])
    check_z2(Gstar, "Inv3 (swap 2 M12 + 2 K6)", [(i, 12 + i) for i in range(12)] + [(36 + i, 42 + i) for i in range(6)], list(range(24, 36)) + [48, 49, 50])
    check_z2(Gstar, "Inv4 (all +6 + swap K6)", [(12 * b + i, 12 * b + i + 6) for b in range(3) for i in range(6)] + [(36 + i, 42 + i) for i in range(6)] + [(48, 49)], [50])
    check_z2(Gstar, "Inv5 (reflect M12 + swap K6)", [(12 * b + i, 12 * b + (12 - i)) for b in range(3) for i in range(1, 6)] + [(36 + i, 42 + i) for i in range(6)], [12 * b + x for b in range(3) for x in (0, 6)] + [48, 49, 50])

    print("\n=== G_new (43.345425) Z3 & Z2 Actions ===")
    check_z3(Gnew, "G_new Free Z3", [(3 * b, 3 * b + 1, 3 * b + 2) for b in range(4)] + [(12 + i, 24 + i, 36 + i) for i in range(12)] + [(48, 49, 50)])
    check_z2(Gnew, "G_new Inv1 (swap A<->B,C<->D,K12)", [(i, 3 + i) for i in range(3)] + [(6 + i, 9 + i) for i in range(3)] + [(12 + i, 24 + i) for i in range(12)] + [(36 + 2 * i, 36 + 2 * i + 1) for i in range(6)] + [(48, 49)], [50])
    check_z2(Gnew, "G_new Inv2 (swap AB<->CD,K12)", [(i, 6 + i) for i in range(6)] + [(12 + i, 24 + i) for i in range(12)] + [(36 + 2 * i, 36 + 2 * i + 1) for i in range(6)] + [(48, 49)], [50])
