import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
import time

# 1. Exact Hasse-Minkowski check for 16-pair + 19-fixed Z_2 involution on G*!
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

pairs = [(i, i+6) for i in range(6)] + [(12+i, 12+i+6) for i in range(6)] + [(36,37), (38,39), (42,43), (44,45)]
fixed = list(range(24, 36)) + [40, 41, 46, 47, 48, 49, 50]
assert len(pairs) == 16 and len(fixed) == 19

# Check G_- = 48 I_16
Gm = np.array([[G[a, c] - G[a, d] for c, d in pairs] for a, b in pairs], dtype=int)
assert np.array_equal(Gm, 48 * np.eye(16, dtype=int)), "G_- not 48 I_16!"
print("Confirmed: G_- == 48 * I_16 exactly!")

# Build H_+ (35x35) congruent to diag(I_16, 2 I_19)
Hp = np.zeros((35, 35), dtype=int)
for p1, (a, b) in enumerate(pairs):
    for p2, (c, d) in enumerate(pairs):
        Hp[p1, p2] = G[a, c] + G[a, d]
for p1, (a, b) in enumerate(pairs):
    for f1, f in enumerate(fixed):
        Hp[p1, 16+f1] = 2 * G[a, f]
        Hp[16+f1, p1] = 2 * G[a, f]
for f1, r1 in enumerate(fixed):
    for f2, r2 in enumerate(fixed):
        Hp[16+f1, 16+f2] = 2 * G[r1, r2]

def hasse_ok(G_int, target_diag):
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
        if h_inv(D, p) != h_inv(target_diag, p):
            return False, p
    return True, None

ok, fp = hasse_ok(Hp, [Fraction(1)]*16 + [Fraction(2)]*19)
print(f"H_+ (35x35) Hasse-Minkowski vs diag(I_16, 2 I_19): {'PASS!!' if ok else f'FAIL(p={fp})'}")

# 2. Count valid Z_2-invariant border columns (u, u, d) in {+-1}^51 with x^T G^{-1} x == 1!
# Here M12_0 and M12_1 are shift6-invariant (13 unique (s,q) pairs), M12_2 is FREE (87 unique (s,q) pairs),
# K_6_0 and K_6_1 have 2 pairs + 2 fixed -> any even sum in {-6,-4,-2,0,2,4,6}, K_3 in {-3,-1,1,3}!
M12 = sp.zeros(12, 12)
for i in range(12):
    for j in range(12):
        if i == j: M12[i, j] = 52
        elif (j - i) % 12 in S: M12[i, j] = 4
M12_inv = M12.inv()
den12 = 1
for v in M12_inv: den12 = sp.ilcm(den12, v.q)
M12_inv_int = np.array([[int(M12_inv[i, j] * den12) for j in range(12)] for i in range(12)], dtype=np.int64)

b6 = ((np.arange(64)[:, None] >> np.arange(6)) & 1) * 2 - 1
x_sh6 = np.hstack([b6, b6])
sh6_pairs = sorted(set(zip(x_sh6.sum(axis=1).tolist(), np.einsum('ij,jk,ik->i', x_sh6, M12_inv_int, x_sh6).tolist())))

b12 = ((np.arange(4096)[:, None] >> np.arange(12)) & 1) * 2 - 1
all_pairs = sorted(set(zip(b12.sum(axis=1).tolist(), np.einsum('ij,jk,ik->i', b12, M12_inv_int, b12).tolist())))

alpha = Fraction(1) - Fraction(36, 80) - Fraction(3, 60) - Fraction(6, 72) - Fraction(6, 72)
alpha_f = float(alpha)

k6_all = [(s, Fraction(6, 48) - Fraction(s*s, 12*72), Fraction(s, 72)) for s in range(-6, 7, 2)]
k3_all = [(s, Fraction(3, 48) - Fraction(s*s, 12*60), Fraction(s, 60)) for s in (-3, -1, 1, 3)]
sh_opts = [(s, q/den12, s/80.0, Fraction(q, den12), Fraction(s, 80), q) for s, q in sh6_pairs]
al_opts = [(s, q/den12, s/80.0, Fraction(q, den12), Fraction(s, 80), q) for s, q in all_pairs]

# Enumerate valid Z_2-invariant border columns
inv_profs = set()
for i in range(len(sh_opts)):
    s1, q1f, w1f, q1x, w1x, q1n = sh_opts[i]
    for j in range(i, len(sh_opts)):
        s2, q2f, w2f, q2x, w2x, q2n = sh_opts[j]
        for s3, q3f, w3f, q3x, w3x, q3n in al_opts:
            qf123 = q1f + q2f + q3f
            if qf123 > 1.0 + 1e-6: continue
            wf123 = w1f + w2f + w3f
            for sk1, qk1, wk1 in k6_all:
                for sk2, qk2, wk2 in k6_all:
                    if sk2 < sk1: continue
                    for s3c, q3c, w3c in k3_all:
                        wf = wf123 + float(wk1 + wk2 + w3c)
                        if abs(qf123 + float(qk1 + qk2 + q3c) + (wf*wf)/alpha_f - 1.0) < 1e-6:
                            wx = w1x + w2x + w3x + wk1 + wk2 + w3c
                            if q1x + q2x + q3x + qk1 + qk2 + q3c + (wx*wx)/alpha == 1:
                                p1 = (tuple(sorted([(s1, q1n), (s2, q2n)])), (s3, q3n), (sk1, sk2), s3c)
                                p2 = (tuple(sorted([(-s1, q1n), (-s2, q2n)])), (-s3, q3n), (-sk2, -sk1), -s3c)
                                inv_profs.add(min(p1, p2))

print(f"Valid 16-pair+19-fixed Z_2-invariant border column profiles (up to sign): {len(inv_profs)}")
for pr in sorted(inv_profs)[:15]:
    print(" ", pr)
