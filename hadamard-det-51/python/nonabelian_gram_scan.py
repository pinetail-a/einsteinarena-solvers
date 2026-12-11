import math, time, json
import numpy as np
import sympy as sp
from sympy.functions.combinatorial.numbers import legendre_symbol
from fractions import Fraction
from itertools import product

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
    # Exact LDL over Q for a 51x51 integer matrix (used ONLY for the very few candidates beating #1 with square det!)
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
    if tot != 1:
        return False, f"not_sq({tot})"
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

# ==============================================================================
# PART 1: Non-Abelian Group Cayley Blocks!
# For any finite group G of order m, build its multiplication table, find all
# inverse-closed subsets S (up to conjugacy/auto? For m=12,16 let's enumerate ALL
# symmetric Cayley graphs where |inv-pairs| + |involutions| <= 12!).
# Notice for a block-diagonal Gram G_51 = diag(M_1, ..., M_t, K_r) - J_51:
#   By Matrix Determinant Lemma:
#   det(G_51) = (prod_b det(M_b)) * det(M_border) * (1 - sum_b 1^T M_b^{-1} 1 - 1^T M_border^{-1} 1)
#   For ANY regular graph M_b (row sum r_b = 52 + 4*d_b):
#     1^T M_b^{-1} 1 = m / r_b !!
#   So det(G_51) depends ONLY on (det(M_b), d_b) of each Cayley block!!
# ==============================================================================

def build_group_cayley_catalog(name, mul_table):
    m = len(mul_table)
    # Find identity (0) and inverses
    inv = [0] * m
    for i in range(m):
        for j in range(m):
            if mul_table[i][j] == 0:
                inv[i] = j; break
    # Partition non-identity elements into involutions (inv[i]==i) and inverse pairs {i, inv[i]}
    orbs = []
    seen = {0}
    for i in range(1, m):
        if i in seen: continue
        if inv[i] == i:
            orbs.append((i,))
            seen.add(i)
        else:
            orbs.append((i, inv[i]))
            seen.add(i); seen.add(inv[i])
    n_orbs = len(orbs)
    # Deduplicate by (deg, exact_det_M) where M = 52*I + 4*A_S
    # To avoid 2^11 = 2048 sympy dets, compute float logdet + exact int det only for high-det or unique spectra!
    # Actually 2^11 = 2048 numpy slogdet takes 0.05s!
    best_by_deg_det = {}
    # Prebuild adjacency matrix for each orb
    orb_mats = []
    for orb in orbs:
        A = np.zeros((m, m), dtype=np.int64)
        for g in range(m):
            for s in orb:
                A[g, mul_table[g][s]] = 1
        orb_mats.append(A)

    # If n_orbs <= 12 (up to 4096 subsets), enumerate ALL!
    I_m = 52 * np.eye(m, dtype=np.int64)
    limit = 1 << n_orbs
    # Precompute for each deg: keep ALL distinct (det_int) whose log10(det) is within 0.03 of max for that deg!
    cands_by_deg = {}
    for mask in range(limit):
        M = I_m.copy()
        deg = 0
        for b in range(n_orbs):
            if (mask >> b) & 1:
                M += 4 * orb_mats[b]
                deg += len(orbs[b])
        sign, ld = np.linalg.slogdet(M.astype(float))
        if sign <= 0: continue
        l10 = ld / math.log(10)
        cands_by_deg.setdefault(deg, []).append((l10, mask))

    # Keep top distinct dets per deg (exact sympy det)
    unique_blocks = [] # (deg, det_int, l10, mask, M)
    seen_dd = set()
    for deg, lst in cands_by_deg.items():
        lst.sort(reverse=True)
        top_l10 = lst[0][0]
        # Keep everything within 0.025 of top_l10 for this deg, deduplicating by float l10 first
        seen_f = set()
        for l10, mask in lst:
            if l10 < top_l10 - 0.025: break
            fkey = round(l10, 9)
            if fkey in seen_f: continue
            seen_f.add(fkey)
            M = I_m.copy()
            for b in range(n_orbs):
                if (mask >> b) & 1: M += 4 * orb_mats[b]
            d_int = int(sp.Matrix(M.tolist()).det_bareis())
            if (deg, d_int) not in seen_dd:
                seen_dd.add((deg, d_int))
                unique_blocks.append((deg, d_int, math.log10(d_int), mask, M))
    print(f"  Group {name} (|G|={m}, {n_orbs} inv-orbs, {limit} subsets) -> {len(unique_blocks)} top distinct (deg, det) blocks", flush=True)
    return unique_blocks

# Build multiplication tables for non-abelian groups of order 12 and 16!
# 1. D_12 = <r, s | r^6=s^2=1, srs=r^-1>: index = 6*a + b (a in {0,1}, b in {0..5})
def mul_Dn(n):
    m = 2 * n
    tab = [[0]*m for _ in range(m)]
    for a1 in range(2):
        for b1 in range(n):
            for a2 in range(2):
                for b2 in range(n):
                    # (s^a1 r^b1)(s^a2 r^b2) = s^(a1^a2) r^(((-1)^a2)*b1 + b2)
                    a3 = a1 ^ a2
                    b3 = (((-1 if a2 else 1) * b1) + b2) % n
                    tab[n*a1 + b1][n*a2 + b2] = n*a3 + b3
    return tab

# 2. A_4 (even permutations of 0,1,2,3)
def mul_A4():
    from itertools import permutations
    elems = []
    for p in permutations(range(4)):
        inv_cnt = sum(1 for i in range(4) for j in range(i+1, 4) if p[i] > p[j])
        if inv_cnt % 2 == 0: elems.append(p)
    idx = {p: i for i, p in enumerate(elems)}
    m = len(elems)
    tab = [[0]*m for _ in range(m)]
    for i, p in enumerate(elems):
        for j, q in enumerate(elems):
            comp = tuple(p[q[k]] for k in range(4))
            tab[i][j] = idx[comp]
    return tab

# 3. Dic_3 = <a, x | a^6=1, x^2=a^3, x^-1 a x = a^-1>: index = 6*e + k
def mul_Dic(n): # order 4n; n=3 -> 12, n=4 -> Q_16 (order 16)
    m = 4 * n
    h = 2 * n
    tab = [[0]*m for _ in range(m)]
    for e1 in range(2):
        for k1 in range(h):
            for e2 in range(2):
                for k2 in range(h):
                    # (x^e1 a^k1)(x^e2 a^k2)
                    if e2 == 0:
                        e3, k3 = e1, (k1 + k2) % h
                    else:
                        if e1 == 0:
                            e3, k3 = 1, (-k1 + k2) % h
                        else:
                            # x a^k1 x a^k2 = x^2 a^(-k1 + k2) = a^(n - k1 + k2)
                            e3, k3 = 0, (n - k1 + k2) % h
                    tab[h*e1 + k1][h*e2 + k2] = h*e3 + k3
    return tab

# 4. SD_16 = <r, s | r^8=s^2=1, srs=r^3>: index = 8*a + b
def mul_SD16():
    tab = [[0]*16 for _ in range(16)]
    for a1 in range(2):
        for b1 in range(8):
            for a2 in range(2):
                for b2 in range(8):
                    a3 = a1 ^ a2
                    b3 = (((3 if a2 else 1) * b1) + b2) % 8
                    tab[8*a1 + b1][8*a2 + b2] = 8*a3 + b3
    return tab

# 5. D_8 x Z_2: index = 8*c + d8_idx
def mul_D8xZ2():
    d8 = mul_Dn(4)
    tab = [[0]*16 for _ in range(16)]
    for c1 in range(2):
        for x1 in range(8):
            for c2 in range(2):
                for x2 in range(8):
                    tab[8*c1 + x1][8*c2 + x2] = 8*(c1 ^ c2) + d8[x1][x2]
    return tab

print("=== PART 1: Non-Abelian Block-Diagonal Grams (4x12+3 and 3x16+3) ===", flush=True)
t0 = time.time()

# Order 12 groups: 4x12 + K_3 (border K_3: det(M_3)=48^2*60, 1^T M_3^{-1} 1 = 3/60 = 1/20)
# Wait: also allow K_2+K_1 or K_1+K_1+K_1? K_3 maximizes det! Let's check K_3 and 3*K_1.
# For 4x12 + K_3:
#   det(G_51) = d0*d1*d2*d3 * (48^2 * 60) * (1 - 12/r0 - 12/r1 - 12/r2 - 12/r3 - 3/60)
#   Notice r_b = 52 + 4*deg_b = 4*(13 + deg_b).
for gname, tab in [("A_4", mul_A4()), ("D_12", mul_Dn(6)), ("Dic_3", mul_Dic(3))]:
    blks = build_group_cayley_catalog(gname, tab)
    # Sort by l10 desc, check all 4-tuples (i<=j<=k<=l)
    blks.sort(key=lambda x: -x[2])
    n_b = len(blks)
    det_k3 = 48 * 48 * 60
    l10_k3 = math.log10(det_k3)
    top_l10 = blks[0][2]
    hits = []
    for i in range(n_b):
        di, deti, li, _, _ = blks[i]
        if li + 3 * top_l10 + l10_k3 < 2 * TARGET: break
        ri = 52 + 4 * di
        for j in range(i, n_b):
            dj, detj, lj, _, _ = blks[j]
            if li + lj + 2 * top_l10 + l10_k3 < 2 * TARGET: break
            rj = 52 + 4 * dj
            for k in range(j, n_b):
                dk, detk, lk, _, _ = blks[k]
                if li + lj + lk + top_l10 + l10_k3 < 2 * TARGET: break
                rk = 52 + 4 * dk
                for l in range(k, n_b):
                    dl, detl, ll, _, _ = blks[l]
                    rl = 52 + 4 * dl
                    schur_f = 1.0 - 12.0/ri - 12.0/rj - 12.0/rk - 12.0/rl - 3.0/60.0
                    if schur_f <= 0: continue
                    sc = 0.5 * (li + lj + lk + ll + l10_k3 + math.log10(schur_f))
                    if sc <= TARGET: continue
                    # Exact check
                    schur_ex = Fraction(1) - Fraction(12, ri) - Fraction(12, rj) - Fraction(12, rk) - Fraction(12, rl) - Fraction(3, 60)
                    tot_det = deti * detj * detk * detl * det_k3 * schur_ex
                    assert tot_det.denominator == 1
                    td = int(tot_det.numerator)
                    if (td & ((1 << 100) - 1)) == 0 and is_square(td):
                        hits.append((sc, (i, j, k, l), td))
    print(f"  4x{gname} + K_3: {len(hits)} exact-square + 2^100 hits above #1!", flush=True)
    for sc, idxs, td in sorted(hits, reverse=True)[:10]:
        G51 = np.full((51, 51), -1, dtype=np.int64)
        for pos, bi in enumerate(idxs):
            M = blks[bi][4] - 1
            G51[12*pos:12*(pos+1), 12*pos:12*(pos+1)] = M
        for r1 in range(48, 51):
            for r2 in range(48, 51):
                G51[r1, r2] = 51 if r1 == r2 else 3
        ok, fp = exact_hm_matrix(G51)
        print(f"    {sc:.12f} degs={[blks[bi][0] for bi in idxs]} -> HM={'PASS!!' if ok else f'FAIL(p={fp})'}", flush=True)

# Order 16 non-abelian groups: 3x16 + K_3
for gname, tab in [("D_16", mul_Dn(8)), ("Q_16", mul_Dic(4)), ("SD_16", mul_SD16()), ("D_8xZ_2", mul_D8xZ2())]:
    blks = build_group_cayley_catalog(gname, tab)
    blks.sort(key=lambda x: -x[2])
    n_b = len(blks)
    det_k3 = 48 * 48 * 60
    l10_k3 = math.log10(det_k3)
    top_l10 = blks[0][2]
    hits = []
    for i in range(n_b):
        di, deti, li, _, _ = blks[i]
        if li + 2 * top_l10 + l10_k3 < 2 * TARGET: break
        ri = 52 + 4 * di
        for j in range(i, n_b):
            dj, detj, lj, _, _ = blks[j]
            if li + lj + top_l10 + l10_k3 < 2 * TARGET: break
            rj = 52 + 4 * dj
            for k in range(j, n_b):
                dk, detk, lk, _, _ = blks[k]
                rk = 52 + 4 * dk
                schur_f = 1.0 - 16.0/ri - 16.0/rj - 16.0/rk - 3.0/60.0
                if schur_f <= 0: continue
                sc = 0.5 * (li + lj + lk + l10_k3 + math.log10(schur_f))
                if sc <= TARGET: continue
                schur_ex = Fraction(1) - Fraction(16, ri) - Fraction(16, rj) - Fraction(16, rk) - Fraction(3, 60)
                tot_det = deti * detj * detk * det_k3 * schur_ex
                assert tot_det.denominator == 1
                td = int(tot_det.numerator)
                if (td & ((1 << 100) - 1)) == 0 and is_square(td):
                    hits.append((sc, (i, j, k), td))
    print(f"  3x{gname} + K_3: {len(hits)} exact-square + 2^100 hits above #1!", flush=True)
    for sc, idxs, td in sorted(hits, reverse=True)[:10]:
        G51 = np.full((51, 51), -1, dtype=np.int64)
        for pos, bi in enumerate(idxs):
            M = blks[bi][4] - 1
            G51[16*pos:16*(pos+1), 16*pos:16*(pos+1)] = M
        for r1 in range(48, 51):
            for r2 in range(48, 51):
                G51[r1, r2] = 51 if r1 == r2 else 3
        ok, fp = exact_hm_matrix(G51)
        print(f"    {sc:.12f} degs={[blks[bi][0] for bi in idxs]} -> HM={'PASS!!' if ok else f'FAIL(p={fp})'}", flush=True)

# ==============================================================================
# PART 2: 3x15 + Alternative Borders of Size 6 (K_3+K_3, K_4+K_2, K_5+K_1, 3xK_2, C_6)
# ==============================================================================
print("\n=== PART 2: 3x15 (Z_15) + Alternative Size-6 Borders ===", flush=True)
# Build Z_15 catalog (128 symmetric subsets)
z15_tab = [[(i + j) % 15 for j in range(15)] for i in range(15)]
z15_blks = build_group_cayley_catalog("Z_15", z15_tab)
z15_blks.sort(key=lambda x: -x[2])

borders6 = []
def add_border(name, adj_edges):
    M = 52 * np.eye(6, dtype=np.int64)
    for u, v in adj_edges:
        M[u, v] = M[v, u] = 4
    Ms = sp.Matrix(M.tolist())
    d_int = int(Ms.det_bareis())
    inv_sum = sum(Ms.inv())
    borders6.append((name, M, d_int, inv_sum))

add_border("K_3+K_3", [(0,1),(0,2),(1,2),(3,4),(3,5),(4,5)])
add_border("K_4+K_2", [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(4,5)])
add_border("K_5+K_1", [(i,j) for i in range(5) for j in range(i+1,5)])
add_border("3xK_2",   [(0,1),(2,3),(4,5)])
add_border("C_6",     [(i,(i+1)%6) for i in range(6)])

n_z = len(z15_blks)
top_lz = z15_blks[0][2]
for bname, Mb, det_b, inv_b in borders6:
    l10_b = math.log10(det_b)
    inv_bf = float(inv_b)
    hits = []
    for i in range(n_z):
        di, deti, li, _, _ = z15_blks[i]
        if li + 2 * top_lz + l10_b < 2 * TARGET: break
        ri = 52 + 4 * di
        for j in range(i, n_z):
            dj, detj, lj, _, _ = z15_blks[j]
            if li + lj + top_lz + l10_b < 2 * TARGET: break
            rj = 52 + 4 * dj
            for k in range(j, n_z):
                dk, detk, lk, _, _ = z15_blks[k]
                rk = 52 + 4 * dk
                schur_f = 1.0 - 15.0/ri - 15.0/rj - 15.0/rk - inv_bf
                if schur_f <= 0: continue
                sc = 0.5 * (li + lj + lk + l10_b + math.log10(schur_f))
                if sc <= TARGET: continue
                schur_ex = Fraction(1) - Fraction(15, ri) - Fraction(15, rj) - Fraction(15, rk) - Fraction(inv_b.p, inv_b.q)
                tot_det = deti * detj * detk * det_b * schur_ex
                assert tot_det.denominator == 1
                td = int(tot_det.numerator)
                if (td & ((1 << 100) - 1)) == 0 and is_square(td):
                    hits.append((sc, (i, j, k), td))
    print(f"  3xZ_15 + {bname}: {len(hits)} exact-square + 2^100 hits above #1!", flush=True)
    for sc, idxs, td in sorted(hits, reverse=True)[:10]:
        G51 = np.full((51, 51), -1, dtype=np.int64)
        for pos, bi in enumerate(idxs):
            G51[15*pos:15*(pos+1), 15*pos:15*(pos+1)] = z15_blks[bi][4] - 1
        G51[45:51, 45:51] = Mb - 1
        ok, fp = exact_hm_matrix(G51)
        print(f"    {sc:.12f} degs={[z15_blks[bi][0] for bi in idxs]} -> HM={'PASS!!' if ok else f'FAIL(p={fp})'}", flush=True)
print(f"Done in {time.time()-t0:.2f}s!", flush=True)
