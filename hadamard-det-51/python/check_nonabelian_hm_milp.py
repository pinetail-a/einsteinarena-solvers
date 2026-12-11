import math, time
import numpy as np
import sympy as sp
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
from nonabelian_gram_scan import (
    TARGET, is_square, exact_hm_matrix, build_group_cayley_catalog,
    mul_A4, mul_Dn, mul_Dic
)

def is_clique_union(M):
    # M = 52*I + 4*A; A is a disjoint union of cliques iff A^2[i,j] == 0 whenever A[i,j] == 0 (no induced P3!)
    A = ((M - 52 * np.eye(len(M), dtype=np.int64)) // 4)
    n = len(M)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] == 1:
                # neighbors of i and j must match (including i, j)
                ni = set(np.where(A[i] == 1)[0]) | {i}
                nj = set(np.where(A[j] == 1)[0]) | {j}
                if ni != nj:
                    return False, None
    # Return clique sizes
    seen = set()
    sizes = []
    for i in range(n):
        if i in seen: continue
        comp = set(np.where(A[i] == 1)[0]) | {i}
        seen |= comp
        sizes.append(len(comp))
    return True, sorted(sizes, reverse=True)

def stage4_check_4x12_k3(M_list):
    # M_list: 4 matrices of size 12x12 (M = 52*I + 4*A) + K_3 (size 3)
    # Exact column profile condition: for each column a = (a0, a1, a2, a3, ac),
    #   a^T G^{-1} a = 1
    # By Sherman-Morrison on G = diag(M0, M1, M2, M3, M_K3) - 1 1^T:
    #   G^{-1} = D^{-1} + (D^{-1} 1)(D^{-1} 1)^T / (1 - 1^T D^{-1} 1)
    # Since each M_b is regular of row sum r_b = 52 + 4*d_b:
    #   (D^{-1} 1)_b = (1/r_b) 1_12, (D^{-1} 1)_{K3} = (1/60) 1_3
    #   alpha = 1 - sum_b 12/r_b - 3/60
    # So: sum_b a_b^T M_b^{-1} a_b + q_{K3}(sc) + (sum_b s_b/r_b + sc/60)^2 / alpha == 1 !
    bits12 = ((np.arange(4096)[:, None] >> np.arange(12)) & 1) * 2 - 1
    s12 = bits12.sum(axis=1)
    block_feats = []
    rs = []
    for M in M_list:
        deg = int(np.sum((M[0] == 4)))
        r = 52 + 4 * deg
        rs.append(r)
        Ms = sp.Matrix(M.tolist())
        Minv = Ms.inv()
        den = 1
        for v in Minv: den = sp.ilcm(den, v.q)
        Minv_int = np.array([[int(Minv[i, j] * den) for j in range(12)] for i in range(12)], dtype=np.int64)
        qv = np.einsum('ij,jk,ik->i', bits12, Minv_int, bits12)
        uniq = sorted({(int(s12[i]), int(qv[i])) for i in range(4096)})
        block_feats.append([(s, Fraction(q, den)) for (s, q) in uniq])

    alpha = Fraction(1) - sum(Fraction(12, r) for r in rs) - Fraction(3, 60)
    alpha_f = float(alpha)

    def k3_q(sc):
        return Fraction(3, 48) - Fraction(sc * sc, 12 * 60)

    # Deduplicate identical blocks (M_list may have repeated K_12!)
    # Enumerate all exact (i0, i1, i2, i3, sc in {1, 3}) with exact quadratic form == 1!
    # Fast meet-in-the-middle or nested pruning:
    bf_f = [[(float(s), float(q)) for (s, q) in bf] for bf in block_feats]
    # Precompute pairs (i2, i3, sc)
    # Actually lengths of block_feats for K_12 is only 7! For non-clique M_12 it's ~30-90!
    print(f"    Block feature counts: {[len(bf) for bf in block_feats]} (alpha={alpha})", flush=True)

    # Sort blocks by feature count ascending to prune fast
    # Wait: keep original order; use float screening + exact Fraction check
    profs = []
    # Pair (0, 1) and (2, 3) with sc in {1, 3}
    # Since K_12 has only 7 features, two K_12 blocks have only 7*7=49 pairs!
    f0, f1, f2, f3 = bf_f
    r0, r1, r2, r3 = [float(r) for r in rs]
    # Prebuild list for (i2, i3, sc)
    p23 = []
    for i2, (s2, q2) in enumerate(f2):
        for i3, (s3, q3) in enumerate(f3):
            for sc in (1, 3):
                q23 = q2 + q3 + float(k3_q(sc))
                if q23 > 1.01: continue
                u23 = s2 / r2 + s3 / r3 + sc / 60.0
                p23.append((i2, i3, sc, q23, u23))
    p23_q = np.array([x[3] for x in p23])
    p23_u = np.array([x[4] for x in p23])

    for i0, (s0, q0) in enumerate(f0):
        for i1, (s1, q1) in enumerate(f1):
            q01 = q0 + q1
            if q01 > 1.01: continue
            u01 = s0 / r0 + s1 / r1
            vals = q01 + p23_q + (u01 + p23_u)**2 / alpha_f
            hits = np.where(np.abs(vals - 1.0) < 1e-7)[0]
            for h in hits:
                i2, i3, sc, _, _ = p23[h]
                ex = (block_feats[0][i0][1] + block_feats[1][i1][1] + block_feats[2][i2][1] + block_feats[3][i3][1]
                      + k3_q(sc)
                      + (Fraction(block_feats[0][i0][0], rs[0]) + Fraction(block_feats[1][i1][0], rs[1])
                         + Fraction(block_feats[2][i2][0], rs[2]) + Fraction(block_feats[3][i3][0], rs[3])
                         + Fraction(sc, 60))**2 / alpha)
                if ex == 1:
                    profs.append((block_feats[0][i0][0], block_feats[1][i1][0],
                                  block_feats[2][i2][0], block_feats[3][i3][0], sc))
    profs = sorted(set(profs))
    print(f"    Exact column sum-profiles (sc>0): {len(profs)}", flush=True)
    if not profs:
        return False, 0

    # Stage-4 MILP: 5 block sums -> 15 pairwise dot products + sum x = 51!
    # G5[a,a] = 12 * (r_a - 12) for a<4, G5[4,4] = 3*(60-3) = 171
    # G5[a,b] = -144 for a<b<4, -36 for a<4, b=4
    G5 = [[0]*5 for _ in range(5)]
    for a in range(4):
        G5[a][a] = 12 * (rs[a] - 12)
        for b in range(a + 1, 4):
            G5[a][b] = G5[b][a] = -144
        G5[a][4] = G5[4][a] = -36
    G5[4][4] = 171

    rows = [[1.0] * len(profs)]
    rhs = [51.0]
    for a in range(5):
        for b in range(a, 5):
            rows.append([float(p[a] * p[b]) for p in profs])
            rhs.append(float(G5[a][b]))
    res = milp(c=np.zeros(len(profs)), integrality=np.ones(len(profs)), bounds=Bounds(0, 51),
               constraints=LinearConstraint(np.array(rows), np.array(rhs), np.array(rhs)),
               options={'time_limit': 10.0})
    return res.success, len(profs)

# Scan ALL exact-square + 2^100 hits across A_4, D_12, Dic_3!
seen_gram_sigs = set()
hm_pass_nonclique = []
hm_pass_clique = 0

for gname, tab in [("A_4", mul_A4()), ("D_12", mul_Dn(6)), ("Dic_3", mul_Dic(3))]:
    blks = build_group_cayley_catalog(gname, tab)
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
                    schur_ex = Fraction(1) - Fraction(12, ri) - Fraction(12, rj) - Fraction(12, rk) - Fraction(12, rl) - Fraction(3, 60)
                    tot_det = deti * detj * detk * detl * det_k3 * schur_ex
                    td = int(tot_det.numerator)
                    if (td & ((1 << 100) - 1)) == 0 and is_square(td):
                        hits.append((sc, (i, j, k, l), td))
    print(f"\n=== Checking ALL {len(hits)} hits for 4x{gname} + K_3 ===", flush=True)
    for sc, idxs, td in sorted(hits, reverse=True):
        # Signature by sorted (deg, det) of the 4 blocks
        sig = tuple(sorted((blks[bi][0], blks[bi][1]) for bi in idxs))
        if sig in seen_gram_sigs: continue
        seen_gram_sigs.add(sig)
        G51 = np.full((51, 51), -1, dtype=np.int64)
        M_list = []
        block_types = []
        all_cliques = True
        for pos, bi in enumerate(idxs):
            M = blks[bi][4]
            M_list.append(M)
            G51[12*pos:12*(pos+1), 12*pos:12*(pos+1)] = M - 1
            isc, szs = is_clique_union(M)
            if not isc:
                all_cliques = False
                block_types.append(f"non-clique(deg={blks[bi][0]})")
            else:
                block_types.append(f"cliques{szs}")
        for r1 in range(48, 51):
            for r2 in range(48, 51):
                G51[r1, r2] = 51 if r1 == r2 else 3
        ok, fp = exact_hm_matrix(G51)
        if ok:
            if all_cliques:
                hm_pass_clique += 1
                print(f"  HM PASS [Ehlich clique]: {sc:.12f} {block_types}", flush=True)
            else:
                print(f"  HM PASS [NON-CLIQUE!!]: {sc:.12f} ({gname}) {block_types}", flush=True)
                feas, n_p = stage4_check_4x12_k3(M_list)
                print(f"    -> Stage-4 MILP: {'FEASIBLE!!' if feas else 'INFEASIBLE!!'}", flush=True)
                hm_pass_nonclique.append((sc, gname, block_types, feas))

print(f"\nSUMMARY: {hm_pass_clique} Ehlich-clique HM-pass, {len(hm_pass_nonclique)} NON-CLIQUE HM-pass!", flush=True)
for item in hm_pass_nonclique:
    print(" ", item)
