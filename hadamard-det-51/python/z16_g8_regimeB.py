import math, time, random, json
import numpy as np
import sympy as sp
from sympy.functions.combinatorial.numbers import legendre_symbol
from fractions import Fraction
from z16_g8_matched import (
    TARGET, is_square, det4_int, det3_int, hm_check_z16,
    E16, sym16_by_deg_g8, sym16_best_sc, sym16_g8_vals,
    eval_k16, parity_vals, make_parity_vec, even_idx, odd_idx
)

t0 = time.time()
log10_48_2 = 2 * math.log10(48)

exact_sq_cands = []
def check_tuple(u_t, d00, d11, d22, d01, d02, d12):
    u_vals = [-1 + 4*u for u in u_t]
    a00, a11, a22 = 36 + 4*d00, 36 + 4*d11, 36 + 4*d22
    a01, a02, a12 = -16 + 4*d01, -16 + 4*d02, -16 + 4*d12
    M4 = [
        [a00, a01, a02, 48*u_vals[0]],
        [a01, a11, a12, 48*u_vals[1]],
        [a02, a12, a22, 48*u_vals[2]],
        [u_vals[0], u_vals[1], u_vals[2], 57]
    ]
    d4 = det4_int(M4)
    if d4 <= 0: return
    if 0.5 * (log10_48_2 + math.log10(d4)) + sym16_best_sc[d00] + sym16_best_sc[d11] + sym16_best_sc[d22] <= TARGET:
        return
    if det3_int(a00, a01, a02, a11, a12, a22) <= 0: return
    base_q0 = 0.5 * (log10_48_2 + math.log10(d4))
    p01 = parity_vals(d01)
    p02 = parity_vals(d02)
    p12 = parity_vals(d12)
    for g0 in sym16_g8_vals[d00]:
        sk0 = sym16_by_deg_g8[(d00, g0)][0][2]
        for g1 in sym16_g8_vals[d11]:
            sk1 = sym16_by_deg_g8[(d11, g1)][0][2]
            for g2 in sym16_g8_vals[d22]:
                sk2 = sym16_by_deg_g8[(d22, g2)][0][2]
                if base_q0 + 0.5 * math.log10(g0 * g1 * g2) + sk0 + sk1 + sk2 <= TARGET:
                    continue
                for (e01, g01) in p01:
                    if g0 * g1 - g01 * g01 <= 0: continue
                    for (e02, g02) in p02:
                        for (e12, g12) in p12:
                            dg8 = det3_int(g0, g01, g02, g1, g12, g2)
                            if dg8 <= 0: continue
                            fub_g8 = base_q0 + 0.5 * math.log10(dg8) + sk0 + sk1 + sk2
                            if fub_g8 <= TARGET: continue
                            if is_square(d4 * dg8):
                                exact_sq_cands.append((fub_g8, u_t, (d00,d11,d22), (d01,d02,d12), d4, dg8, (g0,g1,g2), (e01,e02,e12)))

# Regime B: cross = (c1, c2, 0) for u_t in {(0,0,0), (1,0,0), (0,1,0), (1,1,0), (1,1,1)}, c1,c2 in {1..8}
for u_t in [(0,0,0), (1,0,0), (1,1,0), (1,1,1)]:
    for d00 in range(16):
        if d00 not in sym16_best_sc: continue
        for d11 in range(16):
            if d11 not in sym16_best_sc: continue
            for d22 in range(d11 if u_t in ((0,0,0),(1,1,1)) else 0, 16):
                if d22 not in sym16_best_sc: continue
                if 5.8 + sym16_best_sc[d00] + sym16_best_sc[d11] + sym16_best_sc[d22] <= TARGET: continue
                for c1 in range(1, 9):
                    for c2 in range(c1 if (d11 == d22 and u_t in ((0,0,0),(1,1,1))) else 1, 9):
                        check_tuple(u_t, d00, d11, d22, c1, c2, 0)

exact_sq_cands.sort(reverse=True)
print(f"Z_16 Regime B (cross=(c1,c2,0)): Found {len(exact_sq_cands)} EXACT-SQUARE Fischer survivors in {time.time()-t0:.2f}s!", flush=True)

rng = random.Random(1011)
beaters = []
t1 = time.time()
seen = set()
for cand in exact_sq_cands[:600]:
    fub_g8, u_t, (d00,d11,d22), (d01,d02,d12), d4, dg8, (g0,g1,g2), (e01,e02,e12) = cand
    dedup = (u_t, (d00,d11,d22), (d01,d02,d12), (g0,g1,g2), (e01,e02,e12))
    if dedup in seen: continue
    seen.add(dedup)
    base = 0.5 * (log10_48_2 + math.log10(d4) + math.log10(dg8))
    L0 = sym16_by_deg_g8[(d00, g0)]
    L1 = sym16_by_deg_g8[(d11, g1)]
    L2 = sym16_by_deg_g8[(d22, g2)]
    sv0, d0k, _ = L0[0]
    sv1, d1k, _ = L1[0]
    sv2, d2k, _ = L2[0]
    best_sc = -1e9
    best_cfg = None
    for trial in range(3):
        v01 = make_parity_vec(d01, e01, rng)
        v02 = make_parity_vec(d02, e02, rng)
        v12 = np.zeros(16)
        c01, c02, c12 = 4.0 * (E16 @ v01), 4.0 * (E16 @ v02), np.zeros(7, dtype=complex)
        cur_k = eval_k16(d0k, d1k, d2k, c01, c02, c12)
        for it in range(8):
            improved = False
            for which in (0, 1):
                vv = v01 if which == 0 else v02
                for pool in (even_idx, odd_idx):
                    ones = [idx for idx in pool if vv[idx] > 0.5]
                    zeros = [idx for idx in pool if vv[idx] < 0.5]
                    if not ones or not zeros: continue
                    best_sw = None
                    for o in ones:
                        for z in zeros:
                            dc = 4.0 * (E16[:, z] - E16[:, o])
                            nk = eval_k16(d0k, d1k, d2k, c01+dc if which==0 else c01, c02+dc if which==1 else c02, c12)
                            if nk > cur_k + 1e-11:
                                cur_k = nk; best_sw = (o, z, dc)
                    if best_sw is not None:
                        o, z, dc = best_sw
                        vv[o] = 0.0; vv[z] = 1.0
                        if which == 0: c01 = c01 + dc
                        else: c02 = c02 + dc
                        improved = True
            for which, L in enumerate([L0, L1, L2]):
                best_d = None
                for (sv, dk, _) in L[:8]:
                    if which == 0: nk = eval_k16(dk, d1k, d2k, c01, c02, c12)
                    elif which == 1: nk = eval_k16(d0k, dk, d2k, c01, c02, c12)
                    else: nk = eval_k16(d0k, d1k, dk, c01, c02, c12)
                    if nk > cur_k + 1e-11:
                        cur_k = nk; best_d = (sv, dk)
                if best_d is not None:
                    if which == 0: sv0, d0k = best_d
                    elif which == 1: sv1, d1k = best_d
                    else: sv2, d2k = best_d
                    improved = True
            if not improved: break
        tot_sc = base + cur_k
        if tot_sc > best_sc:
            best_sc = tot_sc
            best_cfg = (u_t, (d00,d11,d22), (d01,d02,d12), d4, dg8, sv0.copy(), sv1.copy(), sv2.copy(), v01.copy(), v02.copy(), v12.copy())
    if best_sc > TARGET:
        beaters.append((best_sc, best_cfg))

beaters.sort(key=lambda x: -x[0])
print(f"Regime B: Found {len(beaters)} EXACT-SQUARE Z_16 beaters above #1 in {time.time()-t1:.2f}s! Checking exact HM...", flush=True)
hm_pass = []
for i, (sc, cfg) in enumerate(beaters):
    u_t, (d00,d11,d22), (d01,d02,d12), d4, dg8, sv0, sv1, sv2, v01, v02, v12 = cfg
    ok, fp = hm_check_z16(u_t, d00, d11, d22, d01, d02, d12, sv0, sv1, sv2, v01, v02, v12)
    print(f"  [{i:2d}] {sc:.12f} u={u_t} diag={(d00,d11,d22)} cross={(d01,d02,d12)} -> HM={'PASS!!' if ok else f'FAIL(p={fp})'}", flush=True)
    if ok:
        hm_pass.append({
            "score": sc, "u": list(u_t), "diag": [d00,d11,d22], "cross": [d01,d02,d12],
            "sv0": [int(x) for x in sv0], "sv1": [int(x) for x in sv1], "sv2": [int(x) for x in sv2],
            "v01": [int(x) for x in v01], "v02": [int(x) for x in v02], "v12": [int(x) for x in v12]
        })
print(f"\nTOTAL Z_16 REGIME B HM-PASSING ABOVE #1: {len(hm_pass)} / {len(beaters)}", flush=True)
if hm_pass:
    with open("/tmp/z16_regimeB_hm_pass.json", "w") as f:
        json.dump(hm_pass, f)
