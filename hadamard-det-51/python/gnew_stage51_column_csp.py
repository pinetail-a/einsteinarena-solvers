#!/usr/bin/env python3
"""
Stage-5.1 Exact Column-Space CSP for G_new (43.345424891612).

Given an exact 15x51 core A_15 (A+B+C+D+K3) with A_15 * A_15^T == G_15:
Use the exact dual identity A^T * G^{-1} * A = I_{51}, where
  G^{-1} = (1/48)*I_{51} + U * H * U^T,   H = -(1/48) * (48*I_8 + W*D)^{-1} * W.
This determines:
  1) Per-column domain D_c of (s4, s5, s6) in {-12..12 even}^3 via s_c^T H s_c = -1/16.
  2) Per-pair compatibility on (c, d) via Y_c . Y_d = -48 * s_c^T H s_d - (A15[:,c] . A15[:,d]),
     checking integrality and exact 3-block sum-interval + mod-4 realizability.
  3) Arc consistency to fixed point, followed by CP-SAT with Stage-5.0 + Stage-4.8 equations
     and spectral verification of C = Y^T Y against K_12 row Gram R (max 20 no-good iterations).
"""
import json
import os
import sys
import time
from itertools import product

import numpy as np
import sympy as sp
from ortools.sat.python import cp_model


SIZES = [3, 3, 3, 3, 12, 12, 12, 3]
PLUS3_PAIRS = {(0, 2), (0, 3), (1, 2), (1, 3)}


def build_G8():
    G8 = [[0] * 8 for _ in range(8)]
    for i in range(8):
        m = SIZES[i]
        G8[i][i] = m * (48 + 3 * m)
        for j in range(i + 1, 8):
            val = 3 if (i, j) in PLUS3_PAIRS else -1
            G8[i][j] = G8[j][i] = SIZES[i] * SIZES[j] * val
    return G8


def build_exact_H():
    W = sp.zeros(8, 8)
    for i in range(8):
        W[i, i] = sp.Integer(3)
        for j in range(i + 1, 8):
            v = sp.Integer(3) if (i, j) in PLUS3_PAIRS else sp.Integer(-1)
            W[i, j] = W[j, i] = v
    D = sp.diag(*[sp.Integer(sz) for sz in SIZES])
    U = sp.zeros(51, 8)
    cur = 0
    for b, sz in enumerate(SIZES):
        for r in range(cur, cur + sz):
            U[r, b] = sp.Integer(1)
        cur += sz
    G = sp.Integer(48) * sp.eye(51) + U * W * U.T
    H = -sp.Rational(1, 48) * (sp.Integer(48) * sp.eye(8) + W * D).inv() * W

    # Verification 1: G * (I/48 + U * H * U^T) == I_51
    G_inv = sp.eye(51) * sp.Rational(1, 48) + U * H * U.T
    assert G * G_inv == sp.eye(51), "Verification 1 failed: G * G^{-1} != I_51"
    assert H == H.T, "H is not symmetric"

    # Verification 2: 308 profiles all satisfy s^T H s == -1/16
    L = sp.Integer(1)
    for val in H:
        L = sp.ilcm(L, val.q)
    L_int = int(L)
    Hi = np.array([[int(H[i, j] * L) for j in range(8)] for i in range(8)], dtype=np.int64)

    m0 = np.array(list(product([-3, -1, 1, 3], repeat=4)), dtype=np.int64)
    kt = np.array(
        [(s1, s2, s3, sc)
         for s1 in range(-12, 13, 2)
         for s2 in range(-12, 13, 2)
         for s3 in range(-12, 13, 2)
         for sc in (1, 3)],
        dtype=np.int64,
    )
    vL = np.einsum("ij,jk,ik->i", m0, Hi[:4, :4], m0)
    vR = np.einsum("ij,jk,ik->i", kt, Hi[4:, 4:], kt)
    cr = 2 * (m0 @ Hi[:4, 4:] @ kt.T)
    tot = vL[:, None] + vR[None, :] + cr
    ii, jj = np.where(16 * tot == -L_int)
    assert len(ii) == 308, f"Verification 2 failed: expected 308 profiles, got {len(ii)}"
    for idx_i, idx_j in zip(ii, jj):
        s_vec = sp.Matrix(m0[idx_i].tolist() + kt[idx_j].tolist())
        qval = (s_vec.T * H * s_vec)[0, 0]
        assert qval == sp.Rational(-1, 16), f"Profile failed s^T H s == -1/16: {qval}"

    return H, L_int, Hi


def build_a15_gram():
    T = np.full((15, 15), -1, dtype=int)
    for i in range(15):
        for j in range(15):
            if i == j:
                T[i, j] = 51
            else:
                bi, bj = i // 3, j // 3
                if bi == bj or (bi < 4 and bj < 4 and (min(bi, bj), max(bi, bj)) in PLUS3_PAIRS):
                    T[i, j] = 3
    return T


def build_k12_row_gram():
    R = np.full((36, 36), -1, dtype=float)
    for b in range(3):
        R[12 * b : 12 * (b + 1), 12 * b : 12 * (b + 1)] = 3.0
    np.fill_diagonal(R, 51.0)
    return R


def solve_column_csp(a15_path, out_json_path="", max_time=900.0):
    t0 = time.time()
    _, L, Hi = build_exact_H()
    G8 = build_G8()

    A15 = np.loadtxt(a15_path, dtype=int)
    assert A15.shape == (15, 51), f"Bad A15 shape {A15.shape}"
    assert np.array_equal(A15 @ A15.T, build_a15_gram()), "A15 fails G_15 check"

    P_mat = A15.T @ A15  # 51x51 column dot products

    # Known block sums per column
    known = np.zeros((51, 5), dtype=np.int64)  # sA, sB, sC, sD, sK3
    for b in range(4):
        known[:, b] = A15[3 * b : 3 * b + 3, :].sum(axis=0)
    known[:, 4] = A15[12:15, :].sum(axis=0)

    # All candidate (s4, s5, s6) triples (2197 total)
    triples = np.array(
        list(product(range(-12, 13, 2), repeat=3)), dtype=np.int64
    )
    # Precompute quadratic terms for all 51 columns vectorized
    # full s = [sA, sB, sC, sD, s4, s5, s6, sK3]
    # Split indices into fixed [0,1,2,3,7] and var [4,5,6]
    fix_idx = [0, 1, 2, 3, 7]
    var_idx = [4, 5, 6]
    H_ff = Hi[np.ix_(fix_idx, fix_idx)]
    H_vv = Hi[np.ix_(var_idx, var_idx)]
    H_fv = Hi[np.ix_(fix_idx, var_idx)]

    v_ff = np.einsum("ci,ij,cj->c", known, H_ff, known)  # (51,)
    v_vv = np.einsum("ki,ij,kj->k", triples, H_vv, triples)  # (2197,)
    v_fv = 2 * (known @ H_fv @ triples.T)  # (51, 2197)

    domains = []
    full_S = []
    for c in range(51):
        vals = v_ff[c] + v_vv + v_fv[c]
        mask = (16 * vals == -L)
        dc = triples[mask]
        domains.append(dc)
        sc = np.zeros((len(dc), 8), dtype=np.int64)
        sc[:, 0:4] = known[c, 0:4]
        sc[:, 4:7] = dc
        sc[:, 7] = known[c, 4]
        full_S.append(sc)

    dom_sizes = [len(d) for d in domains]
    print(
        f"[{os.path.basename(a15_path)}] H verified (L={L}). Init |D_c|: min={min(dom_sizes)}, max={max(dom_sizes)}, sum={sum(dom_sizes)}",
        flush=True,
    )

    result_info = {
        "a15_path": a15_path,
        "L": L,
        "init_min_dom": int(min(dom_sizes)),
        "init_max_dom": int(max(dom_sizes)),
        "init_sum_dom": int(sum(dom_sizes)),
        "ac_min_dom": 0,
        "ac_max_dom": 0,
        "ac_sum_dom": 0,
        "status": "",
        "elapsed_s": 0.0,
    }

    if min(dom_sizes) == 0:
        result_info["status"] = "INFEASIBLE_EMPTY_DOMAIN"
        result_info["elapsed_s"] = round(time.time() - t0, 3)
        print(f"  -> {result_info['status']} ({result_info['elapsed_s']}s)", flush=True)
        if out_json_path:
            with open(out_json_path, "w") as f:
                json.dump(result_info, f, indent=2)
        return result_info

    pair_prods = [dom_sizes[c] * dom_sizes[d] for c in range(51) for d in range(c + 1, 51)]
    avg_prod = sum(pair_prods) / len(pair_prods)
    if avg_prod > 1e5:
        print(f"STOP: average pair product {avg_prod:.1f} > 1e5; stopping per re-plan condition.", flush=True)
        sys.exit(2)

    # Build pairwise compatibility matrices compat[c][d] (bool ndarray of shape (|D_c|, |D_d|))
    compat = {}
    for c in range(51):
        Sc = full_S[c]
        Sc_H = Sc @ Hi
        dc = domains[c]
        for d in range(c + 1, 51):
            Sd = full_S[d]
            dd = domains[d]
            X = Sc_H @ Sd.T  # int64
            neg48X = -48 * X
            int_ok = (neg48X % L) == 0
            T = neg48X // L
            dY = T - int(P_mat[c, d])

            lo = np.zeros_like(dY)
            hi = np.zeros_like(dY)
            for m in range(3):
                a = dc[:, m][:, None]
                b = dd[:, m][None, :]
                lo += np.abs(a + b) - 12
                hi += 12 - np.abs(a - b)

            ok = int_ok & (dY >= lo) & (dY <= hi) & (((dY - lo) % 4) == 0)
            if not np.any(ok):
                result_info["status"] = f"INFEASIBLE_PAIR({c},{d})"
                result_info["elapsed_s"] = round(time.time() - t0, 3)
                print(f"  -> {result_info['status']} ({result_info['elapsed_s']}s)", flush=True)
                if out_json_path:
                    with open(out_json_path, "w") as f:
                        json.dump(result_info, f, indent=2)
                return result_info
            compat[(c, d)] = ok

    # Arc consistency to fixed point
    alive = [np.ones(dom_sizes[c], dtype=bool) for c in range(51)]
    changed = True
    ac_rounds = 0
    while changed:
        changed = False
        ac_rounds += 1
        for c in range(51):
            if not np.any(alive[c]):
                break
            for d in range(c + 1, 51):
                ok = compat[(c, d)]
                # Filter alive[c] against alive[d]
                sub = ok[np.ix_(alive[c], alive[d])]
                row_ok = np.any(sub, axis=1)
                if not np.all(row_ok):
                    idx_c = np.where(alive[c])[0]
                    alive[c][idx_c[~row_ok]] = False
                    changed = True
                    if not np.any(alive[c]):
                        result_info["status"] = "INFEASIBLE_AC"
                        result_info["elapsed_s"] = round(time.time() - t0, 3)
                        print(f"  -> {result_info['status']} at round {ac_rounds} ({result_info['elapsed_s']}s)", flush=True)
                        if out_json_path:
                            with open(out_json_path, "w") as f:
                                json.dump(result_info, f, indent=2)
                        return result_info
                # Filter alive[d] against updated alive[c]
                sub2 = ok[np.ix_(alive[c], alive[d])]
                col_ok = np.any(sub2, axis=0)
                if not np.all(col_ok):
                    idx_d = np.where(alive[d])[0]
                    alive[d][idx_d[~col_ok]] = False
                    changed = True
                    if not np.any(alive[d]):
                        result_info["status"] = "INFEASIBLE_AC"
                        result_info["elapsed_s"] = round(time.time() - t0, 3)
                        print(f"  -> {result_info['status']} at round {ac_rounds} ({result_info['elapsed_s']}s)", flush=True)
                        if out_json_path:
                            with open(out_json_path, "w") as f:
                                json.dump(result_info, f, indent=2)
                        return result_info

    # Re-index surviving domains
    ac_domains = [domains[c][alive[c]] for c in range(51)]
    ac_full_S = [full_S[c][alive[c]] for c in range(51)]
    ac_sizes = [len(d) for d in ac_domains]
    result_info["ac_min_dom"] = int(min(ac_sizes))
    result_info["ac_max_dom"] = int(max(ac_sizes))
    result_info["ac_sum_dom"] = int(sum(ac_sizes))
    print(
        f"  After AC ({ac_rounds} rounds): min={min(ac_sizes)}, max={max(ac_sizes)}, sum={sum(ac_sizes)} ({time.time()-t0:.2f}s)",
        flush=True,
    )

    # Build CP-SAT model
    model = cp_model.CpModel()
    idx_vars = [model.NewIntVar(0, ac_sizes[c] - 1, f"idx_{c}") for c in range(51)]
    z_vars = [[model.NewBoolVar(f"z_{c}_{k}") for k in range(ac_sizes[c])] for c in range(51)]
    for c in range(51):
        model.AddMapDomain(idx_vars[c], z_vars[c])

    # Pairwise compatibility constraints
    for c in range(51):
        for d in range(c + 1, 51):
            sub = compat[(c, d)][np.ix_(alive[c], alive[d])]
            if not np.all(sub):
                ii, jj = np.where(sub)
                allowed = list(zip(ii.tolist(), jj.tolist()))
                model.AddAllowedAssignments([idx_vars[c], idx_vars[d]], allowed)

    # Linear constraint (i): Stage-5.0: sum_c A15[i,c] * s_m(c) == -12 for all i=0..14, m=0..2
    for i in range(15):
        for m in range(3):
            terms = []
            for c in range(51):
                a_ic = int(A15[i, c])
                for k in range(ac_sizes[c]):
                    coeff = a_ic * int(ac_domains[c][k, m])
                    if coeff != 0:
                        terms.append(coeff * z_vars[c][k])
            model.Add(sum(terms) == -12)

    # Linear constraint (ii): Stage-4.8 equations involving K12 blocks {4, 5, 6}
    for bi in range(8):
        for bj in range(bi, 8):
            if bi not in (4, 5, 6) and bj not in (4, 5, 6):
                continue
            terms = []
            for c in range(51):
                for k in range(ac_sizes[c]):
                    coeff = int(ac_full_S[c][k, bi]) * int(ac_full_S[c][k, bj])
                    if coeff != 0:
                        terms.append(coeff * z_vars[c][k])
            model.Add(sum(terms) == G8[bi][bj])

    # Solve with spectral verification & no-good cuts (max 20 attempts)
    R_gram = build_k12_row_gram()
    R_eigs = np.sort(np.linalg.eigvalsh(R_gram))

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 10

    final_status = None
    for attempt in range(20):
        rem_t = max_time - (time.time() - t0)
        if rem_t <= 1.0:
            final_status = "UNKNOWN_TIMEOUT"
            break
        solver.parameters.max_time_in_seconds = rem_t
        st = solver.Solve(model)
        st_name = solver.StatusName(st)
        if st == cp_model.INFEASIBLE:
            final_status = "INFEASIBLE" if attempt == 0 else f"INFEASIBLE_AFTER_{attempt}_SPECTRAL_CUTS"
            break
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            final_status = st_name
            break

        chosen = [solver.Value(idx_vars[c]) for c in range(51)]
        S_sol = np.vstack([ac_full_S[c][chosen[c]] for c in range(51)])  # 51x8
        C = np.zeros((51, 51), dtype=np.int64)
        np.fill_diagonal(C, 36)
        for c in range(51):
            for d in range(c + 1, 51):
                val = int(S_sol[c] @ Hi @ S_sol[d])
                assert (-48 * val) % L == 0
                t_cd = (-48 * val) // L
                y_cd = t_cd - int(P_mat[c, d])
                C[c, d] = C[d, c] = y_cd

        C_eigs = np.sort(np.linalg.eigvalsh(C.astype(float)))
        zero_ok = np.all(np.abs(C_eigs[:15]) < 1e-6)
        nz_ok = np.allclose(C_eigs[15:], R_eigs, atol=1e-5)
        if zero_ok and nz_ok:
            final_status = "FEASIBLE_SPECTRAL_OK"
            stem = os.path.splitext(os.path.basename(a15_path))[0]
            out_sol_dir = os.path.dirname(a15_path) or "."
            sol_path = os.path.join(out_sol_dir, f"s51_{stem}.json")
            with open(sol_path, "w") as f:
                json.dump(
                    {
                        "a15_path": a15_path,
                        "attempt": attempt,
                        "k12_sums": S_sol[:, 4:7].tolist(),
                        "full_S": S_sol.tolist(),
                        "C": C.tolist(),
                    },
                    f,
                )
            print(f"  *** FEASIBLE_SPECTRAL_OK on attempt {attempt}! Saved to {sol_path} ***", flush=True)
            break
        else:
            max_zero_err = float(np.max(np.abs(C_eigs[:15])))
            max_nz_err = float(np.max(np.abs(C_eigs[15:] - R_eigs)))
            print(
                f"  Attempt {attempt}: FEASIBLE in CP-SAT but failed spectral check (zero_err={max_zero_err:.3e}, nz_err={max_nz_err:.3e}); adding no-good cut.",
                flush=True,
            )
            model.Add(sum(z_vars[c][chosen[c]] for c in range(51)) <= 50)
            if attempt == 19:
                final_status = "EXCEEDED_20_SPECTRAL_CUTS"

    result_info["status"] = final_status
    result_info["elapsed_s"] = round(time.time() - t0, 3)
    print(f"  -> FINAL STATUS: {final_status} ({result_info['elapsed_s']}s)", flush=True)
    if out_json_path:
        with open(out_json_path, "w") as f:
            json.dump(result_info, f, indent=2)
    return result_info


if __name__ == "__main__":
    a15_p = sys.argv[1]
    out_j = sys.argv[2] if len(sys.argv) > 2 else ""
    tmax = float(sys.argv[3]) if len(sys.argv) > 3 else 900.0
    solve_column_csp(a15_p, out_j, tmax)
