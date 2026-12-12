#!/usr/bin/env python3
"""
Stage-5.1 Profile-Level Compatibility CP-SAT/MILP for G_new (43.345424891612).

Tests whether there exists ANY multiset of 51 normalized profiles (sc > 0) from the
308 exact quadratic-form profiles satisfying:
  1) Stage-4.8 constraints: sum x_p = 51 and sum x_p p_i p_j = G8[i][j] (0 <= i <= j < 8)
  2) Pairwise column-dot compatibility: for all active pairs (p, q) (and p == q when x_p >= 2),
       (a) T(p, q) = -48 * p^T H q is an integer
       (b) |T(p, q)| <= 51
       (c) For each block b of size m_b, with lo_b = |p_b + q_b| - m_b, hi_b = m_b - |p_b - q_b|:
           sum_b lo_b <= T(p, q) <= sum_b hi_b  and  (T(p, q) - sum_b lo_b) % 4 == 0.
"""
import argparse
import json
import os
import random
import sys
import time
from itertools import product

import numpy as np
import sympy as sp
from ortools.sat.python import cp_model

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from gnew_k12_clique_extend import build_gnew_51
from gnew_stage51_column_csp import SIZES, build_G8, build_exact_H


def build_308_profiles(L, Hi):
    m0 = np.array(list(product([-3, -1, 1, 3], repeat=4)), dtype=np.int64)
    kt = np.array(
        [
            (s1, s2, s3, sc)
            for s1 in range(-12, 13, 2)
            for s2 in range(-12, 13, 2)
            for s3 in range(-12, 13, 2)
            for sc in (1, 3)
        ],
        dtype=np.int64,
    )
    vL = np.einsum("ij,jk,ik->i", m0, Hi[:4, :4], m0)
    vR = np.einsum("ij,jk,ik->i", kt, Hi[4:, 4:], kt)
    cr = 2 * (m0 @ Hi[:4, 4:] @ kt.T)
    ii, jj = np.where(16 * (vL[:, None] + vR[None, :] + cr) == -L)
    P = np.array([m0[i].tolist() + kt[j].tolist() for i, j in zip(ii, jj)], dtype=np.int64)
    assert P.shape == (308, 8)
    return P


def compute_compatibility(P, L, Hi):
    X = P @ Hi @ P.T
    neg48X = -48 * X
    int_ok = (neg48X % L) == 0
    T = neg48X // L
    bound_ok = int_ok & (np.abs(T) <= 51)

    lo_sum = np.zeros_like(T)
    hi_sum = np.zeros_like(T)
    for b, m_b in enumerate(SIZES):
        a = P[:, b][:, None]
        bp = P[:, b][None, :]
        lo_sum += np.abs(a + bp) - m_b
        hi_sum += m_b - np.abs(a - bp)

    range_ok = bound_ok & (T >= lo_sum) & (T <= hi_sum) & (((T - lo_sum) % 4) == 0)
    return T, int_ok, bound_ok, range_ok, lo_sum, hi_sum


def verify_known_incompatible_pairs(P, range_ok):
    prof_to_idx = {tuple(row.tolist()): idx for idx, row in enumerate(P)}
    data_dir = os.path.join(os.path.dirname(SCRIPT_DIR), "data", "gnew")
    checks = [
        ("gnew_s49_0.txt", 0, 5),
        ("gnew_s49_2.txt", 0, 14),
    ]
    for fname, c, d in checks:
        fpath = os.path.join(data_dir, fname)
        rows = [list(map(int, line.split()))[:8] for line in open(fpath)]
        pc = np.array(rows[c], dtype=np.int64)
        pd = np.array(rows[d], dtype=np.int64)
        if pc[7] < 0:
            pc = -pc
        if pd[7] < 0:
            pd = -pd
        ic = prof_to_idx[tuple(pc.tolist())]
        id_ = prof_to_idx[tuple(pd.tolist())]
        assert not range_ok[ic, id_], f"Expected {fname} pair ({c},{d}) to be incompatible!"
        print(f"Verified known incompatible pair {fname} ({c},{d}): idx ({ic},{id_}) -> comp=False", flush=True)


def verify_random_false_pairs_sympy(H_sp, P, range_ok, T_int, n_sample=20, seed=42):
    fi, fj = np.where(~range_ok)
    pairs = [(int(i), int(j)) for i, j in zip(fi, fj) if i <= j]
    rng = random.Random(seed)
    chosen = rng.sample(pairs, min(n_sample, len(pairs)))
    for i, j in chosen:
        pi = sp.Matrix(P[i].tolist())
        pj = sp.Matrix(P[j].tolist())
        t_rat = (-48 * (pi.T * H_sp * pj)[0, 0])
        if t_rat.q != 1:
            assert not range_ok[i, j]
        else:
            t_val = int(t_rat)
            assert t_val == int(T_int[i, j])
            lo_b = sum(abs(int(P[i, b]) + int(P[j, b])) - SIZES[b] for b in range(8))
            hi_b = sum(SIZES[b] - abs(int(P[i, b]) - int(P[j, b])) for b in range(8))
            assert not (abs(t_val) <= 51 and lo_b <= t_val <= hi_b and (t_val - lo_b) % 4 == 0)
    print(f"SymPy independent verification passed on {len(chosen)} random false pairs.", flush=True)


def add_nogood_cut(model, x, x_sol):
    diff_flags = []
    for p, v in enumerate(x_sol):
        if v == 0:
            b = model.NewBoolVar(f"ng_nz_{len(model.Proto().constraints)}_{p}")
            model.Add(x[p] >= 1).OnlyEnforceIf(b)
            model.Add(x[p] == 0).OnlyEnforceIf(b.Not())
            diff_flags.append(b)
        elif v == 51:
            b = model.NewBoolVar(f"ng_lt51_{len(model.Proto().constraints)}_{p}")
            model.Add(x[p] <= 50).OnlyEnforceIf(b)
            model.Add(x[p] == 51).OnlyEnforceIf(b.Not())
            diff_flags.append(b)
        else:
            bl = model.NewBoolVar(f"ng_lt_{len(model.Proto().constraints)}_{p}")
            bg = model.NewBoolVar(f"ng_gt_{len(model.Proto().constraints)}_{p}")
            model.Add(x[p] <= v - 1).OnlyEnforceIf(bl)
            model.Add(x[p] >= v + 1).OnlyEnforceIf(bg)
            model.Add(x[p] == v).OnlyEnforceIf([bl.Not(), bg.Not()])
            model.Add(bl + bg <= 1)
            diff_flags.append(bl)
            diff_flags.append(bg)
    model.Add(sum(diff_flags) >= 1)


def run_mode(mode, max_time=1800.0, out_json=""):
    t0 = time.time()
    H_sp, L, Hi = build_exact_H()
    G8 = build_G8()
    P = build_308_profiles(L, Hi)
    T, int_ok, bound_ok, range_ok, _, _ = compute_compatibility(P, L, Hi)

    n_int = int(np.sum(int_ok))
    n_bnd = int(np.sum(bound_ok))
    n_rng = int(np.sum(range_ok))
    n_self_bad = int(np.sum(~np.diag(range_ok)))
    print(
        f"308x308 compatibility: int_ok={n_int}, |T|<=51={n_bnd}, full_range_ok={n_rng} (self_bad={n_self_bad})",
        flush=True,
    )
    verify_known_incompatible_pairs(P, range_ok)

    if mode == "verify-sympy":
        verify_random_false_pairs_sympy(H_sp, P, range_ok, T, n_sample=20)
        return {"mode": mode, "status": "VERIFIED"}

    if mode == "int-only":
        comp = int_ok
    elif mode == "full":
        comp = range_ok
    elif mode == "stage48-only":
        comp = np.ones((308, 308), dtype=bool)
    elif mode in ("max-cols", "max-support"):
        comp = range_ok
    else:
        raise ValueError(f"Unknown mode: {mode}")

    model = cp_model.CpModel()
    n_p = 308
    x = [model.NewIntVar(0, 51, f"x_{p}") for p in range(n_p)]
    y = [model.NewBoolVar(f"y_{p}") for p in range(n_p)]
    for p in range(n_p):
        model.Add(x[p] <= 51 * y[p])
        model.Add(x[p] >= y[p])

    if mode not in ("max-cols", "max-support"):
        model.Add(sum(x) == 51)
        for i in range(8):
            for j in range(i, 8):
                terms = [int(P[p, i] * P[p, j]) * x[p] for p in range(n_p) if P[p, i] * P[p, j] != 0]
                model.Add(sum(terms) == G8[i][j])
    else:
        if mode == "max-cols":
            model.Maximize(sum(x))
        else:
            model.Maximize(sum(y))

    if mode != "stage48-only":
        for p in range(n_p):
            if not comp[p, p]:
                model.Add(x[p] <= 1)
            for q in range(p + 1, n_p):
                if not comp[p, q]:
                    model.Add(y[p] + y[q] <= 1)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 10

    G_new = build_gnew_51()
    G_eigs = np.sort(np.linalg.eigvalsh(G_new.astype(float)))

    info = {
        "mode": mode,
        "int_ok_pairs": n_int,
        "bound_ok_pairs": n_bnd,
        "full_range_ok_pairs": n_rng,
        "self_incompatible_profiles": n_self_bad,
        "status": "",
        "elapsed_s": 0.0,
    }

    if mode in ("stage48-only", "max-cols", "max-support"):
        solver.parameters.max_time_in_seconds = max_time
        st = solver.Solve(model)
        st_name = solver.StatusName(st)
        info["status"] = st_name
        info["elapsed_s"] = round(time.time() - t0, 3)
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            x_sol = [solver.Value(v) for v in x]
            y_sol = [solver.Value(v) for v in y]
            info["sum_x"] = int(sum(x_sol))
            info["sum_y"] = int(sum(y_sol))
            print(f"[{mode}] status={st_name} sum_x={info['sum_x']} sum_y={info['sum_y']} ({info['elapsed_s']}s)", flush=True)
        else:
            print(f"[{mode}] status={st_name} ({info['elapsed_s']}s)", flush=True)
        if out_json:
            with open(out_json, "w") as f:
                json.dump(info, f, indent=2)
        return info

    # Full / int-only: spectral verification loop (max 20 attempts)
    final_status = None
    for attempt in range(20):
        rem = max_time - (time.time() - t0)
        if rem <= 1.0:
            final_status = "UNKNOWN_TIMEOUT"
            break
        solver.parameters.max_time_in_seconds = rem
        st = solver.Solve(model)
        st_name = solver.StatusName(st)
        if st == cp_model.INFEASIBLE:
            final_status = "INFEASIBLE" if attempt == 0 else f"INFEASIBLE_AFTER_{attempt}_SPECTRAL_CUTS"
            break
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            final_status = st_name
            break

        x_sol = [solver.Value(v) for v in x]
        col_idx = []
        for p, cnt in enumerate(x_sol):
            col_idx.extend([p] * cnt)
        assert len(col_idx) == 51

        C = np.zeros((51, 51), dtype=float)
        for c in range(51):
            C[c, c] = 51.0
            pc = col_idx[c]
            for d in range(c + 1, 51):
                pd = col_idx[d]
                val = float(T[pc, pd])
                C[c, d] = C[d, c] = val

        C_eigs = np.sort(np.linalg.eigvalsh(C))
        if np.allclose(C_eigs, G_eigs, atol=1e-6):
            final_status = "FEASIBLE_SPECTRAL_OK"
            sol_path = os.path.join(os.path.dirname(SCRIPT_DIR), "data", "gnew", "s51_profile_solution.json")
            with open(sol_path, "w") as f:
                json.dump(
                    {
                        "mode": mode,
                        "attempt": attempt,
                        "x_sol": x_sol,
                        "profiles": [P[p].tolist() for p in col_idx],
                        "C": C.astype(int).tolist(),
                    },
                    f,
                )
            print(f"[{mode}] *** FEASIBLE_SPECTRAL_OK on attempt {attempt}! Saved to {sol_path} ***", flush=True)
            break
        else:
            max_err = float(np.max(np.abs(C_eigs - G_eigs)))
            print(f"[{mode}] Attempt {attempt}: failed spectral check (max_eig_err={max_err:.3e}); adding no-good cut.", flush=True)
            add_nogood_cut(model, x, x_sol)
            if attempt == 19:
                final_status = "EXCEEDED_20_SPECTRAL_CUTS"

    info["status"] = final_status
    info["elapsed_s"] = round(time.time() - t0, 3)
    print(f"[{mode}] FINAL STATUS: {final_status} ({info['elapsed_s']}s)", flush=True)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(info, f, indent=2)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--int-only", action="store_true")
    parser.add_argument("--stage48-only", action="store_true")
    parser.add_argument("--max-cols", action="store_true")
    parser.add_argument("--max-support", action="store_true")
    parser.add_argument("--verify-sympy", action="store_true")
    parser.add_argument("--max-time", type=float, default=1800.0)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    if args.verify_sympy:
        m = "verify-sympy"
    elif args.int_only:
        m = "int-only"
    elif args.stage48_only:
        m = "stage48-only"
    elif args.max_cols:
        m = "max-cols"
    elif args.max_support:
        m = "max-support"
    else:
        m = "full"

    run_mode(m, max_time=args.max_time, out_json=args.out_json)
