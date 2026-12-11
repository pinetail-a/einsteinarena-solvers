#!/usr/bin/env python3
"""
Joint 15x51 Gram + Stage-5.0 linear compatibility CP-SAT solver for G_new.
Takes a Stage-4.9 vertex file (51 lines: 8 profile ints + k3_group) and tests
whether there exists a 15x51 submatrix A_15 (A+B+C+D+K3) satisfying BOTH:
  1) Exact 15x51 Gram matrix G_15
  2) Exact Stage-5.0 linear compatibility A_15 * s_{K12}^{(m)} == -12 * 1_{15} for m=0,1,2
"""
import sys
import time
import numpy as np
from ortools.sat.python import cp_model


def load_vertex(path):
    cols = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = list(map(int, line.split()))
            assert len(vals) == 9, f"Expected 9 ints per line, got {len(vals)}"
            cols.append(vals)
    assert len(cols) == 51, f"Expected 51 columns, got {len(cols)}"
    return cols


def build_target_gram():
    T = np.full((15, 15), -1, dtype=int)
    plus3_pairs = {(0, 2), (0, 3), (1, 2), (1, 3)}
    for i in range(15):
        for j in range(15):
            if i == j:
                T[i, j] = 51
            else:
                bi, bj = i // 3, j // 3
                if bi == bj or (bi < 4 and bj < 4 and (min(bi, bj), max(bi, bj)) in plus3_pairs):
                    T[i, j] = 3
    return T


def solve_joint(vertex_path, out_path="", max_time=1800.0, workers=10):
    t0 = time.time()
    cols = load_vertex(vertex_path)
    plus3_pairs = {(0, 2), (0, 3), (1, 2), (1, 3)}

    K3 = np.ones((3, 51), dtype=int)
    for c, row in enumerate(cols):
        g = row[8]
        if g > 0:
            K3[g - 1, c] = -1

    s_k12 = [[cols[c][4 + m] for c in range(51)] for m in range(3)]
    sum_sk12 = [sum(s_k12[m]) for m in range(3)]
    for m in range(3):
        if (sum_sk12[m] - 12) % 2 != 0:
            print(f"{vertex_path} | INFEASIBLE (parity on K12_{m})", flush=True)
            return "INFEASIBLE"

    model = cp_model.CpModel()
    x = [[None] * 51 for _ in range(12)]
    for b in range(4):
        for c in range(51):
            sb = cols[c][b]
            if sb == 3:
                for k in range(3):
                    x[3 * b + k][c] = model.NewConstant(1)
            elif sb == -3:
                for k in range(3):
                    x[3 * b + k][c] = model.NewConstant(0)
            else:
                t_ones = 2 if sb == 1 else 1
                vs = [model.NewBoolVar(f"x_{b}_{k}_{c}") for k in range(3)]
                model.Add(sum(vs) == t_ones)
                for k in range(3):
                    x[3 * b + k][c] = vs[k]

    # Symmetry breaking: in each block b, rows 3b, 3b+1, 3b+2 are exchangeable.
    # Fix row 3b to take the minority bit on the first flex column c0.
    for b in range(4):
        min_cols = [c for c in range(51) if abs(cols[c][b]) == 1]
        assert len(min_cols) == 36
        c0 = min_cols[0]
        if cols[c0][b] == 1:
            model.Add(x[3 * b][c0] == 0)
        else:
            model.Add(x[3 * b][c0] == 1)

    # 1) Exact dot product = -1 with all 3 rows of K_3
    for i in range(12):
        for kr in range(3):
            model.Add(sum(x[i][c] * int(K3[kr, c]) for c in range(51)) == 13)

    # 2) Stage-5.0 linear compatibility: A_15 * s_{K12}^{(m)} == -12
    for i in range(12):
        for m in range(3):
            rhs = (sum_sk12[m] - 12) // 2
            model.Add(sum(x[i][c] * s_k12[m][c] for c in range(51)) == rhs)

    # 3) Within each 3-row clique b, dot = +3 <=> 12 minority bits per row
    for b in range(4):
        min_cols = [c for c in range(51) if abs(cols[c][b]) == 1]
        for k in range(3):
            terms = [(1 - x[3 * b + k][c]) if cols[c][b] == 1 else x[3 * b + k][c] for c in min_cols]
            model.Add(sum(terms) == 12)

    # 4) Between different cliques b1 < b2 in 0..3
    for b1 in range(4):
        for b2 in range(b1 + 1, 4):
            hd_t = 24 if (b1, b2) in plus3_pairs else 26
            for k1 in range(3):
                r1 = 3 * b1 + k1
                for k2 in range(3):
                    r2 = 3 * b2 + k2
                    diffs = []
                    for c in range(51):
                        s1, s2 = cols[c][b1], cols[c][b2]
                        v1, v2 = x[r1][c], x[r2][c]
                        if abs(s1) == 3 and abs(s2) == 3:
                            if s1 != s2:
                                diffs.append(1)
                        elif abs(s1) == 3:
                            diffs.append((1 - v2) if s1 == 3 else v2)
                        elif abs(s2) == 3:
                            diffs.append((1 - v1) if s2 == 3 else v1)
                        else:
                            d = model.NewBoolVar(f"d_{r1}_{r2}_{c}")
                            model.Add(d >= v1 - v2)
                            model.Add(d >= v2 - v1)
                            model.Add(d <= v1 + v2)
                            model.Add(d <= 2 - v1 - v2)
                            diffs.append(d)
                    model.Add(sum(diffs) == hd_t)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max_time
    solver.parameters.num_search_workers = workers
    st = solver.Solve(model)
    status_name = solver.StatusName(st)
    elapsed = time.time() - t0
    print(f"{vertex_path} | status={status_name} ({elapsed:.2f}s)", flush=True)

    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        A15 = np.zeros((15, 51), dtype=int)
        for i in range(12):
            for c in range(51):
                A15[i, c] = 2 * solver.Value(x[i][c]) - 1
        A15[12:15, :] = K3
        T = build_target_gram()
        assert np.array_equal(A15 @ A15.T, T), "Gram mismatch!"
        for m in range(3):
            sk = np.array(s_k12[m], dtype=int)
            assert np.all(A15 @ sk == -12), f"Linear compatibility mismatch on m={m}!"
        if out_path:
            np.savetxt(out_path, A15, fmt="%d")
            print(f"  Saved verified 15x51 to {out_path}", flush=True)
    return status_name


if __name__ == "__main__":
    vpath = sys.argv[1]
    opath = sys.argv[2] if len(sys.argv) > 2 else ""
    tmax = float(sys.argv[3]) if len(sys.argv) > 3 else 1800.0
    solve_joint(vpath, opath, tmax)
