import json, time
from ortools.sat.python import cp_model

with open("/tmp/gnew_z3_cyc_sol17.json") as f:
    sol17 = json.load(f) # 17 orbits of 3: [sA, sB, sC, sD, s1, s2, s3, sc]

# Check exact DC matrix M0 (17x17 entries in {-3, -1, +1, +3}):
# First 5 rows of M0 are ALREADY FIXED:
#   row 0 = sA, row 1 = sB, row 2 = sC, row 3 = sD, row 4 = sc!
# Wait: rows 5..16 (12 rows) have:
#   sum_{r=5..16} M0[r][c] == s1[c] + s2[c] + s3[c] !
#   M0[r] . M0[r] == 49 (so in each row of 17 entries in {-3,-1,1,3}: sum(m^2) = 49 => 9*n3 + 1*(17-n3) = 49 => 8*n3 = 32 => n3 = 4!!)
#   HOLD EVERYTHING!! EVERY ROW 5..16 OF M0 HAS EXACTLY 4 ENTRIES OF +/-3 AND 13 ENTRIES OF +/-1!!
#   M0[r1] . M0[r2] == +1 for 5 <= r1 < r2 <= 16!
#   M0[r] . M0[b] == -3 for b in 0..4, r in 5..16!

t0 = time.time()
model = cp_model.CpModel()
# Fixed first 5 rows
F = [
    [row[0] for row in sol17],
    [row[1] for row in sol17],
    [row[2] for row in sol17],
    [row[3] for row in sol17],
    [row[7] for row in sol17],
]
# Verify F F^T == G_DC[:5, :5]
p3 = {(0,2),(0,3),(1,2),(1,3)}
for a in range(5):
    for b in range(5):
        dp = sum(F[a][c] * F[b][c] for c in range(17))
        exp_dp = 57 if a == b else (9 if (min(a,b), max(a,b)) in p3 else -3)
        assert dp == exp_dp, f"Mismatch F[{a}].F[{b}] = {dp} != {exp_dp}"
print("Fixed 5x17 DC submatrix F verified 100% EXACT!", flush=True)

# Variables for rows 0..11 (representing rows 5..16 of M0), cols 0..16
# Each entry m in {-3, -1, 1, 3}
m = [[model.NewIntVarFromDomain(cp_model.Domain.FromValues([-3, -1, 1, 3]), f'm_{r}_{c}') for c in range(17)] for r in range(12)]
is3 = [[model.NewBoolVar(f'i3_{r}_{c}') for c in range(17)] for r in range(12)]
for r in range(12):
    for c in range(17):
        # is3 == 1 iff |m| == 3
        model.Add(m[r][c] >= -1).OnlyEnforceIf(is3[r][c].Not())
        model.Add(m[r][c] <= 1).OnlyEnforceIf(is3[r][c].Not())
        # if is3 == 1, m in {-3, 3} -> m*m == 9
        sq = model.NewIntVarFromDomain(cp_model.Domain.FromValues([1, 9]), f'sq_{r}_{c}')
        model.AddMultiplicationEquality(sq, [m[r][c], m[r][c]])
        model.Add(sq == 9).OnlyEnforceIf(is3[r][c])
        model.Add(sq == 1).OnlyEnforceIf(is3[r][c].Not())
    model.Add(sum(is3[r][c] for c in range(17)) == 4)

# Column sums of rows 5..16 must equal s1 + s2 + s3!
for c in range(17):
    s_tot = sol17[c][4] + sol17[c][5] + sol17[c][6]
    model.Add(sum(m[r][c] for r in range(12)) == s_tot)

# Dot product with fixed 5 rows == -3
for r in range(12):
    for b in range(5):
        model.Add(sum(F[b][c] * m[r][c] for c in range(17)) == -3)

# Pairwise dot product among the 12 rows == +1
for r1 in range(12):
    for r2 in range(r1 + 1, 12):
        prods = []
        for c in range(17):
            pr = model.NewIntVar(-9, 9, f'p_{r1}_{r2}_{c}')
            model.AddMultiplicationEquality(pr, [m[r1][c], m[r2][c]])
            prods.append(pr)
        model.Add(sum(prods) == 1)

# Row symmetry breaking (row sums non-decreasing)
rsums = [sum(m[r][c] for c in range(17)) for r in range(12)]
for r in range(11): model.Add(rsums[r] <= rsums[r+1])

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 25.0
solver.parameters.num_search_workers = 2
st = solver.Solve(model)
print(f"G_new Z_3-cyclic-K12 DC Matrix M0 (12x17) CP-SAT: {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)
if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    print("  DC MATRIX M0 IS FEASIBLE!!")
    M0_sol = [[solver.Value(m[r][c]) for c in range(17)] for r in range(12)]
    for r in range(12):
        print(f"    row {r:2d}: {M0_sol[r]}")
    with open("/tmp/gnew_z3_M0_sol.json", "w") as f:
        json.dump({"F": F, "M0": M0_sol}, f)
