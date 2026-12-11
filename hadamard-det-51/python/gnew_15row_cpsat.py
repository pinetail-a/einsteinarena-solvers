import json, time
from ortools.sat.python import cp_model

with open("/tmp/gnew_stage48_sol.json") as f:
    sol = json.load(f)

# Save plain text for C++
with open("/tmp/gnew_stage48_sol.txt", "w") as f:
    for row in sol:
        f.write(" ".join(str(x) for x in row) + "\n")

# Test CP-SAT on the 15x51 submatrix A(3)+B(3)+C(3)+D(3)+K3(3) of G_new!
# Notice EVERY block has size 3, and in many columns the block sum is +/-3 (COMPLETELY FIXED!!)!
t0 = time.time()
model = cp_model.CpModel()
# Blocks 0,1,2,3 = A,B,C,D; Block 4 = K3 (sol[c][7])
blk_idx = [0, 1, 2, 3, 7]
plus3_pairs = {(0,2), (0,3), (1,2), (1,3)}

x = [[model.NewBoolVar(f'x_{r}_{c}') for c in range(51)] for r in range(15)]
for c in range(51):
    for b in range(5):
        s = sol[c][blk_idx[b]]
        w = (3 + s) // 2
        if w == 0:
            for k in range(3): model.Add(x[3*b + k][c] == 0)
        elif w == 3:
            for k in range(3): model.Add(x[3*b + k][c] == 1)
        else:
            model.Add(sum(x[3*b + k][c] for k in range(3)) == w)

# Exact pairwise Hamming distances (24 for +3, 26 for -1)
def add_xor(a, b, name):
    d = model.NewBoolVar(name)
    model.Add(d >= a - b)
    model.Add(d >= b - a)
    model.Add(d <= a + b)
    model.Add(d <= 2 - a - b)
    return d

for r1 in range(15):
    b1 = r1 // 3
    for r2 in range(r1 + 1, 15):
        b2 = r2 // 3
        is_p3 = (b1 == b2) or ((min(b1, b2), max(b1, b2)) in plus3_pairs)
        target_hd = 24 if is_p3 else 26
        diffs = [add_xor(x[r1][c], x[r2][c], f'd_{r1}_{r2}_{c}') for c in range(51)]
        model.Add(sum(diffs) == target_hd)

# Symmetry breaking within each 3-row clique
for b in range(5):
    rsums = [sum(x[3*b + k][c] for c in range(51)) for k in range(3)]
    model.Add(rsums[0] <= rsums[1])
    model.Add(rsums[1] <= rsums[2])

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 20.0
solver.parameters.num_search_workers = 2
st = solver.Solve(model)
print(f"G_new 15x51 submatrix (A+B+C+D+K3) CP-SAT: {solver.StatusName(st)} ({time.time()-t0:.2f}s)", flush=True)
if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    print("  15x51 SUBMATRIX IS FEASIBLE!!")
    for b in range(5):
        print(f"    Block {b} row +1 counts:", [sum(solver.Value(x[3*b + k][c]) for c in range(51)) for k in range(3)])
