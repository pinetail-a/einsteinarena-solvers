import math, time
import numpy as np
from itertools import product

TARGET = 43.34108292115729

# 1. Exact max nuclear norm ||W||_* over all 512 3x3 +/-1 matrices
max_nuc3 = 0.0
for bits in product([-1, 1], repeat=9):
    W = np.array(bits, dtype=float).reshape(3, 3)
    nuc = float(np.sum(np.linalg.svd(W, compute_uv=False)))
    if nuc > max_nuc3: max_nuc3 = nuc
print(f"Exact max ||W||_* over all 3x3 +/-1 matrices: {max_nuc3:.6f}")
ub_det_s = ((max_nuc3 + 12 * math.sqrt(3)) / 3.0) ** 3
ub_h48 = 24 * math.log10(48) + math.log10(ub_det_s)
print(f"RIGOROUS UPPER BOUND for ANY 3-bordered H_48: |det(S)| <= {ub_det_s:.4f}, log10|det| <= {ub_h48:.6f} (vs #1 = {TARGET:.6f}, gap = {ub_h48 - TARGET:+.6f})")

# Also check nuclear-norm upper bound for k-bordered H_{51-k} for k = 3, 7, 11:
for k in (3, 7, 11):
    m = 51 - k
    # ||C||_* <= (1/sqrt(m)) * ||V||_F * ||U||_F = (1/sqrt(m)) * (k*m) = k * sqrt(m)
    # ||W||_* <= sqrt(k) * ||W||_F = k^(3/2)
    nuc_ub = k * math.sqrt(m) + (k ** 1.5)
    det_s_ub = (nuc_ub / k) ** k
    ub = (m / 2.0) * math.log10(m) + math.log10(det_s_ub)
    print(f"  {k:2d}-bordered H_{m}: nuclear-norm UB = {ub:.6f} (vs #1: {ub - TARGET:+.6f})")

# 2. Construct Paley Type I H_48 (from p = 47 = 3 mod 4)
p = 47
leg = np.full(p, -1, dtype=int)
leg[0] = 0
for x in range(1, p):
    leg[(x * x) % p] = 1

H48 = np.ones((48, 48), dtype=np.int64)
for i in range(p):
    for j in range(p):
        if i == j:
            H48[i + 1, j + 1] = -1
        else:
            H48[i + 1, j + 1] = leg[(i - j) % p]
# Verify H48 * H48^T == 48 I
assert np.array_equal(H48 @ H48.T, 48 * np.eye(48, dtype=np.int64)), "H48 invalid!"
print("\nVerified Paley Type I H_48 (H48 @ H48.T == 48 I_48)!")

# 3. Optimize (U, V, W) for Paley H_48 using alternating exact maximization!
# Given U (48x3) and W (3x3), maximize |det(W - (1/48) V^T (H48^T U))| over V in {+/-1}^{48x3}
# Notice: for each column v_i of V, the i-th row of S = W - C is w_i - (1/48) v_i^T X where X = H48^T U (48x3)!
# Expanding det(S) along row i: det(S) = c_i . (w_i - (1/48) v_i^T X) = const - (1/48) v_i^T (X c_i)
# So the EXACT globally optimal v_i in {+/-1}^48 is simply v_i = -sign(X c_i) (or +sign(X c_i))!!
# AND symmetrically, given V and W, the EXACT globally optimal u_j in {+/-1}^48 is u_j = +/- sign((H48 V) d_j)!!
# That's EXACT BLOCK COORDINATE ASCENT (literally optimal 48-bit updates in 1 step)!!

rng = np.random.default_rng(2026)
H48f = H48.astype(float)
best_score = -1e9
best_mat = None

t0 = time.time()
for trial in range(200):
    U = rng.choice([-1.0, 1.0], size=(48, 3))
    V = rng.choice([-1.0, 1.0], size=(48, 3))
    W = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]) # det = -4
    if trial % 2 == 1:
        W = rng.choice([-1.0, 1.0], size=(3, 3))

    for it in range(25):
        # Update V rows (each v_i optimally)
        X = H48f.T @ U # (48, 3)
        S = W - (V.T @ X) / 48.0
        for i in range(3):
            # Cofactor vector of row i of S
            r1, r2 = [r for r in range(3) if r != i]
            cof = np.cross(S[r1], S[r2]) # sign doesn't matter for |det|
            # det(S) = +/- cof . (W[i] - (1/48) v_i^T X)
            # Try both +sign and -sign of (X @ cof) and pick larger |det|
            g = X @ cof
            v_pos = np.where(g >= 0, 1.0, -1.0)
            v_neg = -v_pos
            s_pos = W[i] - (v_pos @ X) / 48.0
            s_neg = W[i] - (v_neg @ X) / 48.0
            if abs(np.dot(cof, s_pos)) >= abs(np.dot(cof, s_neg)):
                V[:, i] = v_pos; S[i] = s_pos
            else:
                V[:, i] = v_neg; S[i] = s_neg

        # Update U columns (each u_j optimally)
        Y = H48f @ V # (48, 3)
        S = W - (Y.T @ U) / 48.0
        for j in range(3):
            c1, c2 = [c for c in range(3) if c != j]
            cof = np.cross(S[:, c1], S[:, c2])
            g = Y @ cof
            u_pos = np.where(g >= 0, 1.0, -1.0)
            u_neg = -u_pos
            s_pos = W[:, j] - (Y.T @ u_pos) / 48.0
            s_neg = W[:, j] - (Y.T @ u_neg) / 48.0
            if abs(np.dot(cof, s_pos)) >= abs(np.dot(cof, s_neg)):
                U[:, j] = u_pos; S[:, j] = s_pos
            else:
                U[:, j] = u_neg; S[:, j] = s_neg

        # Update W entries greedily
        C = (V.T @ (H48f.T @ U)) / 48.0
        for r in range(3):
            for c in range(3):
                W[r, c] = 1.0
                d1 = abs(np.linalg.det(W - C))
                W[r, c] = -1.0
                d2 = abs(np.linalg.det(W - C))
                W[r, c] = 1.0 if d1 >= d2 else -1.0

    detS = abs(np.linalg.det(W - (V.T @ H48f.T @ U) / 48.0))
    if detS > 1e-6:
        sc = 24 * math.log10(48) + math.log10(detS)
        if sc > best_score:
            best_score = sc
            A51 = np.zeros((51, 51), dtype=int)
            A51[:48, :48] = H48
            A51[:48, 48:] = U.astype(int)
            A51[48:, :48] = V.T.astype(int)
            A51[48:, 48:] = W.astype(int)
            best_mat = A51

print(f"Optimal 3-bordered Paley H_48 (200 alternating trials in {time.time()-t0:.2f}s):")
print(f"  Best |det(S)| = {10**(best_score - 24*math.log10(48)):.4f} (vs UB {ub_det_s:.4f})")
print(f"  Best log10|det(A51)| = {best_score:.6f} (vs #1 = {TARGET:.6f})")

# Save best 3-bordered H_48 for unrestricted SM-SA polishing!
with open("/tmp/h48_bordered_best.txt", "w") as f:
    for r in range(51):
        f.write(" ".join(str(x) for x in best_mat[r]) + "\n")
