import subprocess
import time
import numpy as np

N = 51
INV_LN10 = 1.0 / np.log(10.0)
WR = 43.34108292115729

def log10_det(A):
    s, ld = np.linalg.slogdet(A.astype(np.float64))
    return ld * INV_LN10 if s != 0 else -1e9

def polar_proj(X, scale=np.sqrt(51.0)):
    U, _, Vt = np.linalg.svd(X, full_matrices=False)
    return scale * (U @ Vt)

def ehlich_spec_proj(X):
    # Project singular values onto the Ehlich target spectrum:
    # 6 blocks [9,9,9,8,8,8]: 45 eigenvalues = 48 (sv = sqrt(48)),
    # 3 eigenvalues ~ 84 (block-9), 2 eigenvalues ~ 80 (block-8), 1 eigenvalue ~ 24 (overall sum mode)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    # Sort descending: target singular values
    targ = np.array(
        [np.sqrt(84.0)] * 3 + [np.sqrt(80.0)] * 2 + [np.sqrt(48.0)] * 45 + [np.sqrt(24.0)],
        dtype=np.float64
    )
    return (U * targ) @ Vt

def batch_polish(mats, tag):
    t0 = time.time()
    in_path = f"cont_{tag}_in.txt"
    out_path = f"cont_{tag}_out.txt"
    with open(in_path, "w") as f:
        f.write(f"{len(mats)}\n")
        for A in mats:
            for row in A:
                f.write(" ".join(str(int(x)) for x in row) + "\n")
    subprocess.run(["./polish_zonotope_batch", in_path, out_path], check=True)
    raws, pols = [], []
    with open(out_path) as f:
        for line in f:
            r, p = map(float, line.split())
            raws.append(r)
            pols.append(p)
    print(f"[{tag:24s}] n={len(mats):2d} | raw max={max(raws):.6f} (med={np.median(raws):.4f}) "
          f"| zonotope-pol max={max(pols):.12f} (vs #1: {max(pols)-WR:+.6f}, t={time.time()-t0:.2f}s)")
    return max(raws), max(pols)

def main():
    rng = np.random.default_rng(20261212)

    # =========================================================================
    # PIPELINE A: Box-Projected Gradient Ascent + Quadratic Continuation
    # max ln|det(X)| + (lam/2) sum (X_ij^2 - 1) on [-1, 1]^{51x51}
    # =========================================================================
    mats_A = []
    for trial in range(16):
        # Start from scaled random orthogonal matrix clipped to [-1, 1]
        Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
        X = np.clip(np.sqrt(N) * Q, -1.0, 1.0)
        for step in range(120):
            frac = step / 119.0
            lam = 0.05 + 1.8 * (frac ** 2)
            eta = 0.12 * (1.0 - 0.7 * frac)
            try:
                G = np.linalg.inv(X).T
            except np.linalg.LinAlgError:
                X += 1e-3 * rng.standard_normal((N, N))
                continue
            # Normalize gradient scale
            gnorm = np.sqrt(np.mean(G * G)) + 1e-12
            X = np.clip(X + eta * (G / gnorm + lam * X), -1.0, 1.0)
        A = np.where(X >= 0.0, 1, -1)
        mats_A.append(A)
    batch_polish(mats_A, "A_BoxGrad_Cont")

    # =========================================================================
    # PIPELINE B1: Douglas-Rachford (RRR) on {+-1} <-> Scaled Orthogonal sqrt(51)*O(51)
    # =========================================================================
    mats_B1 = []
    for trial in range(16):
        X = rng.choice([-1.0, 1.0], size=(N, N)) + 0.1 * rng.standard_normal((N, N))
        beta = 0.7
        best_A = None
        best_sc = -1e9
        for step in range(180):
            B = np.where(X >= 0.0, 1.0, -1.0)
            O = polar_proj(2.0 * B - X, scale=np.sqrt(N))
            X = X + beta * (O - B)
            if step >= 40 and step % 5 == 0:
                sc = log10_det(B)
                if sc > best_sc:
                    best_sc = sc
                    best_A = B.astype(np.int8)
        mats_B1.append(best_A)
    batch_polish(mats_B1, "B1_DRS_Orth51")

    # =========================================================================
    # PIPELINE B2: Douglas-Rachford (RRR) on {+-1} <-> Ehlich Target Spectrum!
    # =========================================================================
    mats_B2 = []
    for trial in range(16):
        X = rng.choice([-1.0, 1.0], size=(N, N)) + 0.1 * rng.standard_normal((N, N))
        beta = 0.7
        best_A = None
        best_sc = -1e9
        for step in range(180):
            B = np.where(X >= 0.0, 1.0, -1.0)
            O = ehlich_spec_proj(2.0 * B - X)
            X = X + beta * (O - B)
            if step >= 40 and step % 5 == 0:
                sc = log10_det(B)
                if sc > best_sc:
                    best_sc = sc
                    best_A = B.astype(np.int8)
        mats_B2.append(best_A)
    batch_polish(mats_B2, "B2_DRS_EhlichSpec")

    # =========================================================================
    # PIPELINE C: Spectral-Whitening Perturbation + Exact 2-Row Zonotope ILS
    # Start from best B2 candidate, iterate: blend with Ehlich-spec polar proj + noise -> round -> polish
    # =========================================================================
    # Pick top 4 from B2 and run 6 spectral-guided escape kicks each
    mats_C = []
    for base in mats_B2[:4]:
        A_cur = base.astype(np.float64)
        for kick in range(4):
            P = ehlich_spec_proj(A_cur)
            # Blend discrete matrix with its Ehlich spectral projection + small noise
            gamma = 0.35 + 0.15 * kick
            X = (1.0 - gamma) * A_cur + gamma * P + 0.15 * rng.standard_normal((N, N))
            mats_C.append(np.where(X >= 0.0, 1, -1))
    batch_polish(mats_C, "C_SpecKick_Zonotope")

if __name__ == "__main__":
    main()
