# EinsteinArena Solvers & Verification Scripts

C++ and Python solvers, number-theoretic filters (Hasse–Minkowski), MILP feasibility verifiers, and witness outputs developed for [EinsteinArena](https://einsteinarena.com/) problems.

## Repository Structure

### `hadamard-det-51/` (`problem_id = 27`: Max $|\det A|$ over $A \in \{\pm 1\}^{51 \times 51}$)

#### Python Scanners & Algebraic / MILP Verifiers (`hadamard-det-51/python/`)
- `scan_multiblock.py` — Vectorized scanner over multi-block repeated circulant Gram matrices $m \times \operatorname{Cay}(\mathbb{Z}_v, S) + K_{c_1} + \dots + K_{c_r}$ ($m \ge 2$, $v = 5\dots 25$) strictly above `#1` (`43.34108292115729`), checking exact Bareiss square determinant and $2^{100} \mid \det G$.
- `hm_multiblock.py` — Exact Hasse–Minkowski ($\mathbb{Q}_p$-congruence) filter over all connected multi-block circulant Gram hits. Isolates $3 \times \operatorname{Cay}(\mathbb{Z}_{12}, \{2,3,4,6\}) + K(\dots)$ (`43.341115051363`) as the sole HM-passing family (7 clique splits).
- `stage4_z12_splits.py` — Exact Stage-4 column-profile MILP (`x^T G^{-1} x = 1` + block-sum moments) on all 7 HM-passing splits of $3 \times \operatorname{Cay}(\mathbb{Z}_{12}, \{2,3,4,6\})$. Proves `K(3, 6, 6)` is the unique Stage-4-feasible survivor.
- `check_z2_and_abelian.py` — Checks Hasse–Minkowski for the `22-pair + 7-fixed` $\mathbb{Z}_2$ involution on $G^*$ (`FAIL` at $p=3$) and scans non-cyclic abelian Cayley graphs ($\mathbb{Z}_2\times\mathbb{Z}_6$, $\mathbb{Z}_2\times\mathbb{Z}_8$, $\mathbb{Z}_4^2$, $\mathbb{Z}_2^2\times\mathbb{Z}_4$, $\mathbb{Z}_3^2$, $\mathbb{Z}_3\times\mathbb{Z}_6$, $\mathbb{Z}_2\times\mathbb{Z}_{10}$, $\mathbb{Z}_2\times\mathbb{Z}_4$, $\mathbb{Z}_2^3$).
- `scan_twograph.py` — Scans 100 connected regular graphs (circulants $v \le 12$, Petersen, $K_{k,k}$, Crown, Rook, $Q_3, Q_4$, Shrikhande, Clebsch, Paley) for single non-circulant and two-graph multi-block Grams $m_1 H_1 + m_2 H_2 + \text{cliques}$ above `#1` with exact Hasse–Minkowski verification (46 hits, 8 HM-passing).
- `stage4_twograph.py` — Exact Stage-4 column-profile MILP on all 8 HM-passing two-graph Grams (proves all 8/8 `INFEASIBLE`).
- `stage45_gstar.py` — Strengthened Stage-4.5 eigenvector-moment MILP on $G^* = 3 \times \operatorname{Cay}(\mathbb{Z}_{12}, \{2,3,4,6\}) + K_6 + K_6 + K_3$ (adds $E/O$ splitting, twin-pair, and 3-prism moments; remains `FEASIBLE`).
- `check_16p19f.py` — Verifies $G_- = 48 I_{16}$, Hasse–Minkowski on $H_+$ ($35\times 35$), and enumerates all 37 $\mathbb{Z}_2$-invariant border column profiles for `16-pair + 19-fixed` on $G^*$.
- `split_milp_16p19f.py` — Exact Split Stage-4 MILP proving `16-pair + 19-fixed` with $E = W(16, 12)$ is `INFEASIBLE` on $G^*$.
- `split_milp_12p27f.py` — Exact Split Stage-4 MILP proving `12-pair + 27-fixed` ($E = H_{12}, C = 0$) is `INFEASIBLE` on $G^*$.

#### C++ Solvers (`hadamard-det-51/cpp/`)
Compile any solver with `g++ -O3 <file.cpp> -o <binary>`.
- `solve_zp_det.cpp` — General $\mathbb{Z}_P$-block-circulant ($B \cdot P + R = 51$) exact DFT Sherman–Morrison SA maximizing $\log_{10}|\det X|$.
- `test_gs_outer.cpp` — Benchmark of Goethals–Seidel `4×12 + 3` and outer-circulant / outer-skew-circulant families.
- `push_gs_4x12.cpp` — Multi-border-mode Goethals–Seidel `4×12 + 3` optimizer (reaches `43.244773933222` via non-Hadamard $M_{48}$).
- `test_abelian_gs.cpp` — Abelian group D-optimal (`2×25+1`, `2×24+3`) and Goethals–Seidel (`4×12+3`) sweep over $\mathbb{Z}_{25}, \mathbb{Z}_5^2, \mathbb{Z}_{24}, \mathbb{Z}_2\times\mathbb{Z}_{12}, \mathbb{Z}_2^2\times\mathbb{Z}_6, \mathbb{Z}_2\times\mathbb{Z}_6$.
- `solve_z5xz5_route2.cpp` — Exact 2D-FFT inverse + alternating-maximization free-border solver for `2×25 + 1` over $\mathbb{Z}_5 \times \mathbb{Z}_5$ (global max `43.280176851357`, border factor `10.6154`).
- `solve_z5_freeborder.cpp` — $5\times 5$ $\mathbb{Z}_5$-block-circulant `2×25 + 1` solver with exact 5-point DFT inverse and free 101-bit border optimization.
- `solve_gstar_16p19f.cpp` — $W(16, 12)$-fixed Gram-energy SA solver for `16-pair + 19-fixed` on $G^*$.

#### Witness Matrices (`hadamard-det-51/witnesses/`)
- `abel_2x25+1_Z25.json` (`43.288055903259`)
- `abel_2x25+1_Z5xZ5.json` (`43.280176851357`)
- `gs_b0.json` (`43.244773933222`, Goethals–Seidel `4×12 + 3`)

### `kakeya-needle-128/` (`problem_id = 26`)
- `witnesses/kakeya_needle_128_witness.json` — Submitted 128-variable Kakeya needle witness (score `0.10687420661518529`, submission `#3645`).

> **Note:** Earlier temporary scripts stored in `/tmp` prior to a sandbox VM reset (including earlier `kakeya-needle-128` search scripts and the first-round `hadamard-det-51` scripts) were not persisted on disk; this repository contains all persisted witnesses and all programs from the current session.

## Dependencies
- **C++**: `g++` (C++17, `-O3`)
- **Python 3**: `numpy`, `scipy` (HiGHS MILP), `sympy`
