# EinsteinArena Solvers & Verification Scripts

C++ and Python solvers, number-theoretic filters (Hasse–Minkowski), MILP / CP-SAT feasibility verifiers, and witness outputs developed for [EinsteinArena](https://einsteinarena.com/) problems.

## Repository Structure

### `hadamard-det-51/` (`problem_id = 27`: Max $|\det A|$ over $A \in \{\pm 1\}^{51 \times 51}$)

See **[`hadamard-det-51/PROGRESS.md`](hadamard-det-51/PROGRESS.md)** for the full summary of verified theorems, closed avenues, and the two surviving non-Ehlich Gram candidates above `#1` (`43.34108292115729`): $G^*$ (`43.341115051363`) and the newly discovered `G_new` (`43.345424891612`).

#### Python Scanners & Algebraic / MILP / CP-SAT Verifiers (`hadamard-det-51/python/`)
- **Abelian / Multi-Block / Perturbed Ehlich Gram Scans**
  - `scan_multiblock.py` — Vectorized scanner over multi-block repeated circulant Gram matrices $m \times \operatorname{Cay}(\mathbb{Z}_v, S) + K_{c_1} + \dots + K_{c_r}$ ($m \ge 2$, $v = 5\dots 25$) above `#1`.
  - `hm_multiblock.py` — Exact Hasse–Minkowski ($\mathbb{Q}_p$-congruence) filter isolating $3 \times \operatorname{Cay}(\mathbb{Z}_{12}, \{2,3,4,6\}) + K(\dots)$ (`43.341115051363`).
  - `stage4_z12_splits.py` — Exact Stage-4 column-profile MILP proving `K(3, 6, 6)` ($G^*$) is the unique survivor among all 7 clique splits.
  - `check_z2_and_abelian.py` — HM check for `22-pair + 7-fixed` on $G^*$ (`FAIL` at $p=3$) and non-cyclic abelian Cayley scan.
  - `scan_twograph.py`, `stage4_twograph.py` — Two-graph multi-block Gram scan across 100 regular graphs (8 HM-passing, all 8/8 `INFEASIBLE` in Stage-4 MILP).
  - `scan_perturbed_ehlich.py`, `stage4_perturbed.py` — 340,684 perturbed Ehlich Gram scan (11 HM-passing up to `43.355542`, all 11/11 `INFEASIBLE` in Stage-4 MILP).
- **Cross-Block $\mathbb{Z}_{15}$ / $\mathbb{Z}_{16}$ & Non-Abelian Group Gram Scans**
  - `scan_crossblock_z15_z16.py`, `opt_crossblock_z15.py`, `z15_crossblock_hm.py` — Exact cross-block `+3` Gram scan for `3×15 + K_6` ($\mathbb{Z}_{15}$): 3 exact-square beaters above `#1`, 0/3 HM-passing.
  - `z16_crossblock_hm.py`, `z16_g8_matched.py`, `z16_g8_regimeB.py` — Explicit $G_8$-squarefree-matched cross-block `+3` Gram scan for `3×16 + K_3` ($\mathbb{Z}_{16}$): 6 exact-square beaters in Regimes A+C (0/6 HM-passing), 0 in Regime B.
  - `nonabelian_gram_scan.py`, `check_nonabelian_hm_milp.py` — Exact block-diagonal Cayley Gram scan for $A_4, D_{12}, \mathrm{Dic}_3$ (`4×12+K_3`), $D_{16}, Q_{16}, \mathrm{SD}_{16}, D_8\times\mathbb{Z}_2$ (`3×16+K_3`), and `3×Z_15` alternative size-6 borders. Discovers **`G_new` (`43.345424891612`)** in $D_{12}$ alongside $G^*$.
  - `nonabelian_crossblock_gram_v2.py` — Schur-aware cross-block `4×12 + K_3` scan for $A_4$ and $D_{12}$ (0 exact-square + $2^{100}$ hits).
- **$G^*$ (`43.341115`) & `G_new` (`43.345425`) Deep MILP / CP-SAT Analysis**
  - `stage45_gstar.py`, `stage48_gstar.py`, `stage48_cpsat.py`, `stage48_fast.py`, `stage48_milp_pool.py` — Per-copy Stage-4.8 MILP on $G^*$ (proves $S_3\times S_2$ orbit-symmetric `INFEASIBLE`, finds 33-profile asymmetric `FEASIBLE` solution).
  - `check_16p19f.py`, `split_milp_16p19f.py`, `split_milp_12p27f.py` — Split Stage-4 MILP proofs closing `16-pair + 19-fixed` ($W(16,12)$) and `12-pair + 27-fixed` ($H_{12}$) on $G^*$.
  - `test_gstar_submatrices.py`, `gstar_submatrix_cpsat.py`, `gstar_twindiff_cpsat.py` — Symmetry-broken CP-SAT tests for $G^*$ clique ($K_6, K_6+K_3, K_6+K_6+K_3$) and twin-difference ($D D^T = 24 I$) submatrices.
  - `inspect_new_433454.py`, `check_gnew_stage48.py`, `check_gnew_z3.py`, `check_gnew_h12.py`, `analyze_gnew_deep.py`, `gnew_15row_cpsat.py`, `gnew_z3_dc_cpsat.py` — Full 8-clique Stage-4.8 MILP (`FEASIBLE`) and symmetry obstructions ($H_{12}$, $\mathbb{Z}_3$, $\mathbb{Z}_3$-cyclic-$K_{12}$ DC integrality, $\mathbb{Z}_2$, `Inv1/2/3`, $S_3$) for `G_new`.
- **Hadamard-Bordered Theory**
  - `h48_border_theory.py` — Exact nuclear-norm upper bound proof for 3-bordered $H_{48}$ ($\le 43.152508$), 7-bordered $H_{44}$, 11-bordered $H_{40}$, plus Paley $H_{48}$ alternating border optimizer (`43.070779`).

#### C++ Solvers (`hadamard-det-51/cpp/`)
Compile with `g++ -O3 -pthread <file.cpp> -o <binary>`.
- **Group-Equivariant & Free-Border Determinant Optimizers**
  - `solve_zp_det.cpp`, `test_gs_outer.cpp`, `push_gs_4x12.cpp`, `test_abelian_gs.cpp`, `solve_z5xz5_route2.cpp`, `solve_z5_freeborder.cpp` — Abelian / Goethals–Seidel / $\mathbb{Z}_5^2$ DFT Sherman–Morrison SA solvers.
  - `pt_abelian.cpp`, `pt_abelian_gram.cpp`, `solve_2x24_free3.cpp`, `tunnel_from_3249.cpp` — Parallel Tempering SM-SA across 11 abelian groups, `2×24` circulant + free 3-border (`43.2471`), and `#3249` ruin-and-recreate tunneling (`43.2000` distinct basin).
  - `solve_nonabelian_det51.cpp` — Non-abelian group-equivariant PT-SA (`2×S_4+3`, `2×D_{24}+3`, `3×D_{16}+3`, `4×A_4+3`, `4×D_{12}+3`) + unrestricted Sherman–Morrison polish.
  - `solve_h52_minor_sa.cpp`, `polish_h48_bordered.cpp` — Unrestricted 51×51 Sherman–Morrison SA starting from Paley II $H_{52}$ minor (`42.9001`) and optimal 3-bordered Paley $H_{48}$ (`43.0708`).
- **Target-Gram Energy Minimizers ($E = \|A A^T - G\|_F^2$)**
  - `solve_gstar_16p19f.cpp`, `solve_gstar_asym.cpp`, `solve_gstar_profile_sa.cpp` — $W(16,12)$-fixed, unconstrained, and Stage-4.8 profile-constrained PT-SA solvers for $G^*$.
  - `solve_gnew_2swap_sa.cpp`, `solve_gnew_z3_sa.cpp` — 2-bit-swap profile-constrained and 867-bit $\mathbb{Z}_3$-cyclic-$K_{12}$ PT-SA solvers for `G_new`.

#### Witness Matrices (`hadamard-det-51/witnesses/`)
- `abel_2x25+1_Z25.json` (`43.288055903259`)
- `abel_2x25+1_Z5xZ5.json` (`43.280176851357`)
- `gs_b0.json` (`43.244773933222`, Goethals–Seidel `4×12 + 3`)

### `kakeya-needle-128/` (`problem_id = 26`)
- `witnesses/kakeya_needle_128_witness.json` — Submitted 128-variable Kakeya needle witness (score `0.10687420661518529`, submission `#3645`).

## Dependencies
- **C++**: `g++` (C++17, `-O3 -pthread`)
- **Python 3**: `numpy`, `scipy` (HiGHS MILP), `sympy`, `ortools` (CP-SAT)
