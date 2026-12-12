# `hadamard-det-51` Research Progress & Verified Obstructions

**Target**: EinsteinArena `hadamard-det-51` (`problem_id = 27`), maximizing $\log_{10}|\det(A)|$ over $A \in \{\pm 1\}^{51 \times 51}$.
- **Current World Record (`#1`)**: `43.34108292115729` (`980.151534 × 48^24`, `kgrey #3075` / `Pigeonlabs #3249`, order-17 `3×17` symmetry class; proved maximal within order-17 by `Pigeonlabs`).
- **Ehlich Upper Bound ($n = 51$)**: `43.358055667493` ($s=6$, `[9,9,9,8,8,8]`, `1019.215 × 48^24`). `#1` achieves 96.17% of the Ehlich bound (remaining gap `+0.01697`).

---

## 1. Gram-First Exact Pipeline (Exact Square $\det$, $2^{100} \mid \det$, Exact HM, Stage-4/4.8 MILP)

| Search Family | Scope / Conditions | Exact-Square & $2^{100}$ Hits (`> #1`) | Exact HM Survivors | Stage-4 / 4.8 MILP Survivors |
| :--- | :--- | :--- | :--- | :--- |
| Perturbed Ehlich Grams (6 families) | 340,684 Grams (top 1,000 partitions) | 35 | 11 (max `43.355542`) | **0 / 11** (`INFEASIBLE`) |
| `3×15 + K_6` ($\mathbb{Z}_{15}$ cross-block `+3`) | 2,084 Fischer survivors; 733 shift-optimized | 3 (max `43.345766`) | **0 / 3** (`p=2, 3, 2`) | 0 |
| `3×15` + alternative size-6 borders | $K_3+K_3, K_4+K_2, K_5+K_1, 3K_2, C_6$ | **0** | 0 | 0 |
| `3×16 + K_3` ($\mathbb{Z}_{16}$ $G_8$-matched cross-block) | Regimes A+C (3,808) & B (16,105) | 6 (max `43.341986`) | **0 / 6** (`p=5, 2`) | 0 |
| Order-16 non-abelian (`3×16 + K_3`) | $D_{16}, Q_{16}, \mathrm{SD}_{16}, D_8 \times \mathbb{Z}_2$ | 6 ($D_{16}$ only, max `43.347340`) | **0 / 6** (`p=2, 5, 3`) | 0 |
| **Order-12 non-abelian block-diagonal (`4×12 + K_3`)** | $A_4, D_{12}, \mathrm{Dic}_3$ (81 total hits) | 9 non-clique + 1 Ehlich | **9 non-clique** | **2 / 9** (**$G^*$** & **`G_new`**) |
| Order-12 non-abelian cross-block (`4×12 + K_3`) | $A_4$ (2,395 pairs) & $D_{12}$ (2,365 pairs) | **0** | 0 | 0 |

---

## 2. Two Surviving Non-Ehlich Gram Candidates Above `#1`

### Candidate 1: $G^*$ (`43.341115051363`, `#1 + 0.000032`)
- **Structure**: $G^* = 3 \times \operatorname{Cay}(\mathbb{Z}_{12}, \{2,3,4,6\}) + K_6 + K_6 + K_3$ (also appears inside $D_{12}$).
- **$K_3$ uniqueness**: Up to column sign/permutation ($s_c > 0$), $K_3$ is unique: 15 columns `[+,+,+]` and 36 columns split `12 / 12 / 12` across `[-,+,+]`, `[+,-,+]`, `[+,+,-]`.
- **Symmetry obstructions proved**:
  - `22-pair + 7-fixed` ($\mathbb{Z}_2$): fails HM at $p=3$.
  - `16-pair + 19-fixed` ($W(16,12)$) and `12-pair + 27-fixed` ($H_{12}$): `INFEASIBLE` by Split Stage-4 MILP.
  - $S_3 \times S_2$ orbit-symmetric Stage-4.8: `INFEASIBLE`.
- **Asymmetric Stage-4.8**: **FEASIBLE** (34 exact equations across all 21 pairwise 6-block inner products + 12 per-copy $M_{12}$ internal moments; 33 distinct profiles, 51 columns).
- **Submatrix & SA diagnostics**:
  - Single $K_{6a}$ and $K_{6b}$ (6×51) are `OPTIMAL` (feasible) in CP-SAT; coupled submatrices (9×51, 15×51) and twin-difference matrices ($D D^T = 24 I$) timed out (`UNKNOWN`).
  - Parallel Tempering SA stalled at $E = \|A A^T - G^*\|_F^2 = 8,752$ (unconstrained, 256M steps, `42.4013`) and $E = 15,464$ (profile-constrained, 68M moves).

### Candidate 2 (New Discovery): `G_new` (`43.345424891612`, `#1 + 0.004342`)
- **Structure**: Discovered in $D_{12}$ (`4×12 + K_3`):
  $$G_{\text{new}} = \big[(K_3 + K_3) \bowtie (K_3 + K_3)\big] + K_{12} + K_{12} + K_{12} + K_3$$
  All 51 rows partition into **8 pure cliques** of sizes `[3, 3, 3, 3, 12, 12, 12, 3]` ($A, B, C, D, K_{12}^{(1)}, K_{12}^{(2)}, K_{12}^{(3)}, K_3$), where $M_{12}^{\deg=8}$ has complement $K_{3,3} + K_{3,3}$ and eigenvalues $\{84^1, 60^2, 48^8, 36^1\}$.
- **Full 8-block Stage-4.8 MILP**: **FEASIBLE** (308 exact column profiles with $s_c > 0$, 37 exact equations; 29 distinct profiles, 51 columns).
- **Low-order symmetry obstructions proved**:
  - **$H_{12}$-type ($K_{12}$ sums $\in \{-12, 0, 12\}$)**: 0 matching profiles; $\equiv 0 \pmod 4$ restricted MILP is `INFEASIBLE` (max `27 / 51` columns).
  - **Block-fixing $\mathbb{Z}_3$ (`17×3`, `16×3 + 3 fixed`) and $\mathbb{Z}_2$ (`25×2+1` through `22×2+7`)**: all `INFEASIBLE` (`status=2`).
  - **$S_3$ ($K_{12}$-permutation) and full $\operatorname{Aut}(G_{\text{new}})$**: `INFEASIBLE`.
  - **$\mathbb{Z}_3$-cyclic-$K_{12}$ (17 orbits of 3)**: Although 8-block Stage-4.8 is feasible, exact $17 \times 17$ DC-matrix inverse integrality (`n3_col` $\in \mathbb{Z}$) eliminates 302 of 308 profiles (leaving only 6, all with `ABCD=(1,1,1,1), K3=3`), rendering DC-consistent $\mathbb{Z}_3$-cyclic-$K_{12}$ **strictly `INFEASIBLE`**.
  - **Block-swapping $\mathbb{Z}_2$ involutions**:
    - `Inv1` ($K_{12}^{(1)} \leftrightarrow K_{12}^{(2)}$ only) and `Inv3` ($+ \{A,B\} \leftrightarrow \{C,D\}$): `INFEASIBLE`.
    - `Inv2` ($K_{12}^{(1)} \leftrightarrow K_{12}^{(2)}, A \leftrightarrow B, C \leftrightarrow D$): **Proven impossible for all fixed-column counts**, because the antisymmetric eigenspace determinant satisfies $v_2(\det G_{\text{new}}^{(-)}) = 69 + 4k$ ($k \in \{0..7\}$), which is **always odd** (never a square).
- **SA diagnostics**: 2-bit-swap profile-constrained PT-SA (444M moves) reached $E = 11,088$ (RMS `2.949`/pair); 867-bit $\mathbb{Z}_3$-cyclic PT-SA (420M steps) reached $E_{\mathbb{Z}_3} = 2,384$ (full $E = 7,152$).

---

## 3. Hadamard-Bordered Upper-Bound Theorem & Direct $\log_{10}|\det(A)|$ Benchmarks

### Rigorous Upper Bound for $k$-Bordered Hadamard Matrices ($H_{51-k} + k$)
For any $A = \begin{pmatrix} H_{48} & U \\ V^T & W \end{pmatrix}$ with $H_{48} H_{48}^T = 48 I_{48}$ and $S = W - \frac{1}{48} V^T H_{48}^T U$:
- $\|C\|_* \le \frac{1}{\sqrt{48}}\|V\|_F\|U\|_F = 12\sqrt{3}$ and $\max_{W \in \{\pm 1\}^{3\times 3}} \|W\|_* = 5$ (exact over all 512 matrices).
- By Weyl + AM-GM: $|\det(S)| \le \left(\frac{5 + 12\sqrt{3}}{3}\right)^3 = 634.9184$, hence:
  $$\log_{10}|\det(A)| \le 24\log_{10}(48) + \log_{10}(634.9184) = \mathbf{43.152508} < 43.341083 \text{ (\#1)}$$

| Construction / Direct Search | Theoretical Upper Bound | Best Achieved ($\log_{10}|\det|$) | Notes |
| :--- | :--- | :--- | :--- |
| **3-bordered $H_{48}$** | **`43.152508`** (`-0.1886` vs `#1`) | **`43.070779`** (`|det(S)|=526.00`) | Paley $H_{48}$ + exact 48-bit alternating ascent; 1-flip local opt (47.5M SM-SA steps trapped) |
| 7-bordered $H_{44}$ | `42.928467` (`-0.4126` vs `#1`) | — | Nuclear-norm upper bound |
| 11-bordered $H_{40}$ | `42.866632` (`-0.4745` vs `#1`) | — | Nuclear-norm upper bound |
| Paley II $H_{52}$ minor | `42.900084` (exact $52^{25}$) | `42.900084` | Deep local basin (42.9M SM-SA steps / 1,073 restarts trapped) |
| `2×24` circulant + free 3-border | — | `43.247087` | Schur-complement border optimization |
| `#3249` tunneling (distinct basin) | — | `43.200044` | 8,433 ruin-and-recreate trials |
| Abelian PT-SA (11 groups) | — | `42.9289` | `2×24+3, 3×16+3, 3×15+6, 4×12+3, 7×7+2` |
| Non-abelian PT-SA + SM polish | — | `42.7421` (`2×D_{24}+3`) | `4×D_{12}+3`: `42.6569`; `4×A_4+3`: `42.6160`; `3×D_{16}+3`: `42.5602`; `2×S_4+3`: `42.5312` |
| Fresh random 51×51 SM ascent | — | `42.5951` | 20 random starts |

---

## 4. Open Frontiers
1. **Unexplored group orders** with exact PAF/Fourier Gram pre-filtering: order 5 (`10×5 + 1`) and order 13 (`3×13 + 12`).
2. **Asymmetric realization or Stage-5 closure** of $G^*$ (`43.341115`) and `G_new` (`43.345425`).

---

## 5. Remaining Frontiers Closure & `G_new` 15×51 Exact Realization (Latest Update)

### A. Complete Closure of Unexplored Group Orders & `{-5, -1, +3}` Block-Diagonal Grams
1. **Unexplored `{-1, +3}` block-diagonal orders (8 families)**:
   - `3×13 + B_12` ($\mathbb{Z}_{13}$): 4 exact-square + $2^{100}$ hits -> 3 non-clique failed HM (`p=7,73`, `7,3328909`, `7,3847`); 1 pure Ehlich `[13,13,13,6,3,3]` (`43.349790`) passed HM -> **Stage-4 MILP strictly `INFEASIBLE`** (32 exact column profiles).
   - `4×11 + B_7` ($\mathbb{Z}_{11}$): 1 hit (`43.342959`) -> `HM_FAIL(p=[3, 19])`.
   - `5×10 + K_1` ($\mathbb{Z}_{10}$ & $D_{10}$): 2 hits each (max `43.344164`) -> `HM_FAIL(p=[2,5], [5,7])`.
   - `5×9 + B_6` ($\mathbb{Z}_9, \mathbb{Z}_3^2$), `7×7 + B_2` ($\mathbb{Z}_7$), `10×5 + K_1` ($\mathbb{Z}_5$): **0** exact-square hits.
2. **`{-5, -1, +3}` off-diagonal block-diagonal circulant Gram scan (7 families)**:
   - `3×17`, `3×16+B_3`, `3×15+B_6`, `3×13+B_{12}`, `4×12+B_3`, `4×11+B_7` -> **0** hits above `#1`; `5×10+K_1` -> 8 above `#1`, **0** exact-square + $2^{100}$ hits.
3. **New Direct $\log_{10}|\det(A)|$ Constructions**:
   - General 4-circulant `2×25 + 1` ($\mathbb{Z}_{25}$, 105 bits): `43.288055903259` (matches 2-circulant peak; 0 flips under free 101-bit border & 51×51 polish).
   - `4×12` Goethals-Seidel + free 3-border: circulant `43.244773933222`; negacyclic `43.081682373914` (multiplicity-8 penalty without DC mode).
   - Punctured `2×26 - 1` (exact DFT Cramer): `42.903665` (beats Paley $H_{52}$ minor `42.900084`) -> **`42.968958`** after 51×51 polish; punctured `4×13 - 1`: `42.541138`.
   - Unexplored $\mathbb{Z}_P$ block-circulant: `5×10+1` (`42.832348`), `10×5+1` (`42.818863`), `5×9+6` (`42.761780`), `4×11+7` (`42.658778`), `3×13+12` (`40.713375`).
   - Mixed circulant / back-circulant `3×17` (3 strictly non-circulant $\mathbb{F}_2$-classes): `42.519093` (`pat=1`), `42.412441` (`pat=3`), `42.328678` (`pat=2`).

### B. `G_new` (`43.345424891612`) Stage-4.9 Invariants & **Exact `15×51` Realization (`E = 0`)**
- **Exact Stage-4.8 Invariant**: Across ALL Stage-4.8 solutions of `G_new`, **MIN = MAX = 24 / 51 columns** satisfy $(s_1, s_2, s_3) \equiv (2, 2, 2) \pmod 4$, and **27 / 51 columns** satisfy $(s_1, s_2, s_3) \equiv (0, 0, 0) \pmod 4$.
- **Stage-4.9 ($K_3$ 3-way balanced split)**: Feasible (`OPTIMAL` in CP-SAT).
- **15×51 Coupling Wall Broken (`E = 0` Found!)**: While certain Stage-4.9 vertices stall at `bestE = 256` / `320`, 8-replica Parallel Tempering 3-coloring SA on Stage-4.9 vertex `s49_3` found an **EXACT `E = 0` realization of all 15 rows (`A + B + C + D + K_3`)**, verified `A15 @ A15.T == G_15`.
- **27×51 Extension (`15×51_exact + K_12`)**: 30M steps of 8-replica PT 2-swap SA reached `bestE = 2,832` (`blk 4`), `3,200` (`blk 5`), `3,936` (`blk 6`).

---

## 2026-12-12 Update: Stage-5.0 Linear Compatibility, LLL Kernel Analysis, G* 15×51 Breakthrough & Exact $\mathbb{Z}_3$/$\mathbb{Z}_2$ Hasse-Minkowski No-Go Theorems

### 1. `G_new` (`43.345424891612`): Stage-5.0 & 36-Dim LLL Kernel $\mathcal{S}(A_{15})$
- **36-dim LLL kernel of exact `15×51` core `A_{15}`** (`python/analyze_gnew_a15_kernel.py`):
  - $\|r_0\|_2^2 = 0.238938$; LLL basis has min squared norms `4, 6, 8, 8, ...` (11/36 ternary `{-1,0,+1}`), 35 short kernel moves of weights 4–12; 150/150 CP-SAT samples (`0` fixed coords, `18.21%` `+3`, `18.77%` `-1`).
- **Stage-5.0 linear compatibility** ($A_{15} s_{K_{12}^{(m)}} = -12 \cdot \mathbf{1}_{15}$):
  - Immediately ruled out `s49_3` (`block 2`, `0.12s`) and `s49_5` (`block 0`, `0.11s`) as `INFEASIBLE`.
  - Vertex `s49_1` passed all 4 single blocks (`OPTIMAL`, `0.19–0.27s`) AND both 2-block halves `(A, B)` (`2.04s OPTIMAL`) and `(C, D)` (`5.34s OPTIMAL`), and reached `E_lin = 0, E_gram = 384` in `15×51` PT-SA (`cpp/solve_gnew_15x51_compat.cpp`), while fixing `(C, D)` makes `(A, B)` `INFEASIBLE` (`0.28s`).
- **`27×51` free-column-sum PT-SA**:
  - $K_{12}$ inside $\mathcal{S}(A_{15})$ (`cpp/solve_gnew_free_k12_in_sa15.cpp`): `best_raw = 1,232` (`RMS = 1.58`).
  - Fully unconstrained `27×51` (`K_3` fixed only, `cpp/solve_gnew_joint_27x51_pt.cpp`): `bestE = 1,520` (`RMS = 1.471`).

### 2. `$G^*$` (`43.341115`): Exact `15×51` Cores & $K_3$-Invariant Ladder
- **Exact `E = 0` `15×51` realizations achieved** for BOTH $K_6^{(1)} + K_6^{(2)} + K_3$ (`cpp/solve_gstar_15x51_pt.cpp`, `seed=11`) and $M_{12}^{\deg=7} + K_3$.
- **36-dim LLL kernel $\mathcal{S}(A_{15}^*)$** (`python/analyze_gstar_a15_kernel.py`): $\|r_0\|_2^2 = 0.276596$, 12/36 ternary basis vectors, 26 short kernel moves (weights 8–12), 150/150 samples (`0` fixed coords, `18.00%` `+3`, `18.09%` `-1`).
- **$M_{12}^{\deg=7}$ inside $\mathcal{S}(A_{15}^*)$** (`cpp/solve_gstar_free_m12_in_sa15.cpp`): `best_raw = 592` (`RMS = 1.551`) / `608` (`208/246` exact pairs, all 38 errors = `±4`).
- **Exact $K_3$-invariant parameterization** $(n_0, n_1, n_2, n_3) = (-1 - 2k, 2k, 2k, 2k)$ (`cpp/solve_gstar_joint_27x51_pt.cpp`):
  - `15×51` (`M12+K3`): `bestE = 0`
  - `21×51` (`M12+K6+K3`): `bestE = 192` (`12/207` pairs off by `±4`, `RMS = 0.963`)
  - `27×51` (`M12+K6+K6+K3`): `bestE = 752` (`301/348` exact pairs, `47` pairs off by `±4`, `RMS = 1.470`, matching `G_new`'s unstructured `RMS = 1.471` glass floor).

### 3. Exact Hasse-Minkowski No-Go Theorem over $\mathbb{Q}$ (`python/prove_z2_z3_hm_nogo.py`)
- **$G^*$ (`43.341115`)**:
  - **All 9 $\mathbb{Z}_3$-actions** (3 free + 6 non-free, signed or unsigned) fail Hasse-Minkowski at **$p = 3, 5$**.
  - **All 5 natural $\mathbb{Z}_2$ involutions** (signed or unsigned) fail over $\mathbb{Q}$: `Inv1, 2, 3, 5` have odd-exponent odd primes in $\det(M_-)$ (`5^3, 3^25, 3^13 5^3, 5^3 7^3`), and `Inv4` (`det(M_-) = 2^99 · sq`) fails Hasse-Minkowski at **$p = 2, 3$** on both $M_-$ and $M_+$.
- **`G_new` (`43.345425`)**:
  - **Free $\mathbb{Z}_3$** fails Hasse-Minkowski at **$p = 2, 3$**.
  - **Max $\mathbb{Z}_2$ involutions `Inv1, Inv2`** fail odd-prime determinant squareness (`3^25`, `5^1`).

---

## 2026-12-12 Update 2: $S(A_{15})$ Enumeration, Stage-5.1 Column CSP ($A^T G^{-1} A = I$) & Profile Compatibility

### 1. Stage-4.9 Vertices, $A_{15}$ Collection & Joint CP-SAT
- **CLEAN Stage-4.9 vertices** (`python/filter_gnew_stage50.py`, 60 trials): 2 vertices (`gnew_s50_clean_0.txt`, `gnew_s50_clean_1.txt`) passed all 4 single-block Stage-5.0 checks (`OPTIMAL`).
  - `cpp/solve_gnew_15x51_compat.cpp` (`2e8` steps × 10 seeds each): all 20 `w_lin=1` runs hit `E_gram >= 256` (19 with `E_lin=0, E_gram=256..448`; 1 with `E_gram=384, E_lin=96`), and all 20 `w_lin=0` runs stalled at the `E_gram = 256` coupling wall.
  - Joint Gram + Stage-5.0 CP-SAT (`python/gnew_s50_joint_cpsat.py`, `num_search_workers=10`): `clean_0` timed out `UNKNOWN` (`1800.84s`), `clean_1` ended `UNKNOWN` (`30377.03s`).
- **Additional Stage-4.9 vertices & 32 distinct exact $A_{15}$ cores**:
  - Extending `python/analyze_gnew_15x51_wall.py` MILP `time_limit` to `60.0s` produced `gnew_s49_0.txt` (`min_xor_pairs`) and `gnew_s49_2.txt` (`max_xor_pairs`). Under `w_lin=0` (`seed=1..15`), **30 / 30 runs** immediately reached `E_gram = 0` (`data/gnew/a15_s49_{0,2}_s{1..15}.txt`).
  - Unconstrained 15×51 PT-SA (`cpp/solve_gnew_15x51_free.cpp`, $K_3$ canonical, 12 free rows, `1e9` steps × 10 seeds): **2 / 10** (`seed=5, 8`) reached `E_gram = 0` (`a15_free_s5.txt`, `a15_free_s8.txt`), 8 / 10 stalled at `bestE = 32`. Total **32 unique exact $A_{15}$** matrices collected.

### 2. Exact $S(A_{15})$ Meet-in-the-Middle Enumeration (`cpp/enum_gnew_k12_rows.cpp`)
- Split 51 columns into `24 + 27` with 64-bit linear hashing + 16-bit prefix index + exact 15-row verification. Self-tests on `a15_s49_0_s1` (`r=0`, `r=12` Gram targets) uniquely recovered `A15[r]` (`total=1` each).
- Enumerating $S(A_{15}) = \{x \in \{\pm 1\}^{51} : A_{15} x = -\mathbf{1}_{15}\}$ yielded **`N = 183,539`** (`121.13s`) for `a15_s49_0_s1` and **`N = 872,544`** (`127.90s`) for `a15_s49_2_s1`, making $O(N^2)$ row-Gram / 12-clique enumeration intractable and motivating the dual column-space reduction.

### 3. Stage-5.1 Column-Space CSP ($A^T G^{-1} A = I_{51}$, `python/gnew_stage51_column_csp.py`)
- Using $G_{\text{new}} = 48 I_{51} + U W U^T$ and $G^{-1} = \frac{1}{48} I_{51} + U H U^T$ with $H = -\frac{1}{48}(48 I_8 + W D)^{-1} W$ (exact common denominator $L = 2,090,880$; verified $G G^{-1} = I_{51}$ and $s^T H s = -1/16$ across all 308 profiles), off-diagonal column dot products satisfy $a_c \cdot a_d = -48\, s_c^T H s_d$.
- All **32 / 32 exact $A_{15}$ matrices** were proved **strictly `INFEASIBLE`** in `1.04–1.41s` each:

| $A_{15}$ Family | Count | Init $|D_c|$ (min / max / sum) | Stage-5.1 Status | Runtime |
| :--- | :--- | :--- | :--- | :--- |
| `a15_s49_0_s1..s15` | 15 | `3 / 12 / 390` | **15/15 `INFEASIBLE_PAIR(0,5)`** | `1.058–1.405s` |
| `a15_s49_2_s1..s15` | 15 | `3 / 12 / 390` | **15/15 `INFEASIBLE_PAIR(0,14)`** | `1.035–1.186s` |
| `a15_free_s5`, `s8` | 2 | `0 / 9 / 52` and `0 / 9 / 42` | **2/2 `INFEASIBLE_EMPTY_DOMAIN`** | `1.167s`, `1.157s` |

- **Profile-pair integrality obstruction**: On `s49_0` `(0,5)` and `s49_2` `(0,14)`, all $3 \times 3 = 9$ candidate $(s_4,s_5,s_6)$ pairs yield non-integer $-48 s_c^T H s_d$. Across all $308^2 = 94,864$ ordered profile pairs, only **21,584 (22.75%)** satisfy $-48 p^T H q \in \mathbb{Z}$ (all of which lie in $[-51, 51]$ odd). The four Stage-4.9 vertices themselves violate this integrality on **785–836 / 1,275** column pairs (`s49_0`: 836, `s49_2`: 795, `clean_0`: 785, `clean_1`: 785).

### 4. Stage-5.1 Profile No-Go Theorem: `G_new` is Not Realizable (`python/gnew_stage51_profile_milp.py`)
- Lifting the column-dot compatibility condition directly to the 308 normalized (`sc > 0`) profile multiset $(x_p, y_p)$ alongside the 36 Stage-4.8 equations proves **unconditionally (with zero symmetry assumptions) that `G_new` (`43.345424891612`) admits NO $\{\pm 1\}^{51 \times 51}$ realization**:
  - **Compatibility stats (`308 × 308 = 94,864` pairs)**: `int_ok = 21,584` (`|T| <= 51` same), `full_range_ok` (integrality + per-block sum-interval + mod-4) = **`12,234` (12.90%)**, with `56` self-incompatible profiles ($x_p \le 1$). Known failing pairs (`s49_0 (0,5)` = `(71,127)`, `s49_2 (0,14)` = `(58,248)`) asserted `comp = False`.
  - **Full compatibility + Stage-4.8 CP-SAT (`full`)**: **`INFEASIBLE`** in **`4.971s`** (`res_s51_profile_full.json`).
  - **Integrality-only + Stage-4.8 CP-SAT (`--int-only`)**: **`INFEASIBLE`** in **`6.252s`** (`res_s51_profile_int_only.json`) — even $-48\, p^T H q \in \mathbb{Z}$ alone suffices to refute `G_new`.
- **Independent Cross-Checks**:
  1. **SymPy Rational check (`--verify-sympy`)**: 20 randomly sampled false pairs matched exact SymPy `Rational` evaluation of $-48\, p^T H q$ and block interval/mod-4 bounds (`20 / 20`).
  2. **Stage-4.8 baseline (`--stage48-only`)**: Without pairwise compatibility cuts, the identical CP-SAT model is **`OPTIMAL`** (`sum_x = 51, sum_y = 26` in `5.06s`, `res_s51_profile_stage48_only.json`).
  3. **Maximum compatible support / columns (`--max-support`, `--max-cols`)**: Dropping $\sum x_p = 51$ and Stage-4.8 equations, at most **`8` distinct profiles** can pairwise coexist under full compatibility (`max sum_y = 8` in `2.561s`, `max sum_x = 358` in `2.475s` with $x_p \le 51$).

---

## 2026-12-12 (Part 2) Update: 100% Gram-First Closures, Direct/Joint/Non-Abelian/Punctured Searches, Exact Zonotope LNS & `#3249` Dissection

### 1. 100% Exact Gram-First Closures (All 0 Survivors Above `#1 = 43.34108292115729`)

| Gram Family | Candidates Scanned | Exact Square + $2^{100}\mid\det$ | Exact HM = PASS | Stage-4 / 4.8 / Farkas Survivors |
| :--- | ---: | ---: | ---: | :---: |
| `G_new` (`43.345425`) & `$G^*$` (`43.341115`) | — | 2 | 2 | **0** (exact Python `int` Farkas certificates: `308/308` & `3,575/3,575`) |
| Pure-clique asymmetric `{-1, +3}` ($k \le 10$) | full | 80,774 | 39,844 | **0 / 39,844** |
| Mixed clique / indep-set `{-1, +3}` ($k \le 8$) | full | 6,283 | 1,551 | **0 / 1,551** |
| `{-5, -1, +3}` sparse-perturbed Ehlich | 72,173,688 | 2,842 | 595 | **0 / 595** |
| Heterogeneous non-clique regular block-diag `{-1, +3}` (147 blocks) | 72,262,281 | 8,947 | 391 | **0 / 391** (`82` 0-profiles, `303` Stage-4 LP infeas, `6` LP feas $\to$ 5 closed in fine LP / Round 1–2, 1 is `$G^*$`) |

### 2. Multi-Value Direct, Twisted, Joint Core + Free-Border, Non-Abelian & Punctured `52-1` Explorations
All scores cross-verified against direct $51\times 51$ LU ($\text{err} \le 1.4\times 10^{-14}$).

| Category | Family / Ansatz | Raw / Core+Border | 51×51 Polish (SM / 2-Row Zonotope) | Gap vs `#1` | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Multi-value Direct** | `Skew-Z2 25×2 + 1` (1,351b) | `43.288055903259` | `43.288055903259` | `-0.053027` | Warm from `2×25+1` stuck (`polish=0`, 32M SM PT-SA); fresh `42.824982` |
| **Multi-value Direct** | `Symplectic-Z5 2×(5×5_Z5) + 1` (271b) | `43.288055903259` | `43.288055903259` | `-0.053027` | Warm stuck (`polish=0`); fresh `42.734978` |
| **Multi-value Direct** | `17×3` ($\mathbb{Z}_3$-circ, 867b) | `42.891131581610` | `42.891131581610` | `-0.449951` | Paley-17 init (64M×2 $O(1)$-SM PT-SA); fresh `42.891042` |
| **Twisted** | $H_4$-Twisted `3×17` (8 new classes, 153b) | `42.714651` | — | `-0.626432` | Best class `(1,4,4,4)` |
| **Twisted** | Twisted `2×25+1` ($k\in\{24,7,6\}$, 105b) | `42.214107` | — | `-1.126976` | Best at $k=7$ |
| **Joint Core+Free3** | `2×(Z_12×Z_2)` 2-circ + free3 | `43.247086585576` | `43.247086585576` | `-0.093996` | Matches `2×Z_24+free3` to 12 digits (`+0.094579` over $H_{48}$ bound) |
| **Joint Core+Free3** | `2×(Z_6×Z_2^2)` 2-circ + free3 | `43.207497594270` | `43.207497594270` | `-0.133585` | — |
| **Joint Core+Free3** | `3×16` 3-circ + free3 | `43.108599037477` | `43.108599037477` | `-0.232484` | `9-circ`: `42.720141` |
| **Joint Core+Free2** | `1×(Z_7×Z_7)` (49b) + free2 | `43.003882689883` | `43.003882689883` | `-0.337200` | 1.09M evals |
| **Joint Core+Free2** | `1×Z_49` (49b) + free2 | `42.993060051670` | `42.999215227996` | `-0.341868` | 914k evals |
| **Punctured `52-1`** | `4×13 - 1` GS (52b, exact DFT Cramer) | `42.912854167628` | **`42.997762436985`** | `-0.343320` | 14.86M evals (`+0.3717` raw over prior `42.541138`) |
| **Punctured `52-1`** | `2×26 - 1` 2-circ (52b, exact DFT Cramer) | `42.905561306764` | `42.967553716768` | `-0.373529` | 7.48M evals |
| **Non-Abelian 1-blk** | `Z_5×D_10` (50b) + joint free1 | `42.652616621813` | `42.793696808161` | `-0.547386` | 108k evals |
| **Non-Abelian 1-blk** | `(Z_5×Z_5)⋊Z_2` (50b) + joint free1 | `41.117937956553` | `42.762126569942` | `-0.578956` | 109k evals |
| **Non-Abelian 1-blk** | `D_48` (48b) + joint free3 | `41.882558998431` | `42.758530628828` | `-0.582552` | 113k evals |
| **Non-Abelian 1-blk** | `D_50` (50b) + joint free1 | `40.900645274741` | `42.713598949318` | `-0.627484` | 107k evals |
| **Non-Abelian 1-blk** | `S_4×Z_2` (48b) + joint free3 | `42.361446150547` | `42.665279832168` | `-0.675803` | 119k evals |

### 3. Exact 2-Row/2-Col Zonotope LNS, Continuous Relaxations & `#3249` Dissection
- **Unrestricted Fresh $51\times 51$**:
  - Iterated 2-Row Zonotope ILS: **`42.804954043419`** (`+0.2099` above 1-flip baseline `42.5951`; one-pass `42.761930`).
  - Continuous relaxations + Exact 2-Row Zonotope Polish: Momentum Box-Projected Continuation (`42.454999` $\to$ **`42.784164338029`**), Box-Grad (`42.114155` $\to$ `42.779052`), DRS Ehlich-Spectrum (`38.853853` $\to$ `42.768721`), DRS Orth-51 (`37.017883` $\to$ `42.757888`).
- **`2×25+1` (`43.288055903259`) Local/Subspace Optimality**:
  - **0 / 2,550** improving 2-row or 2-col pairs; **0 / 1,500** improving $k\in\{3..8\}$ cofactor-projection LNS subproblems.
- **World Record `#3249` (`3×17`, `43.34108292115728`) Exact Anatomy & Optimality**:
  - **Row Gram $G = A A^T$**: Pure `{-1, +3}` block-diagonal circulant (`-1: 1122`, `+3: 153`), with 3 identical $17\times 17$ 6-regular Cayley blocks $C_{17}(1,2,3)$ (`[51, 3, 3, 3, -1, ..., -1, 3, 3, 3]`) and all cross-block entries equal to `-1`.
  - **Column Gram $A^T A$**: 3-valued `(-1: 544, +1: 578, +3: 153)`.
  - **Exact 1-Row / 1-Col & 2-Row / 2-Col Zonotope**: `max_ratio = 1.000000000000` across **all 1,275 row pairs + 1,275 col pairs (0 / 2,550 improving)** — strictly globally optimal under all exact 2-row and 2-col replacements.
  - **$k$-Row / $k$-Col Cofactor-Projection LNS ($k \in \{3, 4, 5, 6, 8\}$)**: **0 / 2,600** improving subproblems (`max_ratio = 1.0000000000` across random, within-block, and cross-block subsets with 20–40 restarts each).
