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
