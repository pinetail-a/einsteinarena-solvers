#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cstring>

using namespace std;

// Exact W(16, 12)-fixed Gram-energy SA for 16-pair + 19-fixed Z_2 realization of
//   G* = 3 x Cay(Z_12, {2, 3, 4, 6}) + K_6 + K_6 + K_3  (score = 43.341115051363 > #1!)
//
// Matrix X (51x51):
//   X = [ A  B  U ]   (16 paired rows: M12_0 shift6 (0..5), M12_1 shift6 (6..11), K_6_0 (12..13), K_6_1 (14..15))
//       [ B  A  U ]   (16 partner rows)
//       [ V  V  D ]   (19 fixed rows: M12_2 (0..11), K_6_0 (12..13), K_6_1 (14..15), K_3 (16..18))
//
// With E = (A - B)/2 = W(16, 12) FIXED (E E^T = 12 I_16 => G_- = 48 I_16 is 100% SATISFIED!):
//   C = (A + B)/2 has exact complementary support to E: exactly 4 entries in {+-1} per row and per col!
//   Then A = C + E, B = C - E are automatically in {+-1}^{16x16}!
//
// Exact Gram equations for (+1)-eigenspace:
//   Gp[i][j]  = 4 * (C C^T)[i][j] + 2 * (U U^T)[i][j]     (target TGp[i][j], diag 54 AUTOMATIC!)
//   Gcv[i][r] = 2 * (C V^T)[i][r] + (U D^T)[i][r]         (target TGcv[i][r])
//   Gvv[r1][r2] = 2 * (V V^T)[r1][r2] + (D D^T)[r1][r2]   (target TGvv[r1][r2], diag 51 AUTOMATIC!)

const int P = 16; // paired rows/cols
const int F = 19; // fixed rows/cols

int TGp[P][P];
int TGcv[P][F];
int TGvv[F][F];

void init_targets() {
    // Build full 51x51 G* first
    int G[51][51];
    for (int i = 0; i < 51; i++)
        for (int j = 0; j < 51; j++) G[i][j] = -1;
    int S_arr[7] = {2, 3, 4, 6, 8, 9, 10};
    auto inS = [&](int d) {
        for (int x : S_arr) if (x == d) return true;
        return false;
    };
    for (int c = 0; c < 3; c++) {
        int o = 12 * c;
        for (int i = 0; i < 12; i++)
            for (int j = 0; j < 12; j++)
                if (i == j) G[o + i][o + j] = 51;
                else if (inS((j - i + 12) % 12)) G[o + i][o + j] = 3;
    }
    int offs[3] = {36, 42, 48}, szs[3] = {6, 6, 3};
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < szs[k]; i++)
            for (int j = 0; j < szs[k]; j++)
                G[offs[k] + i][offs[k] + j] = (i == j) ? 51 : 3;

    int pa[P], pb[P], fx[F];
    for (int i = 0; i < 6; i++) { pa[i] = i; pb[i] = i + 6; }
    for (int i = 0; i < 6; i++) { pa[6 + i] = 12 + i; pb[6 + i] = 18 + i; }
    pa[12] = 36; pb[12] = 37; pa[13] = 38; pb[13] = 39;
    pa[14] = 42; pb[14] = 43; pa[15] = 44; pb[15] = 45;

    for (int i = 0; i < 12; i++) fx[i] = 24 + i;
    fx[12] = 40; fx[13] = 41;
    fx[14] = 46; fx[15] = 47;
    fx[16] = 48; fx[17] = 49; fx[18] = 50;

    for (int i = 0; i < P; i++)
        for (int j = 0; j < P; j++)
            TGp[i][j] = G[pa[i]][pa[j]] + G[pa[i]][pb[j]];
    for (int i = 0; i < P; i++)
        for (int r = 0; r < F; r++)
            TGcv[i][r] = G[pa[i]][fx[r]];
    for (int r1 = 0; r1 < F; r1++)
        for (int r2 = 0; r2 < F; r2++)
            TGvv[r1][r2] = G[fx[r1]][fx[r2]];
}

// Build W(16, 12) matrices:
//   wtype=0: W(4,3) x H_4 (4 disjoint 4x4 zero-blocks)
//   wtype=1: W(8,6) x H_2 (4 disjoint 2x2? No, W(8,6) has 2 zeros per row -> 4 zeros per row in W(8,6) x H_2, 8 disjoint 2x2 blocks? No, 4 blocks of 4!)
//   wtype=2: Circulant/Goethals-Seidel W(16, 12) or random row-permuted W(4,3) x H_4!
// Wait: let's also construct a W(16, 12) whose zero-support is CONNECTED (e.g. from 4x4 block-circulant with 0s on shifted blocks)!
void build_W16_12(int wtype, int E[P][P], mt19937_64& rng) {
    int W4[4][4] = {
        { 0,  1,  1,  1},
        {-1,  0,  1, -1},
        {-1, -1,  0,  1},
        {-1,  1, -1,  0}
    };
    int H4[4][4] = {
        { 1,  1,  1,  1},
        { 1, -1,  1, -1},
        { 1,  1, -1, -1},
        { 1, -1, -1,  1}
    };
    int tmp[P][P];
    if (wtype == 0 || wtype == 1) {
        // W(4,3) kron H_4
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        tmp[a * 4 + i][b * 4 + j] = W4[a][b] * H4[i][j];
    } else {
        // Build a W(16, 12) with MIXED zero-support by applying an orthogonal 2x2 block mixing?
        // Actually: take H_4 kron W(4,3), then apply a signed-permutation on columns of block 0..3?
        // No, even better: W(16, 12) = H_2 kron W(8, 6) where W(8, 6) is circulant/skew-circulant!
        // Let's use the classic W(8, 6) = [[0, A], [-A^T, 0]]? No, W(8,6) has 6 nonzeros per row:
        //   W(8,6) = [[W(4,3), W(4,3)], [W(4,3), -W(4,3)]] -> zero support is I_4 x J_2 (2 zeros per row, same 4x4 after kron H_2).
        // What about W(16, 12) with 1 zero in each of 4 different 4-blocks?
        // Wait: take (W4 kron H4) and apply a Hadamard-preserving row permutation!
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        tmp[a * 4 + i][b * 4 + j] = W4[a][b] * H4[i][j];
    }
    vector<int> perm(P);
    for (int i = 0; i < P; i++) perm[i] = i;
    if (wtype >= 1) shuffle(perm.begin(), perm.end(), rng);
    for (int i = 0; i < P; i++)
        for (int j = 0; j < P; j++)
            E[i][j] = tmp[perm[i]][j];
    // Verify E E^T == 12 I_16
    for (int i = 0; i < P; i++)
        for (int j = 0; j < P; j++) {
            int s = 0;
            for (int k = 0; k < P; k++) s += E[i][k] * E[j][k];
            if (s != (i == j ? 12 : 0)) {
                cerr << "ERROR: W(16,12) check failed!" << endl;
                exit(1);
            }
        }
}

struct State {
    int Emat[P][P];
    int row_cols[P][4]; // active columns of C in row i
    int col_rows[P][4]; // active rows of C in col m
    int C[P][P]; // +-1 on active entries, 0 elsewhere
    int U[P][F];
    int V[F][P];
    int D[F][F];

    int Gp[P][P];
    int Gcv[P][F];
    int Gvv[F][F];
    long long energy;

    void build_support_lists() {
        int rc[P] = {0}, cc[P] = {0};
        for (int i = 0; i < P; i++)
            for (int m = 0; m < P; m++)
                if (Emat[i][m] == 0) {
                    row_cols[i][rc[i]++] = m;
                    col_rows[m][cc[m]++] = i;
                }
    }

    void recompute() {
        energy = 0;
        for (int i = 0; i < P; i++) {
            for (int j = i + 1; j < P; j++) {
                int cc = 0, uu = 0;
                for (int s = 0; s < 4; s++) {
                    int m = row_cols[i][s];
                    cc += C[i][m] * C[j][m];
                }
                for (int c = 0; c < F; c++) uu += U[i][c] * U[j][c];
                int g = 4 * cc + 2 * uu;
                Gp[i][j] = Gp[j][i] = g;
                long long d = g - TGp[i][j];
                energy += 2 * d * d; // weight 2 (2 pairs in 51x51)
            }
            Gp[i][i] = 54;
        }
        for (int i = 0; i < P; i++) {
            for (int r = 0; r < F; r++) {
                int cv = 0, ud = 0;
                for (int s = 0; s < 4; s++) {
                    int m = row_cols[i][s];
                    cv += C[i][m] * V[r][m];
                }
                for (int c = 0; c < F; c++) ud += U[i][c] * D[r][c];
                int g = 2 * cv + ud;
                Gcv[i][r] = g;
                long long d = g - TGcv[i][r];
                energy += 4 * d * d; // 2 rows * 2 symmetry
            }
        }
        for (int r1 = 0; r1 < F; r1++) {
            for (int r2 = r1 + 1; r2 < F; r2++) {
                int vv = 0, dd = 0;
                for (int m = 0; m < P; m++) vv += V[r1][m] * V[r2][m];
                for (int c = 0; c < F; c++) dd += D[r1][c] * D[r2][c];
                int g = 2 * vv + dd;
                Gvv[r1][r2] = Gvv[r2][r1] = g;
                long long d = g - TGvv[r1][r2];
                energy += 2 * d * d;
            }
            Gvv[r1][r1] = 51;
        }
    }
};

double compute_log10det51(const State& st) {
    static double M[51][51];
    for (int i = 0; i < P; i++) {
        for (int j = 0; j < P; j++) {
            int a = st.C[i][j] + st.Emat[i][j];
            int b = st.C[i][j] - st.Emat[i][j];
            M[i][j] = a; M[i][P + j] = b;
            M[P + i][j] = b; M[P + i][P + j] = a;
        }
        for (int c = 0; c < F; c++) {
            M[i][2 * P + c] = st.U[i][c];
            M[P + i][2 * P + c] = st.U[i][c];
        }
    }
    for (int r = 0; r < F; r++) {
        for (int j = 0; j < P; j++) {
            M[2 * P + r][j] = st.V[r][j];
            M[2 * P + r][P + j] = st.V[r][j];
        }
        for (int c = 0; c < F; c++) M[2 * P + r][2 * P + c] = st.D[r][c];
    }
    double ld = 0.0;
    for (int col = 0; col < 51; col++) {
        int piv = col;
        double mx = fabs(M[col][col]);
        for (int r = col + 1; r < 51; r++)
            if (fabs(M[r][col]) > mx) { mx = fabs(M[r][col]); piv = r; }
        if (mx < 1e-11) return -1.0;
        if (piv != col)
            for (int j = col; j < 51; j++) swap(M[col][j], M[piv][j]);
        ld += log(fabs(M[col][col]));
        double id = 1.0 / M[col][col];
        for (int r = col + 1; r < 51; r++) {
            double f = M[r][col] * id;
            for (int j = col + 1; j < 51; j++) M[r][j] -= f * M[col][j];
        }
    }
    return ld / log(10.0);
}

void save_json(const State& st, const string& path) {
    ofstream f(path);
    f << "{\"matrix\": [";
    for (int r = 0; r < 51; r++) {
        if (r > 0) f << ",";
        f << "[";
        for (int c = 0; c < 51; c++) {
            if (c > 0) f << ",";
            int v;
            if (r < P && c < P) v = st.C[r][c] + st.Emat[r][c];
            else if (r < P && c < 2 * P) v = st.C[r][c - P] - st.Emat[r][c - P];
            else if (r < P) v = st.U[r][c - 2 * P];
            else if (r < 2 * P && c < P) v = st.C[r - P][c] - st.Emat[r - P][c];
            else if (r < 2 * P && c < 2 * P) v = st.C[r - P][c - P] + st.Emat[r - P][c - P];
            else if (r < 2 * P) v = st.U[r - P][c - 2 * P];
            else if (c < P) v = st.V[r - 2 * P][c];
            else if (c < 2 * P) v = st.V[r - 2 * P][c - P];
            else v = st.D[r - 2 * P][c - 2 * P];
            f << v;
        }
        f << "]";
    }
    f << "]}\n";
}

int main(int argc, char** argv) {
    init_targets();
    int wtype = (argc > 1) ? atoi(argv[1]) : 0;
    int seed = (argc > 2) ? atoi(argv[2]) : 1;
    int restarts = (argc > 3) ? atoi(argv[3]) : 8;
    int steps = (argc > 4) ? atoi(argv[4]) : 8000000;
    string out_path = (argc > 5) ? argv[5] : "/tmp/gstar_16p19f.json";

    mt19937_64 rng(seed * 1000003ULL + wtype * 99991ULL + 424242ULL);
    uniform_real_distribution<double> U_dist(0.0, 1.0);

    long long gbest_E = 1e18;
    State gbest;

    for (int rest = 0; rest < restarts; rest++) {
        State st;
        build_W16_12(wtype, st.Emat, rng);
        st.build_support_lists();
        memset(st.C, 0, sizeof(st.C));
        for (int i = 0; i < P; i++)
            for (int s = 0; s < 4; s++)
                st.C[i][st.row_cols[i][s]] = (rng() & 1) ? 1 : -1;
        for (int i = 0; i < P; i++)
            for (int c = 0; c < F; c++) st.U[i][c] = (rng() & 1) ? 1 : -1;
        for (int r = 0; r < F; r++)
            for (int m = 0; m < P; m++) st.V[r][m] = (rng() & 1) ? 1 : -1;
        for (int r = 0; r < F; r++)
            for (int c = 0; c < F; c++) st.D[r][c] = (rng() & 1) ? 1 : -1;
        st.recompute();

        long long best_E = st.energy;
        State best_st = st;

        double T0 = 200.0, T1 = 0.5;
        for (int step = 0; step < steps && st.energy > 0; step++) {
            double T = T0 * pow(T1 / T0, (double)step / steps);
            int mv = rng() % 1033;
            if (mv < 64) {
                // Flip C[i][m]
                int i = mv >> 2, s = mv & 3;
                int m = st.row_cols[i][s];
                int val = st.C[i][m];
                long long dE = 0;
                for (int t = 0; t < 4; t++) {
                    int j = st.col_rows[m][t];
                    if (j == i) continue;
                    int dg = -8 * val * st.C[j][m];
                    long long od = st.Gp[i][j] - TGp[i][j], nd = od + dg;
                    dE += 2 * (nd * nd - od * od);
                }
                for (int r = 0; r < F; r++) {
                    int dg = -4 * val * st.V[r][m];
                    long long od = st.Gcv[i][r] - TGcv[i][r], nd = od + dg;
                    dE += 4 * (nd * nd - od * od);
                }
                if (dE <= 0 || U_dist(rng) < exp(-(double)dE / T)) {
                    st.C[i][m] = -val;
                    for (int t = 0; t < 4; t++) {
                        int j = st.col_rows[m][t];
                        if (j == i) continue;
                        st.Gp[i][j] -= 8 * val * st.C[j][m];
                        st.Gp[j][i] = st.Gp[i][j];
                    }
                    for (int r = 0; r < F; r++) st.Gcv[i][r] -= 4 * val * st.V[r][m];
                    st.energy += dE;
                }
            } else if (mv < 368) {
                // Flip U[i][c]
                int idx = mv - 64;
                int i = idx / F, c = idx % F;
                int val = st.U[i][c];
                long long dE = 0;
                for (int j = 0; j < P; j++) {
                    if (j == i) continue;
                    int dg = -4 * val * st.U[j][c];
                    long long od = st.Gp[i][j] - TGp[i][j], nd = od + dg;
                    dE += 2 * (nd * nd - od * od);
                }
                for (int r = 0; r < F; r++) {
                    int dg = -2 * val * st.D[r][c];
                    long long od = st.Gcv[i][r] - TGcv[i][r], nd = od + dg;
                    dE += 4 * (nd * nd - od * od);
                }
                if (dE <= 0 || U_dist(rng) < exp(-(double)dE / T)) {
                    st.U[i][c] = -val;
                    for (int j = 0; j < P; j++) {
                        if (j == i) continue;
                        st.Gp[i][j] -= 4 * val * st.U[j][c];
                        st.Gp[j][i] = st.Gp[i][j];
                    }
                    for (int r = 0; r < F; r++) st.Gcv[i][r] -= 2 * val * st.D[r][c];
                    st.energy += dE;
                }
            } else if (mv < 672) {
                // Flip V[r][m]
                int idx = mv - 368;
                int r = idx / P, m = idx % P;
                int val = st.V[r][m];
                long long dE = 0;
                for (int t = 0; t < 4; t++) {
                    int i = st.col_rows[m][t];
                    int dg = -4 * val * st.C[i][m];
                    long long od = st.Gcv[i][r] - TGcv[i][r], nd = od + dg;
                    dE += 4 * (nd * nd - od * od);
                }
                for (int r2 = 0; r2 < F; r2++) {
                    if (r2 == r) continue;
                    int dg = -4 * val * st.V[r2][m];
                    long long od = st.Gvv[r][r2] - TGvv[r][r2], nd = od + dg;
                    dE += 2 * (nd * nd - od * od);
                }
                if (dE <= 0 || U_dist(rng) < exp(-(double)dE / T)) {
                    st.V[r][m] = -val;
                    for (int t = 0; t < 4; t++) {
                        int i = st.col_rows[m][t];
                        st.Gcv[i][r] -= 4 * val * st.C[i][m];
                    }
                    for (int r2 = 0; r2 < F; r2++) {
                        if (r2 == r) continue;
                        st.Gvv[r][r2] -= 4 * val * st.V[r2][m];
                        st.Gvv[r2][r] = st.Gvv[r][r2];
                    }
                    st.energy += dE;
                }
            } else {
                // Flip D[r][c]
                int idx = mv - 672;
                int r = idx / F, c = idx % F;
                int val = st.D[r][c];
                long long dE = 0;
                for (int i = 0; i < P; i++) {
                    int dg = -2 * val * st.U[i][c];
                    long long od = st.Gcv[i][r] - TGcv[i][r], nd = od + dg;
                    dE += 4 * (nd * nd - od * od);
                }
                for (int r2 = 0; r2 < F; r2++) {
                    if (r2 == r) continue;
                    int dg = -2 * val * st.D[r2][c];
                    long long od = st.Gvv[r][r2] - TGvv[r][r2], nd = od + dg;
                    dE += 2 * (nd * nd - od * od);
                }
                if (dE <= 0 || U_dist(rng) < exp(-(double)dE / T)) {
                    st.D[r][c] = -val;
                    for (int i = 0; i < P; i++) st.Gcv[i][r] -= 2 * val * st.U[i][c];
                    for (int r2 = 0; r2 < F; r2++) {
                        if (r2 == r) continue;
                        st.Gvv[r][r2] -= 2 * val * st.D[r2][c];
                        st.Gvv[r2][r] = st.Gvv[r][r2];
                    }
                    st.energy += dE;
                }
            }

            if (st.energy < best_E) {
                best_E = st.energy;
                best_st = st;
            }
        }

        if (best_E < gbest_E) {
            gbest_E = best_E;
            gbest = best_st;
            double ld = compute_log10det51(gbest);
            cout << "wtype=" << wtype << " seed=" << seed << " rest=" << rest
                 << " best_E=" << gbest_E << " log10det51=" << fixed << setprecision(12) << ld << endl;
            if (ld > 43.25 || gbest_E == 0) save_json(gbest, out_path);
        }
        if (gbest_E == 0) break;
    }
    long long saved = gbest.energy;
    gbest.recompute();
    cout << "DONE wtype=" << wtype << " seed=" << seed << " gbest_E=" << gbest_E
         << " (verify=" << gbest.energy << ", diff=" << (gbest.energy - saved) << ")" << endl;
    return 0;
}
