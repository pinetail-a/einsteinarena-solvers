#include <bits/stdc++.h>
using namespace std;

// 4x12 Goethals-Seidel core M_48 (48 bits: a, b, c, d of length 12, CIRCULANT or NEGACYCLIC!)
// + OPTIMAL FREE 48x3 border (U, V, D) + full 51x51 Sherman-Morrison polish!
//
// M_48 = [[ A,    B*R,    C*R,    D*R  ],
//         [-B*R,  A,     -D^T*R,  C^T*R],
//         [-C*R,  D^T*R,  A,     -B^T*R],
//         [-D*R, -C^T*R,  B^T*R,  A    ]]
// where R[i][j] = (i + j == 11).
// For BOTH circulant and negacyclic 12x12 blocks A, B, C, D:
//   X*R is symmetric and all blocks commute, so:
//   M_48 * M_48^T = I_4 x S,  where S = A*A^T + B*B^T + C*C^T + D*D^T!
//   det(M_48) = (prod_{k=0}^{11} s_k)^2
//   M_48^{-1} = M_48^T * (I_4 x S^{-1})!
// Note: Every eigenvalue s_k of M_48*M_48^T has multiplicity >= 4 (so ALL 3 singular values
// of the 3x3 Schur complement D - V^T M_48^{-1} U can exploit a single small s_k!).

using cd = complex<double>;
const int P = 12;
const int N48 = 48;
const double PI = acos(-1.0);
const double INV_LN10 = 1.0 / log(10.0);

cd W[P][P];
bool IS_NEGA = false;

void init_dft(bool nega) {
    IS_NEGA = nega;
    double shift = nega ? 0.5 : 0.0;
    for (int k = 0; k < P; ++k)
        for (int j = 0; j < P; ++j) {
            double ang = -2.0 * PI * (k + shift) * j / P;
            W[k][j] = cd(cos(ang), sin(ang));
        }
}

inline void build_block(const int8_t v[P], double X[P][P]) {
    for (int i = 0; i < P; ++i)
        for (int j = 0; j < P; ++j) {
            int d = j - i;
            if (d >= 0) X[i][j] = (double)v[d];
            else X[i][j] = IS_NEGA ? -(double)v[d + P] : (double)v[d + P];
        }
}

inline void build_M48(const int8_t seq[4][P], double M48[N48][N48]) {
    double B[4][P][P];
    for (int t = 0; t < 4; ++t) build_block(seq[t], B[t]);
    // Helper: write sign * (X or X^T) * (R if useR else I) into block (br, bc)
    auto put = [&](int br, int bc, int t, bool trans, bool useR, double sgn) {
        for (int i = 0; i < P; ++i)
            for (int j = 0; j < P; ++j) {
                int jj = useR ? (P - 1 - j) : j;
                double val = trans ? B[t][jj][i] : B[t][i][jj];
                M48[br * P + i][bc * P + j] = sgn * val;
            }
    };
    put(0, 0, 0, false, false, +1); put(0, 1, 1, false, true,  +1); put(0, 2, 2, false, true,  +1); put(0, 3, 3, false, true,  +1);
    put(1, 0, 1, false, true,  -1); put(1, 1, 0, false, false, +1); put(1, 2, 3, true,  true,  -1); put(1, 3, 2, true,  true,  +1);
    put(2, 0, 2, false, true,  -1); put(2, 1, 3, true,  true,  +1); put(2, 2, 0, false, false, +1); put(2, 3, 1, true,  true,  -1);
    put(3, 0, 3, false, true,  -1); put(3, 1, 2, true,  true,  -1); put(3, 2, 1, true,  true,  +1); put(3, 3, 0, false, false, +1);
}

// Compute ln|det(M_48)| and M_48^{-1} = M_48^T * (I_4 x S^{-1})
bool invert_gs48(const int8_t seq[4][P], double& ln_det48, double Minv[N48][N48], double& min_sk) {
    double s_inv_hat[P];
    ln_det48 = 0.0;
    min_sk = 1e18;
    for (int k = 0; k < P; ++k) {
        double sk = 0.0;
        for (int t = 0; t < 4; ++t) {
            cd z(0.0, 0.0);
            for (int j = 0; j < P; ++j) z += (double)seq[t][j] * W[k][j];
            sk += norm(z);
        }
        if (sk < 1e-9) return false;
        if (sk < min_sk) min_sk = sk;
        ln_det48 += 2.0 * log(sk); // det(M_48) = (prod s_k)^2!
        s_inv_hat[k] = 1.0 / sk;
    }
    // Inverse DFT of s_inv_hat -> first row of S^{-1} (circulant or negacyclic!)
    double sinv_row[P];
    for (int j = 0; j < P; ++j) {
        double acc = 0.0;
        for (int k = 0; k < P; ++k) acc += s_inv_hat[k] * real(conj(W[k][j]));
        sinv_row[j] = acc / P;
    }
    double Sinv[P][P];
    for (int i = 0; i < P; ++i)
        for (int j = 0; j < P; ++j) {
            int d = j - i;
            if (d >= 0) Sinv[i][j] = sinv_row[d];
            else Sinv[i][j] = IS_NEGA ? -sinv_row[d + P] : sinv_row[d + P];
        }
    double M48[N48][N48];
    build_M48(seq, M48);
    // Minv = M48^T * (I_4 x Sinv)
    // Minv[r][bc*P + j] = sum_{l=0}^{P-1} M48[bc*P + l][r] * Sinv[l][j]
    for (int bc = 0; bc < 4; ++bc) {
        int off = bc * P;
        for (int r = 0; r < N48; ++r) {
            for (int j = 0; j < P; ++j) {
                double acc = 0.0;
                for (int l = 0; l < P; ++l) acc += M48[off + l][r] * Sinv[l][j];
                Minv[r][off + j] = acc;
            }
        }
    }
    return true;
}

inline double det3(const double S[3][3]) {
    return S[0][0] * (S[1][1]*S[2][2] - S[1][2]*S[2][1])
         - S[0][1] * (S[1][0]*S[2][2] - S[1][2]*S[2][0])
         + S[0][2] * (S[1][0]*S[2][1] - S[1][1]*S[2][0]);
}

double optimize_border(const double Minv[N48][N48], int8_t U[N48][3], int8_t V[N48][3], int8_t D[3][3],
                       mt19937_64& rng, int restarts = 4) {
    double best_abs = 0.0;
    int8_t bestU[N48][3], bestV[N48][3], bestD[3][3];
    for (int rep = 0; rep < restarts; ++rep) {
        for (int i = 0; i < N48; ++i)
            for (int k = 0; k < 3; ++k) {
                U[i][k] = (rng() & 1) ? 1 : -1;
                V[i][k] = (rng() & 1) ? 1 : -1;
            }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                D[a][b] = (rng() & 1) ? 1 : -1;

        double MU[N48][3], VtM[3][N48], S[3][3];
        for (int i = 0; i < N48; ++i)
            for (int k = 0; k < 3; ++k) {
                double s = 0.0;
                for (int j = 0; j < N48; ++j) s += Minv[i][j] * U[j][k];
                MU[i][k] = s;
            }
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < N48; ++j) {
                double s = 0.0;
                for (int i = 0; i < N48; ++i) s += V[i][k] * Minv[i][j];
                VtM[k][j] = s;
            }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                double s = D[a][b];
                for (int i = 0; i < N48; ++i) s -= V[i][a] * MU[i][b];
                S[a][b] = s;
            }

        double cur_abs = fabs(det3(S));
        for (int iter = 0; iter < 10; ++iter) {
            bool improved = false;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    double old = S[a][b];
                    S[a][b] -= 2.0 * D[a][b];
                    double na = fabs(det3(S));
                    if (na > cur_abs + 1e-12) { D[a][b] = -D[a][b]; cur_abs = na; improved = true; }
                    else S[a][b] = old;
                }
            for (int i = 0; i < N48; ++i)
                for (int a = 0; a < 3; ++a) {
                    double sgn = 2.0 * V[i][a];
                    double o0 = S[a][0], o1 = S[a][1], o2 = S[a][2];
                    S[a][0] += sgn * MU[i][0]; S[a][1] += sgn * MU[i][1]; S[a][2] += sgn * MU[i][2];
                    double na = fabs(det3(S));
                    if (na > cur_abs + 1e-12) {
                        V[i][a] = -V[i][a]; cur_abs = na; improved = true;
                        for (int j = 0; j < N48; ++j) VtM[a][j] -= sgn * Minv[i][j];
                    } else { S[a][0] = o0; S[a][1] = o1; S[a][2] = o2; }
                }
            for (int j = 0; j < N48; ++j)
                for (int b = 0; b < 3; ++b) {
                    double sgn = 2.0 * U[j][b];
                    double o0 = S[0][b], o1 = S[1][b], o2 = S[2][b];
                    S[0][b] += sgn * VtM[0][j]; S[1][b] += sgn * VtM[1][j]; S[2][b] += sgn * VtM[2][j];
                    double na = fabs(det3(S));
                    if (na > cur_abs + 1e-12) {
                        U[j][b] = -U[j][b]; cur_abs = na; improved = true;
                        for (int i = 0; i < N48; ++i) MU[i][b] -= sgn * Minv[i][j];
                    } else { S[0][b] = o0; S[1][b] = o1; S[2][b] = o2; }
                }
            if (!improved) break;
        }
        if (cur_abs > best_abs) {
            best_abs = cur_abs;
            memcpy(bestU, U, sizeof(bestU));
            memcpy(bestV, V, sizeof(bestV));
            memcpy(bestD, D, sizeof(bestD));
        }
    }
    memcpy(U, bestU, sizeof(bestU));
    memcpy(V, bestV, sizeof(bestV));
    memcpy(D, bestD, sizeof(bestD));
    return best_abs;
}

double polish_51x51(int A[51][51]) {
    const int N = 51;
    vector<double> inv(N * N, 0.0), a(N * N, 0.0);
    for (int i = 0; i < N; i++) {
        inv[i * N + i] = 1.0;
        for (int j = 0; j < N; j++) a[i * N + j] = (double)A[i][j];
    }
    double ldet = 0.0;
    for (int i = 0; i < N; i++) {
        int piv = i; double mx = fabs(a[i*N+i]);
        for (int r = i + 1; r < N; r++) if (fabs(a[r*N+i]) > mx) { mx = fabs(a[r*N+i]); piv = r; }
        if (mx < 1e-12) return -1e9;
        if (piv != i) for (int c = 0; c < N; c++) { swap(a[i*N+c], a[piv*N+c]); swap(inv[i*N+c], inv[piv*N+c]); }
        double d = a[i*N+i]; ldet += log(fabs(d)); double id = 1.0 / d;
        for (int c = 0; c < N; c++) { a[i*N+c] *= id; inv[i*N+c] *= id; }
        for (int r = 0; r < N; r++) if (r != i) {
            double f = a[r*N+i];
            if (fabs(f) > 0.0) for (int c = 0; c < N; c++) { a[r*N+c] -= f * a[i*N+c]; inv[r*N+c] -= f * inv[i*N+c]; }
        }
    }
    while (true) {
        double best_gain = 1e-9, bden = 1.0;
        int br = -1, bc = -1;
        for (int r = 0; r < N; r++)
            for (int c = 0; c < N; c++) {
                double den = 1.0 - 2.0 * A[r][c] * inv[c*N+r];
                if (fabs(den) > 1.0 + best_gain) { best_gain = fabs(den) - 1.0; br = r; bc = c; bden = den; }
            }
        if (br < 0) break;
        double delta = -2.0 * A[br][bc];
        A[br][bc] = -A[br][bc];
        ldet += log(fabs(bden));
        double sc = delta / bden;
        double col[N], row[N];
        for (int i = 0; i < N; i++) { col[i] = inv[i*N+br] * sc; row[i] = inv[bc*N+i]; }
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) inv[i*N+j] -= col[i] * row[j];
    }
    return ldet * INV_LN10;
}

int main(int argc, char** argv) {
    bool nega = (argc > 1) ? (atoi(argv[1]) != 0) : false;
    int restarts = (argc > 2) ? atoi(argv[2]) : 25;
    int steps = (argc > 3) ? atoi(argv[3]) : 4000;
    int seed = (argc > 4) ? atoi(argv[4]) : 1;
    string out_path = (argc > 5) ? argv[5] : "/tmp/gs4x12_free3_best.json";

    init_dft(nega);
    mt19937_64 rng(seed * 1000003ULL + (nega ? 777 : 333));
    uniform_real_distribution<double> u01(0.0, 1.0);

    // Self-verify invert_gs48 on a random core!
    {
        int8_t test_seq[4][P];
        double ln_d, Minv[N48][N48], msk, M48[N48][N48];
        do {
            for (int t = 0; t < 4; ++t) for (int j = 0; j < P; ++j) test_seq[t][j] = (rng() & 1) ? 1 : -1;
        } while (!invert_gs48(test_seq, ln_d, Minv, msk));
        build_M48(test_seq, M48);
        double max_err = 0.0;
        for (int i = 0; i < N48; ++i)
            for (int j = 0; j < N48; ++j) {
                double s = 0.0;
                for (int k = 0; k < N48; ++k) s += M48[i][k] * Minv[k][j];
                max_err = max(max_err, fabs(s - (i == j ? 1.0 : 0.0)));
            }
        if (max_err > 1e-8) {
            cerr << "SELF-CHECK FAILED! max_err=" << max_err << endl;
            return 1;
        }
    }

    double global_best = -1e9, global_pol = -1e9;
    int best_A51[51][51];

    for (int rep = 0; rep < restarts; ++rep) {
        int8_t seq[4][P];
        double ln_d, Minv[N48][N48], msk;
        do {
            for (int t = 0; t < 4; ++t) for (int j = 0; j < P; ++j) seq[t][j] = (rng() & 1) ? 1 : -1;
        } while (!invert_gs48(seq, ln_d, Minv, msk));

        int8_t U[N48][3], V[N48][3], D[3][3];
        double b_det = optimize_border(Minv, U, V, D, rng, 2);
        double cur_score = (ln_d + log(max(1e-12, b_det))) * INV_LN10;

        double T_start = 0.08, T_end = 0.001;
        for (int s = 0; s < steps; ++s) {
            double T = T_start * pow(T_end / T_start, (double)s / steps);
            int t = rng() % 4, j = rng() % P;
            seq[t][j] = -seq[t][j];
            double n_lnd, n_Minv[N48][N48], n_msk;
            if (!invert_gs48(seq, n_lnd, n_Minv, n_msk)) {
                seq[t][j] = -seq[t][j];
                continue;
            }
            // Fast spectral screen: det(M48) * (48/sqrt(min_sk))^3? Actually just run 2 border restarts directly (~0.1ms)
            int8_t nU[N48][3], nV[N48][3], nD[3][3];
            double nb = optimize_border(n_Minv, nU, nV, nD, rng, 2);
            double n_score = (n_lnd + log(max(1e-12, nb))) * INV_LN10;
            double diff = n_score - cur_score;
            if (diff >= 0.0 || u01(rng) < exp(diff / T)) {
                cur_score = n_score;
                ln_d = n_lnd;
                memcpy(Minv, n_Minv, sizeof(Minv));
                memcpy(U, nU, sizeof(U)); memcpy(V, nV, sizeof(V)); memcpy(D, nD, sizeof(D));
                if (cur_score > global_best) {
                    // Deep border opt (20 restarts) on new record!
                    double db = optimize_border(Minv, U, V, D, rng, 20);
                    cur_score = (ln_d + log(max(1e-12, db))) * INV_LN10;
                    global_best = cur_score;
                    // Build 51x51 and polish!
                    double M48[N48][N48];
                    build_M48(seq, M48);
                    int A[51][51];
                    for (int i = 0; i < N48; ++i) {
                        for (int c = 0; c < N48; ++c) A[i][c] = (int)round(M48[i][c]);
                        for (int c = 0; c < 3; ++c) A[i][48 + c] = U[i][c];
                    }
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < N48; ++c) A[48 + r][c] = V[c][r];
                        for (int c = 0; c < 3; ++c) A[48 + r][48 + c] = D[r][c];
                    }
                    double psc = polish_51x51(A);
                    if (psc > global_pol) {
                        global_pol = psc;
                        memcpy(best_A51, A, sizeof(best_A51));
                        if (global_pol > 43.25) {
                            ofstream ofs(out_path);
                            ofs << "{\"score\": " << fixed << setprecision(12) << global_pol << ", \"matrix\": [";
                            for (int i = 0; i < 51; ++i) {
                                if (i) ofs << ",";
                                ofs << "[";
                                for (int c = 0; c < 51; ++c) { if (c) ofs << ","; ofs << best_A51[i][c]; }
                                ofs << "]";
                            }
                            ofs << "]}\n";
                        }
                    }
                }
            } else {
                seq[t][j] = -seq[t][j];
            }
        }
    }
    cout << "GS_4x12_free3 (" << (nega ? "NEGACYCLIC" : "CIRCULANT") << ", seed=" << seed
         << "): BEST=" << fixed << setprecision(12) << global_best
         << " | 51x51_polished=" << global_pol << endl;
    return 0;
}
