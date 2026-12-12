#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

using cd = complex<double>;
constexpr double PI = 3.14159265358979323846;
constexpr double INV_LN10 = 0.43429448190325182765;
constexpr double WR = 43.34108292115729;

struct RNG {
    uint64_t s;
    RNG(uint64_t seed) : s(seed ? seed : 88172645463325252ULL) {}
    inline uint64_t next_u64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline double next_f() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline int next_int(int n) { return (int)(next_u64() % (uint64_t)n); }
};

inline double det3(const double S[3][3]) {
    return S[0][0] * (S[1][1]*S[2][2] - S[1][2]*S[2][1])
         - S[0][1] * (S[1][0]*S[2][2] - S[1][2]*S[2][0])
         + S[0][2] * (S[1][0]*S[2][1] - S[1][1]*S[2][0]);
}

// Fast free 3-border Schur-complement optimizer (warm-starts from current U,V,D on trial 0 if warm=true!)
double optimize_border(const double Minv[48][48], int8_t U[48][3], int8_t V[48][3], int8_t D[3][3],
                       RNG& rng, int n_restarts, bool warm_first = false) {
    double best_abs = 0.0;
    int8_t bestU[48][3], bestV[48][3], bestD[3][3];
    memcpy(bestU, U, sizeof(bestU));
    memcpy(bestV, V, sizeof(bestV));
    memcpy(bestD, D, sizeof(bestD));

    for (int tr = 0; tr < n_restarts; ++tr) {
        int8_t cU[48][3], cV[48][3], cD[3][3];
        if (tr == 0 && warm_first) {
            memcpy(cU, U, sizeof(cU)); memcpy(cV, V, sizeof(cV)); memcpy(cD, D, sizeof(cD));
        } else {
            for (int i = 0; i < 48; ++i)
                for (int j = 0; j < 3; ++j) {
                    cU[i][j] = (rng.next_u64() & 1) ? 1 : -1;
                    cV[i][j] = (rng.next_u64() & 1) ? 1 : -1;
                }
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) cD[i][j] = (rng.next_u64() & 1) ? 1 : -1;
        }
        double VtM[3][48], MU[48][3], S[3][3];
        for (int m = 0; m < 3; ++m)
            for (int j = 0; j < 48; ++j) {
                double s1 = 0.0, s2 = 0.0;
                for (int k = 0; k < 48; ++k) { s1 += cV[k][m] * Minv[k][j]; s2 += Minv[j][k] * cU[k][m]; }
                VtM[m][j] = s1; MU[j][m] = s2;
            }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                double s = 0.0;
                for (int k = 0; k < 48; ++k) s += cV[k][a] * MU[k][b];
                S[a][b] = cD[a][b] - s;
            }
        double cur = fabs(det3(S));
        for (int sw = 0; sw < 10; ++sw) {
            bool imp = false;
            for (int k = 0; k < 48; ++k) {
                for (int b = 0; b < 3; ++b) {
                    double d = -2.0 * cU[k][b];
                    double S2[3][3]; memcpy(S2, S, sizeof(S));
                    S2[0][b] -= d * VtM[0][k]; S2[1][b] -= d * VtM[1][k]; S2[2][b] -= d * VtM[2][k];
                    double v = fabs(det3(S2));
                    if (v > cur + 1e-8) {
                        cU[k][b] = -cU[k][b];
                        S[0][b] = S2[0][b]; S[1][b] = S2[1][b]; S[2][b] = S2[2][b];
                        for (int i = 0; i < 48; ++i) MU[i][b] += d * Minv[i][k];
                        cur = v; imp = true;
                    }
                }
            }
            for (int k = 0; k < 48; ++k) {
                for (int a = 0; a < 3; ++a) {
                    double d = -2.0 * cV[k][a];
                    double S2[3][3]; memcpy(S2, S, sizeof(S));
                    S2[a][0] -= d * MU[k][0]; S2[a][1] -= d * MU[k][1]; S2[a][2] -= d * MU[k][2];
                    double v = fabs(det3(S2));
                    if (v > cur + 1e-8) {
                        cV[k][a] = -cV[k][a];
                        S[a][0] = S2[a][0]; S[a][1] = S2[a][1]; S[a][2] = S2[a][2];
                        for (int j = 0; j < 48; ++j) VtM[a][j] += d * Minv[k][j];
                        cur = v; imp = true;
                    }
                }
            }
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    double d = -2.0 * cD[a][b];
                    S[a][b] += d;
                    double v = fabs(det3(S));
                    if (v > cur + 1e-8) { cD[a][b] = -cD[a][b]; cur = v; imp = true; }
                    else S[a][b] -= d;
                }
            }
            if (!imp) break;
        }
        if (cur > best_abs) {
            best_abs = cur;
            memcpy(bestU, cU, sizeof(bestU));
            memcpy(bestV, cV, sizeof(bestV));
            memcpy(bestD, cD, sizeof(bestD));
        }
    }
    memcpy(U, bestU, sizeof(bestU));
    memcpy(V, bestV, sizeof(bestV));
    memcpy(D, bestD, sizeof(bestD));
    return best_abs;
}

double polish_51_full(int8_t A[51][51]) {
    double inv[51][51];
    auto rebuild = [&]() -> double {
        double M[51][51], I[51][51];
        for (int i = 0; i < 51; ++i)
            for (int j = 0; j < 51; ++j) { M[i][j] = A[i][j]; I[i][j] = (i == j) ? 1.0 : 0.0; }
        double ld = 0.0;
        for (int col = 0; col < 51; ++col) {
            int piv = col; double mx = fabs(M[col][col]);
            for (int r = col + 1; r < 51; ++r) if (fabs(M[r][col]) > mx) { mx = fabs(M[r][col]); piv = r; }
            if (mx < 1e-12) return -1e9;
            if (piv != col) {
                for (int c = col; c < 51; ++c) swap(M[col][c], M[piv][c]);
                for (int c = 0; c < 51; ++c) swap(I[col][c], I[piv][c]);
            }
            ld += log(fabs(M[col][col]));
            double d = 1.0 / M[col][col];
            for (int c = col; c < 51; ++c) M[col][c] *= d;
            for (int c = 0; c < 51; ++c) I[col][c] *= d;
            for (int r = 0; r < 51; ++r) {
                if (r == col || M[r][col] == 0.0) continue;
                double f = M[r][col];
                for (int c = col; c < 51; ++c) M[r][c] -= f * M[col][c];
                for (int c = 0; c < 51; ++c) I[r][c] -= f * I[col][c];
            }
        }
        memcpy(inv, I, sizeof(I));
        return ld * INV_LN10;
    };
    double sc = rebuild();
    while (true) {
        bool imp = false;
        for (int r = 0; r < 51; ++r)
            for (int c = 0; c < 51; ++c) {
                double d = -2.0 * A[r][c];
                double g = 1.0 + d * inv[c][r];
                if (fabs(g) > 1.0 + 1e-9) {
                    A[r][c] = -A[r][c];
                    double coef = d / g;
                    double cr[51], rc[51];
                    for (int k = 0; k < 51; ++k) { cr[k] = inv[k][r]; rc[k] = inv[c][k]; }
                    for (int a = 0; a < 51; ++a) {
                        double fa = coef * cr[a];
                        for (int b = 0; b < 51; ++b) inv[a][b] -= fa * rc[b];
                    }
                    sc += log(fabs(g)) * INV_LN10;
                    imp = true;
                }
            }
        if (!imp) break;
        sc = rebuild();
    }
    return rebuild();
}

// =========================================================================
// PART A & B: Joint 2-circulant Abelian-24 Core (48 bits) + Free 3-Border
// mode 0: Z_12 x Z_2, mode 1: Z_6 x Z_2 x Z_2
// =========================================================================
void run_abelian24_joint(const string& name, int mode, double seconds, uint64_t seed) {
    int sub[24][24];
    cd chi[24][24];
    for (int x = 0; x < 24; ++x)
        for (int y = 0; y < 24; ++y) {
            if (mode == 0) {
                int ax = x/2, bx = x%2, ay = y/2, by = y%2;
                sub[x][y] = ((ax - ay + 12) % 12) * 2 + (bx ^ by);
                chi[x][y] = exp(cd(0.0, -2.0 * PI * (ax * ay) / 12.0)) * ((bx & by) ? -1.0 : 1.0);
            } else {
                int ax = x/4, bx = (x/2)%2, cx = x%2, ay = y/4, by = (y/2)%2, cy = y%2;
                sub[x][y] = ((ax - ay + 6) % 6) * 4 + (bx ^ by) * 2 + (cx ^ cy);
                int sgn = ((bx & by) ^ (cx & cy)) ? -1 : 1;
                chi[x][y] = exp(cd(0.0, -2.0 * PI * (ax * ay) / 6.0)) * (double)sgn;
            }
        }

    auto invert_m48 = [&](const int8_t a[24], const int8_t b[24], double& ld48, double Minv[48][48], double& min_sk) -> bool {
        cd ph[24], qh[24];
        ld48 = 0.0; min_sk = 1e18;
        for (int k = 0; k < 24; ++k) {
            cd sa(0, 0), sb(0, 0);
            for (int g = 0; g < 24; ++g) { sa += (double)a[g] * chi[k][g]; sb += (double)b[g] * chi[k][g]; }
            double sk = norm(sa) + norm(sb);
            if (sk < 1e-9) return false;
            if (sk < min_sk) min_sk = sk;
            ld48 += log(sk);
            ph[k] = conj(sa) / sk;
            qh[k] = conj(sb) / sk;
        }
        double p[24], q[24];
        for (int g = 0; g < 24; ++g) {
            double sp = 0.0, sq = 0.0;
            for (int k = 0; k < 24; ++k) {
                sp += real(ph[k] * conj(chi[k][g]));
                sq += real(qh[k] * conj(chi[k][g]));
            }
            p[g] = sp / 24.0;
            q[g] = sq / 24.0;
        }
        for (int r = 0; r < 24; ++r)
            for (int c = 0; c < 24; ++c) {
                int d1 = sub[c][r], d2 = sub[r][c];
                Minv[r][c] = p[d1];
                Minv[r][24 + c] = -q[d2];
                Minv[24 + r][c] = q[d1];
                Minv[24 + r][24 + c] = p[d2];
            }
        return true;
    };

    // Self-verify invert_m48
    {
        RNG trng(seed ^ 0x9999ULL);
        int8_t a[24], b[24]; double ld48, Minv[48][48], msk;
        do {
            for (int g = 0; g < 24; ++g) { a[g] = (trng.next_u64()&1)?1:-1; b[g] = (trng.next_u64()&1)?1:-1; }
        } while (!invert_m48(a, b, ld48, Minv, msk));
        double merr = 0.0;
        for (int r = 0; r < 48; ++r)
            for (int c = 0; c < 48; ++c) {
                double s = 0.0;
                for (int k = 0; k < 48; ++k) {
                    int8_t mrk = (r < 24 && k < 24) ? a[sub[k][r]] :
                                 (r < 24 && k >= 24) ? b[sub[k-24][r]] :
                                 (r >= 24 && k < 24) ? -b[sub[r-24][k]] : a[sub[r-24][k-24]];
                    s += mrk * Minv[k][c];
                }
                merr = max(merr, fabs(s - (r == c ? 1.0 : 0.0)));
            }
        if (merr > 1e-10) { cerr << "INVERT VERIFY FAILED " << name << " err=" << merr << "\n"; exit(1); }
    }

    auto t0 = chrono::steady_clock::now();
    double global_best = 0.0;
    int8_t bestA[51][51];
    long long total_evals = 0;

    #pragma omp parallel num_threads(2)
    {
        int tid = omp_get_thread_num();
        RNG rng(seed + 1000003ULL * (tid + 1));
        int8_t a[24], b[24], U[48][3], V[48][3], D[3][3];
        double ld48, Minv[48][48], min_sk;
        long long evals = 0;

        while (chrono::duration<double>(chrono::steady_clock::now() - t0).count() < seconds) {
            for (int i = 0; i < 24; ++i) { a[i] = (rng.next_u64()&1)?1:-1; b[i] = (rng.next_u64()&1)?1:-1; }
            if (!invert_m48(a, b, ld48, Minv, min_sk)) continue;
            double d3 = optimize_border(Minv, U, V, D, rng, 2, false);
            double cur_sc = (ld48 + log(max(1e-12, d3))) * INV_LN10;

            int steps = 300;
            for (int s = 0; s < steps; ++s) {
                double T = 0.08 * pow(0.001 / 0.08, (double)s / steps);
                int idx = rng.next_int(48);
                if (idx < 24) a[idx] = -a[idx]; else b[idx - 24] = -b[idx - 24];
                double nld48, nMinv[48][48], nmin_sk;
                bool ok = invert_m48(a, b, nld48, nMinv, nmin_sk);
                double nsc = -1e9;
                int8_t nU[48][3], nV[48][3], nD[3][3];
                if (ok) {
                    ++evals;
                    memcpy(nU, U, sizeof(U)); memcpy(nV, V, sizeof(V)); memcpy(nD, D, sizeof(D));
                    double nd3 = optimize_border(nMinv, nU, nV, nD, rng, 1, true);
                    nsc = (nld48 + log(max(1e-12, nd3))) * INV_LN10;
                }
                if (ok && (nsc >= cur_sc || rng.next_f() < exp((nsc - cur_sc) / T))) {
                    cur_sc = nsc;
                    memcpy(U, nU, sizeof(U)); memcpy(V, nV, sizeof(V)); memcpy(D, nD, sizeof(D));
                    if (cur_sc > global_best - 0.02) {
                        double bd3 = optimize_border(nMinv, nU, nV, nD, rng, 12, true);
                        double bsc = (nld48 + log(max(1e-12, bd3))) * INV_LN10;
                        #pragma omp critical
                        {
                            if (bsc > global_best) {
                                global_best = bsc;
                                for (int r = 0; r < 24; ++r)
                                    for (int c = 0; c < 24; ++c) {
                                        bestA[r][c] = a[sub[c][r]];
                                        bestA[r][24+c] = b[sub[c][r]];
                                        bestA[24+r][c] = -b[sub[r][c]];
                                        bestA[24+r][24+c] = a[sub[r][c]];
                                    }
                                for (int i = 0; i < 48; ++i)
                                    for (int m = 0; m < 3; ++m) { bestA[i][48+m] = nU[i][m]; bestA[48+m][i] = nV[i][m]; }
                                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) bestA[48+i][48+j] = nD[i][j];
                            }
                        }
                    }
                } else {
                    if (idx < 24) a[idx] = -a[idx]; else b[idx - 24] = -b[idx - 24];
                }
            }
        }
        #pragma omp atomic
        total_evals += evals;
    }
    double pol = polish_51_full(bestA);
    cout << fixed << setprecision(12)
         << "[Joint " << name << " + free3] core+free3=" << global_best
         << " | 51x51_pol=" << pol << " (vs #1: " << (pol - WR)
         << ", evals=" << total_evals << ")\n" << flush;
}

// =========================================================================
// PART C: Joint 3x16 (3-circulant 48-bit & 9-circulant 144-bit) + Free 3-Border
// =========================================================================
void run_3x16_joint(bool three_circ, double seconds, uint64_t seed) {
    cd W16[16][16];
    for (int k = 0; k < 16; ++k)
        for (int j = 0; j < 16; ++j)
            W16[k][j] = exp(cd(0.0, -2.0 * PI * k * j / 16.0));

    auto invert_3x16 = [&](const int8_t b[3][3][16], double& ld48, double Minv[48][48]) -> bool {
        cd invh[3][3][16];
        ld48 = 0.0;
        for (int k = 0; k < 16; ++k) {
            cd C[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    cd s(0, 0);
                    for (int d = 0; d < 16; ++d) s += (double)b[i][j][d] * W16[k][d];
                    C[i][j] = s;
                }
            cd det = C[0][0]*(C[1][1]*C[2][2] - C[1][2]*C[2][1])
                   - C[0][1]*(C[1][0]*C[2][2] - C[1][2]*C[2][0])
                   + C[0][2]*(C[1][0]*C[2][1] - C[1][1]*C[2][0]);
            double nr = norm(det);
            if (nr < 1e-18) return false;
            ld48 += 0.5 * log(nr);
            cd id = cd(1.0, 0.0) / det;
            invh[0][0][k] = (C[1][1]*C[2][2] - C[1][2]*C[2][1]) * id;
            invh[0][1][k] = (C[0][2]*C[2][1] - C[0][1]*C[2][2]) * id;
            invh[0][2][k] = (C[0][1]*C[1][2] - C[0][2]*C[1][1]) * id;
            invh[1][0][k] = (C[1][2]*C[2][0] - C[1][0]*C[2][2]) * id;
            invh[1][1][k] = (C[0][0]*C[2][2] - C[0][2]*C[2][0]) * id;
            invh[1][2][k] = (C[0][2]*C[1][0] - C[0][0]*C[1][2]) * id;
            invh[2][0][k] = (C[1][0]*C[2][1] - C[1][1]*C[2][0]) * id;
            invh[2][1][k] = (C[0][1]*C[2][0] - C[0][0]*C[2][1]) * id;
            invh[2][2][k] = (C[0][0]*C[1][1] - C[0][1]*C[1][0]) * id;
        }
        double p[3][3][16];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int d = 0; d < 16; ++d) {
                    double s = 0.0;
                    for (int k = 0; k < 16; ++k) s += real(invh[i][j][k] * conj(W16[k][d]));
                    p[i][j][d] = s / 16.0;
                }
        for (int bi = 0; bi < 3; ++bi)
            for (int bj = 0; bj < 3; ++bj)
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c)
                        Minv[bi*16 + r][bj*16 + c] = p[bi][bj][(c - r + 16) % 16];
        return true;
    };

    // Self-verify invert_3x16
    {
        RNG trng(seed ^ 0x5555ULL);
        int8_t b[3][3][16]; double ld48, Minv[48][48];
        do {
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
                for (int d = 0; d < 16; ++d) b[i][j][d] = (trng.next_u64()&1)?1:-1;
        } while (!invert_3x16(b, ld48, Minv));
        double merr = 0.0;
        for (int r = 0; r < 48; ++r)
            for (int c = 0; c < 48; ++c) {
                double s = 0.0;
                int bi = r / 16, ri = r % 16;
                for (int k = 0; k < 48; ++k) {
                    int bk = k / 16, rk = k % 16;
                    s += b[bi][bk][(rk - ri + 16) % 16] * Minv[k][c];
                }
                merr = max(merr, fabs(s - (r == c ? 1.0 : 0.0)));
            }
        if (merr > 1e-10) { cerr << "INVERT 3x16 FAILED err=" << merr << "\n"; exit(1); }
    }

    auto t0 = chrono::steady_clock::now();
    double global_best = 0.0;
    int8_t bestA[51][51];
    long long total_evals = 0;

    #pragma omp parallel num_threads(2)
    {
        int tid = omp_get_thread_num();
        RNG rng(seed + 1000003ULL * (tid + 1));
        int8_t b[3][3][16], U[48][3], V[48][3], D[3][3];
        double ld48, Minv[48][48];
        long long evals = 0;

        auto fill_3circ = [&](const int8_t v[3][16]) {
            for (int d = 0; d < 16; ++d) {
                b[0][0][d] = b[1][1][d] = b[2][2][d] = v[0][d];
                b[0][1][d] = b[1][2][d] = b[2][0][d] = v[1][d];
                b[0][2][d] = b[1][0][d] = b[2][1][d] = v[2][d];
            }
        };

        while (chrono::duration<double>(chrono::steady_clock::now() - t0).count() < seconds) {
            int8_t v[3][16];
            if (three_circ) {
                for (int i = 0; i < 3; ++i) for (int d = 0; d < 16; ++d) v[i][d] = (rng.next_u64()&1)?1:-1;
                fill_3circ(v);
            } else {
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
                    for (int d = 0; d < 16; ++d) b[i][j][d] = (rng.next_u64()&1)?1:-1;
            }
            if (!invert_3x16(b, ld48, Minv)) continue;
            double d3 = optimize_border(Minv, U, V, D, rng, 2, false);
            double cur_sc = (ld48 + log(max(1e-12, d3))) * INV_LN10;

            int steps = three_circ ? 300 : 450;
            int nbits = three_circ ? 48 : 144;
            for (int s = 0; s < steps; ++s) {
                double T = 0.08 * pow(0.001 / 0.08, (double)s / steps);
                int idx = rng.next_int(nbits);
                int bi = 0, bj = 0, d = 0;
                if (three_circ) {
                    bi = idx / 16; d = idx % 16;
                    v[bi][d] = -v[bi][d]; fill_3circ(v);
                } else {
                    int blk = idx / 16; d = idx % 16; bi = blk / 3; bj = blk % 3;
                    b[bi][bj][d] = -b[bi][bj][d];
                }
                double nld48, nMinv[48][48];
                bool ok = invert_3x16(b, nld48, nMinv);
                double nsc = -1e9;
                int8_t nU[48][3], nV[48][3], nD[3][3];
                if (ok) {
                    ++evals;
                    memcpy(nU, U, sizeof(U)); memcpy(nV, V, sizeof(V)); memcpy(nD, D, sizeof(D));
                    double nd3 = optimize_border(nMinv, nU, nV, nD, rng, 1, true);
                    nsc = (nld48 + log(max(1e-12, nd3))) * INV_LN10;
                }
                if (ok && (nsc >= cur_sc || rng.next_f() < exp((nsc - cur_sc) / T))) {
                    cur_sc = nsc;
                    memcpy(U, nU, sizeof(U)); memcpy(V, nV, sizeof(V)); memcpy(D, nD, sizeof(D));
                    if (cur_sc > global_best - 0.02) {
                        double bd3 = optimize_border(nMinv, nU, nV, nD, rng, 12, true);
                        double bsc = (nld48 + log(max(1e-12, bd3))) * INV_LN10;
                        #pragma omp critical
                        {
                            if (bsc > global_best) {
                                global_best = bsc;
                                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
                                    for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c)
                                        bestA[i*16+r][j*16+c] = b[i][j][(c - r + 16) % 16];
                                for (int i = 0; i < 48; ++i)
                                    for (int m = 0; m < 3; ++m) { bestA[i][48+m] = nU[i][m]; bestA[48+m][i] = nV[i][m]; }
                                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) bestA[48+i][48+j] = nD[i][j];
                            }
                        }
                    }
                } else {
                    if (three_circ) { v[bi][d] = -v[bi][d]; fill_3circ(v); }
                    else b[bi][bj][d] = -b[bi][bj][d];
                }
            }
        }
        #pragma omp atomic
        total_evals += evals;
    }
    double pol = polish_51_full(bestA);
    cout << fixed << setprecision(12)
         << "[Joint 3x16 " << (three_circ ? "3-circ(48b)" : "9-circ(144b)") << " + free3] core+free3=" << global_best
         << " | 51x51_pol=" << pol << " (vs #1: " << (pol - WR)
         << ", evals=" << total_evals << ")\n" << flush;
}

int main() {
    run_abelian24_joint("2x(Z12xZ2)", 0, 8.0, 111111ULL);
    run_abelian24_joint("2x(Z6xZ2xZ2)", 1, 8.0, 222222ULL);
    run_3x16_joint(true, 8.0, 333333ULL);
    run_3x16_joint(false, 8.0, 444444ULL);
    return 0;
}
