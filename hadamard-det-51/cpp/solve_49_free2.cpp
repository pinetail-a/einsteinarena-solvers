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

inline double det2(const double S[2][2]) {
    return S[0][0] * S[1][1] - S[0][1] * S[1][0];
}

// Fast free 2-border Schur-complement optimizer for 49x49 core M_49^{-1}
double optimize_border2(const double Minv[49][49], int8_t U[49][2], int8_t V[49][2], int8_t D[2][2],
                        RNG& rng, int n_restarts, bool warm_first = false) {
    double best_abs = 0.0;
    int8_t bestU[49][2], bestV[49][2], bestD[2][2];
    memcpy(bestU, U, sizeof(bestU)); memcpy(bestV, V, sizeof(bestV)); memcpy(bestD, D, sizeof(bestD));

    for (int tr = 0; tr < n_restarts; ++tr) {
        int8_t cU[49][2], cV[49][2], cD[2][2];
        if (tr == 0 && warm_first) {
            memcpy(cU, U, sizeof(cU)); memcpy(cV, V, sizeof(cV)); memcpy(cD, D, sizeof(cD));
        } else {
            for (int i = 0; i < 49; ++i)
                for (int j = 0; j < 2; ++j) {
                    cU[i][j] = (rng.next_u64() & 1) ? 1 : -1;
                    cV[i][j] = (rng.next_u64() & 1) ? 1 : -1;
                }
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) cD[i][j] = (rng.next_u64() & 1) ? 1 : -1;
        }
        double VtM[2][49], MU[49][2], S[2][2];
        for (int m = 0; m < 2; ++m)
            for (int j = 0; j < 49; ++j) {
                double s1 = 0.0, s2 = 0.0;
                for (int k = 0; k < 49; ++k) { s1 += cV[k][m] * Minv[k][j]; s2 += Minv[j][k] * cU[k][m]; }
                VtM[m][j] = s1; MU[j][m] = s2;
            }
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                double s = 0.0;
                for (int k = 0; k < 49; ++k) s += cV[k][a] * MU[k][b];
                S[a][b] = cD[a][b] - s;
            }
        double cur = fabs(det2(S));
        for (int sw = 0; sw < 10; ++sw) {
            bool imp = false;
            for (int k = 0; k < 49; ++k) {
                for (int b = 0; b < 2; ++b) {
                    double d = -2.0 * cU[k][b];
                    double S2[2][2] = {{S[0][0], S[0][1]}, {S[1][0], S[1][1]}};
                    S2[0][b] -= d * VtM[0][k]; S2[1][b] -= d * VtM[1][k];
                    double v = fabs(det2(S2));
                    if (v > cur + 1e-8) {
                        cU[k][b] = -cU[k][b];
                        S[0][b] = S2[0][b]; S[1][b] = S2[1][b];
                        for (int i = 0; i < 49; ++i) MU[i][b] += d * Minv[i][k];
                        cur = v; imp = true;
                    }
                }
            }
            for (int k = 0; k < 49; ++k) {
                for (int a = 0; a < 2; ++a) {
                    double d = -2.0 * cV[k][a];
                    double S2[2][2] = {{S[0][0], S[0][1]}, {S[1][0], S[1][1]}};
                    S2[a][0] -= d * MU[k][0]; S2[a][1] -= d * MU[k][1];
                    double v = fabs(det2(S2));
                    if (v > cur + 1e-8) {
                        cV[k][a] = -cV[k][a];
                        S[a][0] = S2[a][0]; S[a][1] = S2[a][1];
                        for (int j = 0; j < 49; ++j) VtM[a][j] += d * Minv[k][j];
                        cur = v; imp = true;
                    }
                }
            }
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    double d = -2.0 * cD[a][b];
                    S[a][b] += d;
                    double v = fabs(det2(S));
                    if (v > cur + 1e-8) { cD[a][b] = -cD[a][b]; cur = v; imp = true; }
                    else S[a][b] -= d;
                }
            }
            if (!imp) break;
        }
        if (cur > best_abs) {
            best_abs = cur;
            memcpy(bestU, cU, sizeof(bestU)); memcpy(bestV, cV, sizeof(bestV)); memcpy(bestD, cD, sizeof(bestD));
        }
    }
    memcpy(U, bestU, sizeof(bestU)); memcpy(V, bestV, sizeof(bestV)); memcpy(D, bestD, sizeof(bestD));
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

void run_49_free2(const string& name, int mode, double seconds, uint64_t seed) {
    int sub[49][49];
    cd chi[49][49];
    for (int x = 0; x < 49; ++x)
        for (int y = 0; y < 49; ++y) {
            if (mode == 0) { // Z_49
                sub[x][y] = (x - y + 49) % 49;
                chi[x][y] = exp(cd(0.0, -2.0 * PI * (x * y) / 49.0));
            } else { // Z_7 x Z_7
                int ax = x/7, bx = x%7, ay = y/7, by = y%7;
                sub[x][y] = ((ax - ay + 7) % 7) * 7 + ((bx - by + 7) % 7);
                chi[x][y] = exp(cd(0.0, -2.0 * PI * (ax * ay + bx * by) / 7.0));
            }
        }

    auto invert_m49 = [&](const int8_t a[49], double& ld49, double Minv[49][49]) -> bool {
        cd invh[49];
        ld49 = 0.0;
        for (int k = 0; k < 49; ++k) {
            cd s(0, 0);
            for (int g = 0; g < 49; ++g) s += (double)a[g] * chi[k][g];
            double nr = norm(s);
            if (nr < 1e-12) return false;
            ld49 += 0.5 * log(nr);
            invh[k] = cd(1.0, 0.0) / s;
        }
        double p[49];
        for (int g = 0; g < 49; ++g) {
            double sp = 0.0;
            for (int k = 0; k < 49; ++k) sp += real(invh[k] * conj(chi[k][g]));
            p[g] = sp / 49.0;
        }
        for (int r = 0; r < 49; ++r)
            for (int c = 0; c < 49; ++c) Minv[r][c] = p[sub[c][r]];
        return true;
    };

    // Verify
    {
        RNG trng(seed ^ 0x4949ULL);
        int8_t a[49]; double ld49, Minv[49][49];
        do { for (int g = 0; g < 49; ++g) a[g] = (trng.next_u64()&1)?1:-1; } while (!invert_m49(a, ld49, Minv));
        double merr = 0.0;
        for (int r = 0; r < 49; ++r)
            for (int c = 0; c < 49; ++c) {
                double s = 0.0;
                for (int k = 0; k < 49; ++k) s += a[sub[k][r]] * Minv[k][c];
                merr = max(merr, fabs(s - (r == c ? 1.0 : 0.0)));
            }
        if (merr > 1e-10) { cerr << "VERIFY FAILED " << name << " err=" << merr << "\n"; exit(1); }
    }

    auto t0 = chrono::steady_clock::now();
    double global_best = 0.0;
    int8_t bestA[51][51];
    long long total_evals = 0;

    #pragma omp parallel num_threads(2)
    {
        int tid = omp_get_thread_num();
        RNG rng(seed + 1000003ULL * (tid + 1));
        int8_t a[49], U[49][2], V[49][2], D[2][2];
        double ld49, Minv[49][49];
        long long evals = 0;

        while (chrono::duration<double>(chrono::steady_clock::now() - t0).count() < seconds) {
            for (int i = 0; i < 49; ++i) a[i] = (rng.next_u64()&1)?1:-1;
            if (!invert_m49(a, ld49, Minv)) continue;
            double d2 = optimize_border2(Minv, U, V, D, rng, 2, false);
            double cur_sc = (ld49 + log(max(1e-12, d2))) * INV_LN10;

            int steps = 300;
            for (int s = 0; s < steps; ++s) {
                double T = 0.08 * pow(0.001 / 0.08, (double)s / steps);
                int idx = rng.next_int(49);
                a[idx] = -a[idx];
                double nld49, nMinv[49][49];
                bool ok = invert_m49(a, nld49, nMinv);
                double nsc = -1e9;
                int8_t nU[49][2], nV[49][2], nD[2][2];
                if (ok) {
                    ++evals;
                    memcpy(nU, U, sizeof(U)); memcpy(nV, V, sizeof(V)); memcpy(nD, D, sizeof(D));
                    double nd2 = optimize_border2(nMinv, nU, nV, nD, rng, 1, true);
                    nsc = (nld49 + log(max(1e-12, nd2))) * INV_LN10;
                }
                if (ok && (nsc >= cur_sc || rng.next_f() < exp((nsc - cur_sc) / T))) {
                    cur_sc = nsc;
                    memcpy(U, nU, sizeof(U)); memcpy(V, nV, sizeof(V)); memcpy(D, nD, sizeof(D));
                    if (cur_sc > global_best - 0.02) {
                        double bd2 = optimize_border2(nMinv, nU, nV, nD, rng, 12, true);
                        double bsc = (nld49 + log(max(1e-12, bd2))) * INV_LN10;
                        #pragma omp critical
                        {
                            if (bsc > global_best) {
                                global_best = bsc;
                                for (int r = 0; r < 49; ++r)
                                    for (int c = 0; c < 49; ++c) bestA[r][c] = a[sub[c][r]];
                                for (int i = 0; i < 49; ++i)
                                    for (int m = 0; m < 2; ++m) { bestA[i][49+m] = nU[i][m]; bestA[49+m][i] = nV[i][m]; }
                                for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) bestA[49+i][49+j] = nD[i][j];
                            }
                        }
                    }
                } else {
                    a[idx] = -a[idx];
                }
            }
        }
        #pragma omp atomic
        total_evals += evals;
    }
    double pol = polish_51_full(bestA);
    cout << fixed << setprecision(12)
         << "[Joint " << name << " + free2] core+free2=" << global_best
         << " | 51x51_pol=" << pol << " (vs #1: " << (pol - WR)
         << ", evals=" << total_evals << ")\n" << flush;
}

int main() {
    run_49_free2("1xZ_49 (49b)", 0, 7.0, 490001ULL);
    run_49_free2("1x(Z_7xZ_7) (49b)", 1, 7.0, 490002ULL);
    return 0;
}
