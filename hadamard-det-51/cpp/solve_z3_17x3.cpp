#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

using cd = complex<double>;
constexpr int N = 17;
constexpr double INV_LN10 = 0.43429448190325182765;
constexpr double WR = 43.34108292115729;
const cd OMEGA[3] = {
    cd(1.0, 0.0),
    cd(-0.5, 0.86602540378443864676),
    cd(-0.5, -0.86602540378443864676)
};

struct RNG {
    uint64_t s;
    RNG(uint64_t seed) : s(seed ? seed : 88172645463325252ULL) {}
    inline uint64_t next_u64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline double next_f() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline int next_int(int n) { return (int)(next_u64() % (uint64_t)n); }
};

double full_log10_det_51(const int8_t c[N][N][3]) {
    double A[51][51];
    for (int bi = 0; bi < N; ++bi)
        for (int bj = 0; bj < N; ++bj)
            for (int r = 0; r < 3; ++r)
                for (int col = 0; col < 3; ++col)
                    A[bi * 3 + r][bj * 3 + col] = (double)c[bi][bj][(col - r + 3) % 3];
    double ld = 0.0;
    for (int i = 0; i < 51; ++i) {
        int piv = i;
        double best = fabs(A[i][i]);
        for (int r = i + 1; r < 51; ++r) {
            if (fabs(A[r][i]) > best) { best = fabs(A[r][i]); piv = r; }
        }
        if (best < 1e-14) return -1e9;
        if (piv != i) for (int j = i; j < 51; ++j) swap(A[i][j], A[piv][j]);
        ld += log(fabs(A[i][i]));
        double inv = 1.0 / A[i][i];
        for (int r = i + 1; r < 51; ++r) {
            double f = A[r][i] * inv;
            for (int j = i + 1; j < 51; ++j) A[r][j] -= f * A[i][j];
        }
    }
    return ld * INV_LN10;
}

struct State {
    int8_t c[N][N][3];
    double inv0[N][N]; // M0^{-1}
    cd inv1[N][N];     // M1^{-1}
    double ld0, ld1;   // ln|det M0|, ln|det M1|
    double score;      // (ld0 + 2*ld1) / ln(10)
    int acc = 0;

    bool rebuild() {
        double A0[N][N], B0[N][N];
        cd A1[N][N], B1[N][N];
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                A0[i][j] = (double)(c[i][j][0] + c[i][j][1] + c[i][j][2]);
                B0[i][j] = (i == j) ? 1.0 : 0.0;
                A1[i][j] = (double)c[i][j][0] * OMEGA[0]
                         + (double)c[i][j][1] * OMEGA[1]
                         + (double)c[i][j][2] * OMEGA[2];
                B1[i][j] = (i == j) ? cd(1.0, 0.0) : cd(0.0, 0.0);
            }
        }
        // Invert A0
        double l0 = 0.0;
        for (int i = 0; i < N; ++i) {
            int piv = i;
            double best = fabs(A0[i][i]);
            for (int r = i + 1; r < N; ++r)
                if (fabs(A0[r][i]) > best) { best = fabs(A0[r][i]); piv = r; }
            if (best < 1e-12) return false;
            if (piv != i) {
                for (int j = i; j < N; ++j) swap(A0[i][j], A0[piv][j]);
                for (int j = 0; j < N; ++j) swap(B0[i][j], B0[piv][j]);
            }
            l0 += log(fabs(A0[i][i]));
            double invd = 1.0 / A0[i][i];
            for (int j = i; j < N; ++j) A0[i][j] *= invd;
            for (int j = 0; j < N; ++j) B0[i][j] *= invd;
            for (int r = 0; r < N; ++r) {
                if (r == i || A0[r][i] == 0.0) continue;
                double f = A0[r][i];
                for (int j = i; j < N; ++j) A0[r][j] -= f * A0[i][j];
                for (int j = 0; j < N; ++j) B0[r][j] -= f * B0[i][j];
            }
        }
        // Invert A1
        double l1 = 0.0;
        for (int i = 0; i < N; ++i) {
            int piv = i;
            double best = norm(A1[i][i]);
            for (int r = i + 1; r < N; ++r)
                if (norm(A1[r][i]) > best) { best = norm(A1[r][i]); piv = r; }
            if (best < 1e-24) return false;
            if (piv != i) {
                for (int j = i; j < N; ++j) swap(A1[i][j], A1[piv][j]);
                for (int j = 0; j < N; ++j) swap(B1[i][j], B1[piv][j]);
            }
            l1 += 0.5 * log(norm(A1[i][i]));
            cd invd = cd(1.0, 0.0) / A1[i][i];
            for (int j = i; j < N; ++j) A1[i][j] *= invd;
            for (int j = 0; j < N; ++j) B1[i][j] *= invd;
            for (int r = 0; r < N; ++r) {
                if (r == i || norm(A1[r][i]) == 0.0) continue;
                cd f = A1[r][i];
                for (int j = i; j < N; ++j) A1[r][j] -= f * A1[i][j];
                for (int j = 0; j < N; ++j) B1[r][j] -= f * B1[i][j];
            }
        }
        memcpy(inv0, B0, sizeof(inv0));
        memcpy(inv1, B1, sizeof(inv1));
        ld0 = l0;
        ld1 = l1;
        score = (ld0 + 2.0 * ld1) * INV_LN10;
        acc = 0;
        return true;
    }

    void randomize(RNG& rng) {
        for (int tries = 0; tries < 200; ++tries) {
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    for (int t = 0; t < 3; ++t)
                        c[i][j][t] = (rng.next_u64() & 1) ? 1 : -1;
            if (rebuild()) return;
        }
    }

    void init_paley17(RNG& rng) {
        // Quadratic residues mod 17: 1,2,4,8,9,13,15,16
        int leg[17] = {0};
        for (int x = 1; x < 17; ++x) leg[(x * x) % 17] = 1;
        for (int x = 1; x < 17; ++x) if (leg[x] == 0) leg[x] = -1;
        for (int tries = 0; tries < 200; ++tries) {
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    int d = (j - i + 17) % 17;
                    if (d == 0) {
                        // (+, +, -) or (+, -, -)
                        c[i][j][0] = 1; c[i][j][1] = 1; c[i][j][2] = 1;
                    } else if (leg[d] == 1) {
                        c[i][j][0] = 1; c[i][j][1] = 1; c[i][j][2] = -1;
                    } else {
                        c[i][j][0] = -1; c[i][j][1] = -1; c[i][j][2] = 1;
                    }
                    // Add small random perturbation
                    if (rng.next_int(10) == 0) {
                        int t = rng.next_int(3);
                        c[i][j][t] = -c[i][j][t];
                    }
                }
            }
            if (rebuild()) return;
        }
        randomize(rng);
    }

    int polish() {
        int flips = 0;
        while (true) {
            bool imp = false;
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    for (int t = 0; t < 3; ++t) {
                        double d0 = -2.0 * c[i][j][t];
                        double g0 = 1.0 + d0 * inv0[j][i];
                        if (fabs(g0) < 1e-12) continue;
                        cd d1 = d0 * OMEGA[t];
                        cd g1 = cd(1.0, 0.0) + d1 * inv1[j][i];
                        double gn1 = norm(g1);
                        if (gn1 < 1e-24) continue;
                        double nsc = (ld0 + log(fabs(g0)) + 2.0 * (ld1 + 0.5 * log(gn1))) * INV_LN10;
                        if (nsc > score + 1e-11) {
                            c[i][j][t] = -c[i][j][t];
                            double coef0 = d0 / g0;
                            double col0[N], row0[N];
                            for (int k = 0; k < N; ++k) { col0[k] = inv0[k][i]; row0[k] = inv0[j][k]; }
                            for (int a = 0; a < N; ++a) {
                                double fa = coef0 * col0[a];
                                for (int b = 0; b < N; ++b) inv0[a][b] -= fa * row0[b];
                            }
                            cd coef1 = d1 / g1;
                            cd col1[N], row1[N];
                            for (int k = 0; k < N; ++k) { col1[k] = inv1[k][i]; row1[k] = inv1[j][k]; }
                            for (int a = 0; a < N; ++a) {
                                cd fa = coef1 * col1[a];
                                for (int b = 0; b < N; ++b) inv1[a][b] -= fa * row1[b];
                            }
                            ld0 += log(fabs(g0));
                            ld1 += 0.5 * log(gn1);
                            score = nsc;
                            ++flips;
                            imp = true;
                        }
                    }
                }
            }
            if (!imp) break;
            rebuild();
        }
        rebuild();
        return flips;
    }
};

void run_pt(const string& tag, bool paley_init, int n_reps, long long steps_per_rep, uint64_t seed) {
    vector<State> reps(n_reps);
    vector<RNG> rngs;
    vector<double> temps(n_reps);
    double t_min = 0.0005, t_max = 0.07;
    for (int r = 0; r < n_reps; ++r) {
        rngs.emplace_back(seed + 1000003ULL * (r + 1));
        temps[r] = t_min * pow(t_max / t_min, (double)r / max(1, n_reps - 1));
        if (paley_init) reps[r].init_paley17(rngs[r]);
        else reps[r].randomize(rngs[r]);
    }
    State best = reps[0];
    for (int r = 1; r < n_reps; ++r) if (reps[r].score > best.score) best = reps[r];

    const long long CHUNK = 5000;
    long long n_chunks = steps_per_rep / CHUNK;
    auto t0 = chrono::steady_clock::now();

    for (long long ch = 0; ch < n_chunks; ++ch) {
        #pragma omp parallel for schedule(static)
        for (int rep = 0; rep < n_reps; ++rep) {
            auto& st = reps[rep];
            auto& rng = rngs[rep];
            double inv_T = 1.0 / temps[rep];
            for (long long step = 0; step < CHUNK; ++step) {
                int mv = rng.next_int(867);
                int t = mv % 3;
                int blk = mv / 3;
                int i = blk / N, j = blk % N;
                double d0 = -2.0 * st.c[i][j][t];
                double g0 = 1.0 + d0 * st.inv0[j][i];
                if (fabs(g0) < 1e-12) continue;
                cd d1 = d0 * OMEGA[t];
                cd g1 = cd(1.0, 0.0) + d1 * st.inv1[j][i];
                double gn1 = norm(g1);
                if (gn1 < 1e-24) continue;
                double nsc = (st.ld0 + log(fabs(g0)) + 2.0 * (st.ld1 + 0.5 * log(gn1))) * INV_LN10;
                double dE = nsc - st.score;
                if (dE >= 0.0 || rng.next_f() < exp(dE * inv_T)) {
                    st.c[i][j][t] = -st.c[i][j][t];
                    double coef0 = d0 / g0;
                    double col0[N], row0[N];
                    for (int k = 0; k < N; ++k) { col0[k] = st.inv0[k][i]; row0[k] = st.inv0[j][k]; }
                    for (int a = 0; a < N; ++a) {
                        double fa = coef0 * col0[a];
                        for (int b = 0; b < N; ++b) st.inv0[a][b] -= fa * row0[b];
                    }
                    cd coef1 = d1 / g1;
                    cd col1[N], row1[N];
                    for (int k = 0; k < N; ++k) { col1[k] = st.inv1[k][i]; row1[k] = st.inv1[j][k]; }
                    for (int a = 0; a < N; ++a) {
                        cd fa = coef1 * col1[a];
                        for (int b = 0; b < N; ++b) st.inv1[a][b] -= fa * row1[b];
                    }
                    st.ld0 += log(fabs(g0));
                    st.ld1 += 0.5 * log(gn1);
                    st.score = nsc;
                    if (++st.acc >= 15000) st.rebuild();
                }
            }
        }
        for (int r = 0; r < n_reps; ++r) {
            if (reps[r].score > best.score + 1e-10) {
                State cand = reps[r];
                if (cand.rebuild() && cand.score > best.score + 1e-10) best = cand;
            }
        }
        int parity = (int)(ch & 1);
        for (int r = parity; r + 1 < n_reps; r += 2) {
            double dBeta = (1.0 / temps[r]) - (1.0 / temps[r + 1]);
            double dE = reps[r + 1].score - reps[r].score;
            if (dBeta * dE >= 0.0 || rngs[0].next_f() < exp(dBeta * dE)) swap(reps[r], reps[r + 1]);
        }
    }
    int pf = best.polish();
    double ver = full_log10_det_51(best.c);
    double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << fixed << setprecision(12)
         << "[17x3 Z3 " << tag << "] best=" << ver
         << " (vs #1: " << (ver - WR) << ", err=" << scientific << setprecision(1) << fabs(ver - best.score)
         << fixed << setprecision(2) << ", polish=" << pf << ", t=" << el << "s)\n" << flush;
    if (ver > 43.0) {
        ofstream fout("best_z3_17x3_" + tag + ".txt");
        for (int bi = 0; bi < N; ++bi)
            for (int r = 0; r < 3; ++r) {
                for (int bj = 0; bj < N; ++bj)
                    for (int col = 0; col < 3; ++col)
                        fout << (int)best.c[bi][bj][(col - r + 3) % 3] << ((bj == N-1 && col == 2) ? '\n' : ' ');
            }
    }
}

int main() {
    cout << "Running 17x3 (Z3-circulant, 867 bits) PT-SA...\n" << flush;
    // 1. Fresh random: 8 reps x 8M steps = 64M proposals
    run_pt("fresh", false, 8, 8000000, 314159265ULL);
    // 2. Paley-17 warm start: 8 reps x 8M steps = 64M proposals
    run_pt("paley17", true, 8, 8000000, 271828182ULL);
    return 0;
}
