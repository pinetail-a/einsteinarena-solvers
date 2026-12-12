#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

using cd = complex<double>;
constexpr int N = 25;
constexpr double INV_LN10 = 0.43429448190325182765;
constexpr double WR = 43.34108292115729;

struct RNG {
    uint64_t s;
    RNG(uint64_t seed) : s(seed ? seed : 88172645463325252ULL) {}
    inline uint64_t next_u64() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    inline double next_f() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline int next_int(int n) {
        return (int)(next_u64() % (uint64_t)n);
    }
};

struct State {
    int8_t X[N][N], Y[N][N];
    int8_t u[N], v[N], w[N], z[N];
    int8_t c;

    cd M[N][N]; // Z^{-1} where Z = X - i Y
    cd Mp[N];   // M * (u + i v)
    cd qM[N];   // (w - i z)^T * M
    cd qMp;
    double log_det_Z;
    double score; // log10 |det(A)|
    int acc_since_refresh = 0;

    bool rebuild() {
        cd A[N][N];
        cd B[N][N];
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                A[i][j] = cd((double)X[i][j], -(double)Y[i][j]);
                B[i][j] = (i == j) ? cd(1.0, 0.0) : cd(0.0, 0.0);
            }
        }
        double ld = 0.0;
        for (int i = 0; i < N; ++i) {
            int piv = i;
            double best = norm(A[i][i]);
            for (int r = i + 1; r < N; ++r) {
                double nr = norm(A[r][i]);
                if (nr > best) { best = nr; piv = r; }
            }
            if (best < 1e-24) return false;
            if (piv != i) {
                for (int j = i; j < N; ++j) swap(A[i][j], A[piv][j]);
                for (int j = 0; j < N; ++j) swap(B[i][j], B[piv][j]);
            }
            cd diag = A[i][i];
            ld += 0.5 * log(norm(diag));
            cd inv_d = cd(1.0, 0.0) / diag;
            for (int j = i; j < N; ++j) A[i][j] *= inv_d;
            for (int j = 0; j < N; ++j) B[i][j] *= inv_d;
            for (int r = 0; r < N; ++r) {
                if (r == i) continue;
                cd f = A[r][i];
                if (norm(f) == 0.0) continue;
                for (int j = i; j < N; ++j) A[r][j] -= f * A[i][j];
                for (int j = 0; j < N; ++j) B[r][j] -= f * B[i][j];
            }
        }
        memcpy(M, B, sizeof(M));
        log_det_Z = ld;

        cd p[N], q[N];
        for (int i = 0; i < N; ++i) {
            p[i] = cd((double)u[i], (double)v[i]);
            q[i] = cd((double)w[i], -(double)z[i]);
        }
        for (int i = 0; i < N; ++i) {
            cd s1(0.0, 0.0), s2(0.0, 0.0);
            for (int j = 0; j < N; ++j) {
                s1 += M[i][j] * p[j];
                s2 += q[j] * M[j][i];
            }
            Mp[i] = s1;
            qM[i] = s2;
        }
        cd tot(0.0, 0.0);
        for (int i = 0; i < N; ++i) tot += q[i] * Mp[i];
        qMp = tot;
        double schur = fabs((double)c - real(qMp));
        if (schur < 1e-12) return false;
        score = (2.0 * log_det_Z + log(schur)) * INV_LN10;
        acc_since_refresh = 0;
        return true;
    }

    void randomize(RNG& rng) {
        for (int iter = 0; iter < 200; ++iter) {
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    X[i][j] = (rng.next_u64() & 1) ? 1 : -1;
                    Y[i][j] = (rng.next_u64() & 1) ? 1 : -1;
                }
                u[i] = (rng.next_u64() & 1) ? 1 : -1;
                v[i] = (rng.next_u64() & 1) ? 1 : -1;
                w[i] = (rng.next_u64() & 1) ? 1 : -1;
                z[i] = (rng.next_u64() & 1) ? 1 : -1;
            }
            c = (rng.next_u64() & 1) ? 1 : -1;
            if (rebuild()) return;
        }
    }

    bool load_warm(const string& path) {
        ifstream fin(path);
        if (!fin) return false;
        int val;
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) { fin >> val; X[i][j] = (int8_t)val; }
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) { fin >> val; Y[i][j] = (int8_t)val; }
        for (int i = 0; i < N; ++i) { fin >> val; u[i] = (int8_t)val; }
        for (int i = 0; i < N; ++i) { fin >> val; v[i] = (int8_t)val; }
        for (int i = 0; i < N; ++i) { fin >> val; w[i] = (int8_t)val; }
        for (int i = 0; i < N; ++i) { fin >> val; z[i] = (int8_t)val; }
        fin >> val; c = (int8_t)val;
        return rebuild();
    }

    void save(const string& path) const {
        ofstream fout(path);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) fout << (int)X[i][j] << (j + 1 == N ? '\n' : ' ');
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) fout << (int)Y[i][j] << (j + 1 == N ? '\n' : ' ');
        }
        for (int i = 0; i < N; ++i) fout << (int)u[i] << (i + 1 == N ? '\n' : ' ');
        for (int i = 0; i < N; ++i) fout << (int)v[i] << (i + 1 == N ? '\n' : ' ');
        for (int i = 0; i < N; ++i) fout << (int)w[i] << (i + 1 == N ? '\n' : ' ');
        for (int i = 0; i < N; ++i) fout << (int)z[i] << (i + 1 == N ? '\n' : ' ');
        fout << (int)c << "\n";
    }

    // Greedy 1-flip polish to exact local optimum
    int polish() {
        int flips = 0;
        while (true) {
            bool improved = false;
            // Try X and Y flips
            for (int isY = 0; isY < 2; ++isY) {
                for (int r = 0; r < N; ++r) {
                    for (int j = 0; j < N; ++j) {
                        cd delta = isY ? cd(0.0, 2.0 * Y[r][j]) : cd(-2.0 * X[r][j], 0.0);
                        cd gamma = cd(1.0, 0.0) + delta * M[j][r];
                        double gnorm = norm(gamma);
                        if (gnorm < 1e-18) continue;
                        cd new_qMp = qMp - (delta / gamma) * qM[r] * Mp[j];
                        double schur = fabs((double)c - real(new_qMp));
                        if (schur < 1e-12) continue;
                        double new_sc = (2.0 * (log_det_Z + 0.5 * log(gnorm)) + log(schur)) * INV_LN10;
                        if (new_sc > score + 1e-11) {
                            if (isY) Y[r][j] = -Y[r][j]; else X[r][j] = -X[r][j];
                            cd coef = delta / gamma;
                            cd col_r[N], row_j[N];
                            for (int k = 0; k < N; ++k) { col_r[k] = M[k][r]; row_j[k] = M[j][k]; }
                            for (int a = 0; a < N; ++a) {
                                cd fa = coef * col_r[a];
                                for (int b = 0; b < N; ++b) M[a][b] -= fa * row_j[b];
                            }
                            cd mpj = Mp[j], qmr = qM[r];
                            for (int k = 0; k < N; ++k) {
                                Mp[k] -= coef * mpj * col_r[k];
                                qM[k] -= coef * qmr * row_j[k];
                            }
                            qMp = new_qMp;
                            log_det_Z += 0.5 * log(gnorm);
                            score = new_sc;
                            ++flips;
                            improved = true;
                        }
                    }
                }
            }
            // Border flips
            for (int kind = 0; kind < 4; ++kind) {
                for (int k = 0; k < N; ++k) {
                    cd new_qMp;
                    if (kind == 0) new_qMp = qMp + cd(-2.0 * u[k], 0.0) * qM[k];
                    else if (kind == 1) new_qMp = qMp + cd(0.0, -2.0 * v[k]) * qM[k];
                    else if (kind == 2) new_qMp = qMp + cd(-2.0 * w[k], 0.0) * Mp[k];
                    else new_qMp = qMp + cd(0.0, 2.0 * z[k]) * Mp[k];
                    double schur = fabs((double)c - real(new_qMp));
                    if (schur < 1e-12) continue;
                    double new_sc = (2.0 * log_det_Z + log(schur)) * INV_LN10;
                    if (new_sc > score + 1e-11) {
                        if (kind == 0) { cd d(-2.0 * u[k], 0.0); u[k] = -u[k]; for (int i = 0; i < N; ++i) Mp[i] += M[i][k] * d; }
                        else if (kind == 1) { cd d(0.0, -2.0 * v[k]); v[k] = -v[k]; for (int i = 0; i < N; ++i) Mp[i] += M[i][k] * d; }
                        else if (kind == 2) { cd d(-2.0 * w[k], 0.0); w[k] = -w[k]; for (int i = 0; i < N; ++i) qM[i] += d * M[k][i]; }
                        else { cd d(0.0, 2.0 * z[k]); z[k] = -z[k]; for (int i = 0; i < N; ++i) qM[i] += d * M[k][i]; }
                        qMp = new_qMp;
                        score = new_sc;
                        ++flips;
                        improved = true;
                    }
                }
            }
            // c flip
            {
                double schur = fabs((double)(-c) - real(qMp));
                if (schur > 1e-12) {
                    double new_sc = (2.0 * log_det_Z + log(schur)) * INV_LN10;
                    if (new_sc > score + 1e-11) {
                        c = -c;
                        score = new_sc;
                        ++flips;
                        improved = true;
                    }
                }
            }
            if (!improved) break;
            rebuild();
        }
        rebuild();
        return flips;
    }
};

void run_pt(const string& mode, bool warm_start, int n_reps, long long total_steps, uint64_t seed) {
    vector<State> reps(n_reps);
    vector<RNG> rngs;
    vector<double> temps(n_reps);
    double t_min = 0.0005, t_max = 0.06;
    for (int r = 0; r < n_reps; ++r) {
        rngs.emplace_back(seed + 1000003ULL * (r + 1));
        temps[r] = t_min * pow(t_max / t_min, (double)r / max(1, n_reps - 1));
        if (warm_start) {
            bool ok = reps[r].load_warm("warm_skew_z2_25x2_p1.txt");
            if (!ok) { cerr << "Failed to load warm start\n"; exit(1); }
            // Perturb hotter replicas slightly to diversify
            if (r > 0) {
                int k_pert = r * 4;
                for (int p = 0; p < k_pert; ++p) {
                    int idx = rngs[r].next_int(2 * N * N);
                    int rr = (idx / N) % N, jj = idx % N;
                    if (idx < N * N) reps[r].X[rr][jj] = -reps[r].X[rr][jj];
                    else reps[r].Y[rr][jj] = -reps[r].Y[rr][jj];
                }
                while (!reps[r].rebuild()) reps[r].randomize(rngs[r]);
            }
        } else {
            reps[r].randomize(rngs[r]);
        }
    }

    State best = reps[0];
    double best_sc = best.score;

    const long long CHUNK = 5000;
    long long n_chunks = total_steps / CHUNK;
    auto t0 = chrono::steady_clock::now();

    for (long long ch = 0; ch < n_chunks; ++ch) {
        #pragma omp parallel for schedule(static)
        for (int rep = 0; rep < n_reps; ++rep) {
            auto& st = reps[rep];
            auto& rng = rngs[rep];
            double inv_T = 1.0 / temps[rep];
            for (long long step = 0; step < CHUNK; ++step) {
                int mv = rng.next_int(1351);
                if (mv < 1250) {
                    bool isY = (mv >= 625);
                    int idx = isY ? (mv - 625) : mv;
                    int r = idx / N, j = idx % N;
                    cd delta = isY ? cd(0.0, 2.0 * st.Y[r][j]) : cd(-2.0 * st.X[r][j], 0.0);
                    cd gamma = cd(1.0, 0.0) + delta * st.M[j][r];
                    double gnorm = norm(gamma);
                    if (gnorm < 1e-18) continue;
                    cd new_qMp = st.qMp - (delta / gamma) * st.qM[r] * st.Mp[j];
                    double schur = fabs((double)st.c - real(new_qMp));
                    if (schur < 1e-12) continue;
                    double new_sc = (2.0 * (st.log_det_Z + 0.5 * log(gnorm)) + log(schur)) * INV_LN10;
                    double dE = new_sc - st.score;
                    if (dE >= 0.0 || rng.next_f() < exp(dE * inv_T)) {
                        if (isY) st.Y[r][j] = -st.Y[r][j]; else st.X[r][j] = -st.X[r][j];
                        cd coef = delta / gamma;
                        cd col_r[N], row_j[N];
                        for (int k = 0; k < N; ++k) { col_r[k] = st.M[k][r]; row_j[k] = st.M[j][k]; }
                        for (int a = 0; a < N; ++a) {
                            cd fa = coef * col_r[a];
                            for (int b = 0; b < N; ++b) st.M[a][b] -= fa * row_j[b];
                        }
                        cd mpj = st.Mp[j], qmr = st.qM[r];
                        for (int k = 0; k < N; ++k) {
                            st.Mp[k] -= coef * mpj * col_r[k];
                            st.qM[k] -= coef * qmr * row_j[k];
                        }
                        st.qMp = new_qMp;
                        st.log_det_Z += 0.5 * log(gnorm);
                        st.score = new_sc;
                        if (++st.acc_since_refresh >= 15000) st.rebuild();
                    }
                } else if (mv < 1350) {
                    int bidx = mv - 1250;
                    int kind = bidx / N;
                    int k = bidx % N;
                    cd new_qMp;
                    if (kind == 0) new_qMp = st.qMp + cd(-2.0 * st.u[k], 0.0) * st.qM[k];
                    else if (kind == 1) new_qMp = st.qMp + cd(0.0, -2.0 * st.v[k]) * st.qM[k];
                    else if (kind == 2) new_qMp = st.qMp + cd(-2.0 * st.w[k], 0.0) * st.Mp[k];
                    else new_qMp = st.qMp + cd(0.0, 2.0 * st.z[k]) * st.Mp[k];
                    double schur = fabs((double)st.c - real(new_qMp));
                    if (schur < 1e-12) continue;
                    double new_sc = (2.0 * st.log_det_Z + log(schur)) * INV_LN10;
                    double dE = new_sc - st.score;
                    if (dE >= 0.0 || rng.next_f() < exp(dE * inv_T)) {
                        if (kind == 0) { cd d(-2.0 * st.u[k], 0.0); st.u[k] = -st.u[k]; for (int i = 0; i < N; ++i) st.Mp[i] += st.M[i][k] * d; }
                        else if (kind == 1) { cd d(0.0, -2.0 * st.v[k]); st.v[k] = -st.v[k]; for (int i = 0; i < N; ++i) st.Mp[i] += st.M[i][k] * d; }
                        else if (kind == 2) { cd d(-2.0 * st.w[k], 0.0); st.w[k] = -st.w[k]; for (int i = 0; i < N; ++i) st.qM[i] += d * st.M[k][i]; }
                        else { cd d(0.0, 2.0 * st.z[k]); st.z[k] = -st.z[k]; for (int i = 0; i < N; ++i) st.qM[i] += d * st.M[k][i]; }
                        st.qMp = new_qMp;
                        st.score = new_sc;
                    }
                } else {
                    double schur = fabs((double)(-st.c) - real(st.qMp));
                    if (schur < 1e-12) continue;
                    double new_sc = (2.0 * st.log_det_Z + log(schur)) * INV_LN10;
                    double dE = new_sc - st.score;
                    if (dE >= 0.0 || rng.next_f() < exp(dE * inv_T)) {
                        st.c = -st.c;
                        st.score = new_sc;
                    }
                }
            }
        }
        // Check best & swap replicas
        for (int r = 0; r < n_reps; ++r) {
            if (reps[r].score > best_sc + 1e-10) {
                State cand = reps[r];
                if (cand.rebuild() && cand.score > best_sc + 1e-10) {
                    best = cand;
                    best_sc = cand.score;
                }
            }
        }
        int parity = (int)(ch & 1);
        for (int r = parity; r + 1 < n_reps; r += 2) {
            double dBeta = (1.0 / temps[r]) - (1.0 / temps[r + 1]);
            double dE = reps[r + 1].score - reps[r].score;
            if (dBeta * dE >= 0.0 || rngs[0].next_f() < exp(dBeta * dE)) {
                swap(reps[r], reps[r + 1]);
            }
        }
    }
    int pf = best.polish();
    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << fixed << setprecision(12)
         << "[" << mode << "] best=" << best.score
         << " (vs #1: " << (best.score - WR) << ", polish_flips=" << pf
         << ", time=" << setprecision(2) << elapsed << "s)\n";
    best.save("best_skew_z2_" + mode + ".txt");
}

int main() {
    cout << "Running Skew-Z2 25x2+1 (1351 bits) PT-SA...\n" << flush;
    // 1. Warm start from 2x25+1 (43.288056) with 8 replicas x 4M steps = 32M proposals
    run_pt("warm", true, 8, 4000000, 123456789ULL);
    // 2. Fresh random PT-SA with 8 replicas x 4M steps = 32M proposals
    run_pt("fresh1", false, 8, 4000000, 987654321ULL);
    return 0;
}
