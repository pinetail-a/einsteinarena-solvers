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

double full_log10_det_51(const vector<vector<double>>& A_in) {
    double A[51][51];
    for (int i = 0; i < 51; ++i)
        for (int j = 0; j < 51; ++j)
            A[i][j] = A_in[i][j];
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

double log_abs_det_complex(cd* M, int n) {
    double ld = 0.0;
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double best = norm(M[i * n + i]);
        for (int r = i + 1; r < n; ++r) {
            double nr = norm(M[r * n + i]);
            if (nr > best) { best = nr; piv = r; }
        }
        if (best < 1e-24) return -1e9;
        if (piv != i) {
            for (int j = i; j < n; ++j) swap(M[i * n + j], M[piv * n + j]);
        }
        cd diag = M[i * n + i];
        ld += 0.5 * log(norm(diag));
        cd inv = cd(1.0, 0.0) / diag;
        for (int r = i + 1; r < n; ++r) {
            cd f = M[r * n + i] * inv;
            for (int j = i + 1; j < n; ++j) M[r * n + j] -= f * M[i * n + j];
        }
    }
    return ld;
}

// =========================================================================
// PART 1: Twisted 2x25 + 1 (105 bits): A = [[C0, C1, u], [C2, P_k C3, v], [w, z, c]]
// where (P_k C)[r, c] = C[k*r mod 25, c] = vec[(c - k*r) mod 25]
// In DFT: (F P_k C F^{-1})[xi, om] = c_hat[om] if xi == k^{-1} * om mod 25?
// Let's check exact convention:
// (F v)[xi] = sum_r v[r] zeta^{-xi r}.
// For (P_k C v)[r] = sum_c c[(c - k r) mod 25] v[c]:
// Taking DFT: sum_r zeta^{-xi r} sum_c c[c - k r] v[c].
// Let d = c - k r => c = d + k r:
// = sum_d c[d] sum_r zeta^{-xi r} v[d + k r].
// Wait: better to define C[r, c] = c[(c - r) mod P] so (C v)[r] = sum_c c[c-r] v[c].
// With e_om[c] = zeta^{om c}: (C e_om)[r] = sum_c c[c-r] zeta^{om c} = zeta^{om r} sum_d c[d] zeta^{om d} = c_hat_pos[om] * e_om[r].
// Then (P_k C e_om)[r] = (C e_om)[k r] = c_hat_pos[om] * zeta^{om k r} = c_hat_pos[om] * e_{k*om}[r]!!
// CLEAN AND EXACT!!
// =========================================================================

struct Twisted2x25 {
    int k_twist;
    vector<vector<int>> orbits; // orbits of <k_twist> on {1..24}
    cd W[25][25]; // W[om][d] = exp(+2*pi*i * om * d / 25)

    Twisted2x25(int k) : k_twist(k) {
        for (int om = 0; om < 25; ++om)
            for (int d = 0; d < 25; ++d)
                W[om][d] = exp(cd(0.0, 2.0 * PI * om * d / 25.0));
        vector<int> vis(25, 0);
        for (int om = 1; om < 25; ++om) {
            if (vis[om]) continue;
            vector<int> orb;
            int cur = om;
            while (!vis[cur]) {
                vis[cur] = 1;
                orb.push_back(cur);
                cur = (cur * k_twist) % 25;
            }
            orbits.push_back(orb);
        }
    }

    // State: 4*25 = 100 circulant bits + 5 border bits (u, v, w, z, c constant on blocks)
    struct St {
        int8_t b[4][25];
        int8_t u, v, w, z, c;
        cd chat[4][25]; // chat[blk][om] = sum_d b[blk][d] * W[om][d]
        double score;
    };

    double eval_full(const St& st) const {
        // DC mode (om=0): 3x3 real matrix
        // Row sums of C0, C1, C2, P_k C3 are chat[0..3][0].real()
        // Border: u*1_25, v*1_25 on right, w*1_25^T, z*1_25^T on bottom, c at (50,50)
        // In normalized DFT basis (1/sqrt(25) * 1_25):
        // M0 = [[c0, c1, 5*u], [c2, c3, 5*v], [5*w, 5*z, c]]
        double c0 = st.chat[0][0].real(), c1 = st.chat[1][0].real();
        double c2 = st.chat[2][0].real(), c3 = st.chat[3][0].real();
        double u5 = 5.0 * st.u, v5 = 5.0 * st.v, w5 = 5.0 * st.w, z5 = 5.0 * st.z, cc = (double)st.c;
        double det0 = c0 * (c3 * cc - v5 * z5) - c1 * (c2 * cc - v5 * w5) + u5 * (c2 * z5 - c3 * w5);
        if (fabs(det0) < 1e-12) return -1e9;
        double ld = log(fabs(det0));

        // Non-zero orbits
        cd M[400]; // max 2*10 = 20 => 400
        for (const auto& orb : orbits) {
            int L = orb.size();
            int dim = 2 * L;
            fill(M, M + dim * dim, cd(0.0, 0.0));
            for (int t = 0; t < L; ++t) {
                int om = orb[t];
                int t_next = (t + 1) % L; // k_twist * om is orb[t_next]!
                // Block (0,0): C0 maps om -> om
                M[t * dim + t] = st.chat[0][om];
                // Block (0,1): C1 maps om -> om
                M[t * dim + (L + t)] = st.chat[1][om];
                // Block (1,0): C2 maps om -> om
                M[(L + t) * dim + t] = st.chat[2][om];
                // Block (1,1): P_k C3 maps om -> k*om = orb[t_next]
                M[(L + t_next) * dim + (L + t)] = st.chat[3][om];
            }
            double ldo = log_abs_det_complex(M, dim);
            if (ldo < -1e8) return -1e9;
            ld += ldo;
        }
        return ld * INV_LN10;
    }

    vector<vector<double>> to_matrix(const St& st) const {
        vector<vector<double>> A(51, vector<double>(51, 0.0));
        for (int r = 0; r < 25; ++r) {
            int kr = (k_twist * r) % 25;
            for (int c = 0; c < 25; ++c) {
                int d = (c - r + 25) % 25;
                int dk = (c - kr + 25) % 25;
                A[r][c] = st.b[0][d];
                A[r][25 + c] = st.b[1][d];
                A[25 + r][c] = st.b[2][d];
                A[25 + r][25 + c] = st.b[3][dk];
            }
            A[r][50] = st.u;
            A[25 + r][50] = st.v;
            A[50][r] = st.w;
            A[50][25 + r] = st.z;
        }
        A[50][50] = st.c;
        return A;
    }

    void recompute_chat(St& st) const {
        for (int blk = 0; blk < 4; ++blk) {
            for (int om = 0; om < 25; ++om) {
                cd s(0.0, 0.0);
                for (int d = 0; d < 25; ++d) s += (double)st.b[blk][d] * W[om][d];
                st.chat[blk][om] = s;
            }
        }
        st.score = eval_full(st);
    }

    void run(long long steps_per_rep, int n_reps, uint64_t seed) {
        // Self-test against 51x51 LU
        RNG trng(seed ^ 0x5555ULL);
        St tst;
        for (int blk = 0; blk < 4; ++blk)
            for (int d = 0; d < 25; ++d) tst.b[blk][d] = (trng.next_u64() & 1) ? 1 : -1;
        tst.u = 1; tst.v = -1; tst.w = 1; tst.z = 1; tst.c = -1;
        recompute_chat(tst);
        double direct = full_log10_det_51(to_matrix(tst));
        if (fabs(tst.score - direct) > 1e-10) {
            cerr << "VERIFY FAILED for 2x25+1 k=" << k_twist << ": " << tst.score << " vs " << direct << "\n";
            exit(1);
        }

        vector<St> reps(n_reps);
        vector<RNG> rngs;
        vector<double> temps(n_reps);
        double t_min = 0.001, t_max = 0.08;
        for (int r = 0; r < n_reps; ++r) {
            rngs.emplace_back(seed + 1000003ULL * (r + 1));
            temps[r] = t_min * pow(t_max / t_min, (double)r / max(1, n_reps - 1));
            for (int blk = 0; blk < 4; ++blk)
                for (int d = 0; d < 25; ++d) reps[r].b[blk][d] = (rngs[r].next_u64() & 1) ? 1 : -1;
            reps[r].u = (rngs[r].next_u64() & 1) ? 1 : -1;
            reps[r].v = (rngs[r].next_u64() & 1) ? 1 : -1;
            reps[r].w = (rngs[r].next_u64() & 1) ? 1 : -1;
            reps[r].z = (rngs[r].next_u64() & 1) ? 1 : -1;
            reps[r].c = (rngs[r].next_u64() & 1) ? 1 : -1;
            recompute_chat(reps[r]);
        }

        St best = reps[0];
        const long long CHUNK = 2000;
        long long n_chunks = steps_per_rep / CHUNK;
        auto t0 = chrono::steady_clock::now();

        for (long long ch = 0; ch < n_chunks; ++ch) {
            #pragma omp parallel for schedule(static)
            for (int rep = 0; rep < n_reps; ++rep) {
                auto& st = reps[rep];
                auto& rng = rngs[rep];
                double inv_T = 1.0 / temps[rep];
                for (long long step = 0; step < CHUNK; ++step) {
                    int mv = rng.next_int(105);
                    if (mv < 100) {
                        int blk = mv / 25, d = mv % 25;
                        double delta = -2.0 * st.b[blk][d];
                        for (int om = 0; om < 25; ++om) st.chat[blk][om] += delta * W[om][d];
                        double nsc = eval_full(st);
                        double dE = nsc - st.score;
                        if (dE >= 0.0 || rng.next_f() < exp(dE * inv_T)) {
                            st.b[blk][d] = -st.b[blk][d];
                            st.score = nsc;
                        } else {
                            for (int om = 0; om < 25; ++om) st.chat[blk][om] -= delta * W[om][d];
                        }
                    } else {
                        int8_t* ptr = (mv == 100) ? &st.u : (mv == 101) ? &st.v : (mv == 102) ? &st.w : (mv == 103) ? &st.z : &st.c;
                        *ptr = -(*ptr);
                        double nsc = eval_full(st);
                        double dE = nsc - st.score;
                        if (dE >= 0.0 || rng.next_f() < exp(dE * inv_T)) {
                            st.score = nsc;
                        } else {
                            *ptr = -(*ptr);
                        }
                    }
                }
            }
            for (int r = 0; r < n_reps; ++r) {
                if (reps[r].score > best.score) best = reps[r];
            }
            int parity = (int)(ch & 1);
            for (int r = parity; r + 1 < n_reps; r += 2) {
                double dBeta = (1.0 / temps[r]) - (1.0 / temps[r + 1]);
                double dE = reps[r + 1].score - reps[r].score;
                if (dBeta * dE >= 0.0 || rngs[0].next_f() < exp(dBeta * dE)) swap(reps[r], reps[r + 1]);
            }
        }
        double ver = full_log10_det_51(to_matrix(best));
        double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        cout << fixed << setprecision(12)
             << "[Twisted 2x25+1 k=" << setw(2) << k_twist << "] best=" << ver
             << " (vs #1: " << (ver - WR) << ", err=" << scientific << setprecision(1) << fabs(ver - best.score)
             << fixed << setprecision(2) << ", t=" << el << "s)\n" << flush;
    }
};

// =========================================================================
// PART 2: H4-Twisted 3x17 (153 bits): K[3][3] in {1, 4, 16, 13} mod 17
// Orbits of H4 on {1..16}: 4 orbits of size 4!
// Each orbit gives a 12x12 complex matrix!
// =========================================================================

struct Twisted3x17 {
    int K[3][3];
    int K_idx[3][3]; // index in {0:1, 1:4, 2:16, 3:13}
    int orbits[4][4] = {
        {1, 4, 16, 13},
        {2, 8, 15, 9},
        {3, 12, 14, 5},
        {6, 7, 11, 10}
    };
    cd W[17][17];

    Twisted3x17(int k11, int k12, int k21, int k22) {
        int raw[3][3] = {{1, 1, 1}, {1, k11, k12}, {1, k21, k22}};
        auto to_idx = [](int k) { return k == 1 ? 0 : k == 4 ? 1 : k == 16 ? 2 : 3; };
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                K[i][j] = raw[i][j];
                K_idx[i][j] = to_idx(raw[i][j]);
            }
        for (int om = 0; om < 17; ++om)
            for (int d = 0; d < 17; ++d)
                W[om][d] = exp(cd(0.0, 2.0 * PI * om * d / 17.0));
    }

    struct St {
        int8_t b[3][3][17];
        cd chat[3][3][17];
        double score;
    };

    double eval_full(const St& st) const {
        // DC mode (3x3 real)
        double a[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                a[i][j] = st.chat[i][j][0].real();
        double det0 = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                    - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                    + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        if (fabs(det0) < 1e-12) return -1e9;
        double ld = log(fabs(det0));

        // 4 orbits of size 4 => 12x12 complex each
        cd M[144];
        for (int oi = 0; oi < 4; ++oi) {
            fill(M, M + 144, cd(0.0, 0.0));
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    int shift = K_idx[i][j];
                    for (int t = 0; t < 4; ++t) {
                        int om = orbits[oi][t];
                        int t_to = (t + shift) & 3;
                        M[(i * 4 + t_to) * 12 + (j * 4 + t)] = st.chat[i][j][om];
                    }
                }
            }
            double ldo = log_abs_det_complex(M, 12);
            if (ldo < -1e8) return -1e9;
            ld += ldo;
        }
        return ld * INV_LN10;
    }

    vector<vector<double>> to_matrix(const St& st) const {
        vector<vector<double>> A(51, vector<double>(51, 0.0));
        for (int bi = 0; bi < 3; ++bi)
            for (int bj = 0; bj < 3; ++bj) {
                int k = K[bi][bj];
                for (int r = 0; r < 17; ++r) {
                    int kr = (k * r) % 17;
                    for (int c = 0; c < 17; ++c) {
                        int d = (c - kr + 17) % 17;
                        A[bi * 17 + r][bj * 17 + c] = st.b[bi][bj][d];
                    }
                }
            }
        return A;
    }

    void recompute_chat(St& st) const {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int om = 0; om < 17; ++om) {
                    cd s(0.0, 0.0);
                    for (int d = 0; d < 17; ++d) s += (double)st.b[i][j][d] * W[om][d];
                    st.chat[i][j][om] = s;
                }
        st.score = eval_full(st);
    }

    void run(const string& tag, long long steps_per_rep, int n_reps, uint64_t seed) {
        // Self-test
        RNG trng(seed ^ 0x7777ULL);
        St tst;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int d = 0; d < 17; ++d) tst.b[i][j][d] = (trng.next_u64() & 1) ? 1 : -1;
        recompute_chat(tst);
        double direct = full_log10_det_51(to_matrix(tst));
        if (fabs(tst.score - direct) > 1e-10) {
            cerr << "VERIFY FAILED for 3x17 " << tag << ": " << tst.score << " vs " << direct << "\n";
            exit(1);
        }

        vector<St> reps(n_reps);
        vector<RNG> rngs;
        vector<double> temps(n_reps);
        double t_min = 0.001, t_max = 0.08;
        for (int r = 0; r < n_reps; ++r) {
            rngs.emplace_back(seed + 1000003ULL * (r + 1));
            temps[r] = t_min * pow(t_max / t_min, (double)r / max(1, n_reps - 1));
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    for (int d = 0; d < 17; ++d) reps[r].b[i][j][d] = (rngs[r].next_u64() & 1) ? 1 : -1;
            recompute_chat(reps[r]);
        }

        St best = reps[0];
        const long long CHUNK = 1000;
        long long n_chunks = steps_per_rep / CHUNK;
        auto t0 = chrono::steady_clock::now();

        for (long long ch = 0; ch < n_chunks; ++ch) {
            #pragma omp parallel for schedule(static)
            for (int rep = 0; rep < n_reps; ++rep) {
                auto& st = reps[rep];
                auto& rng = rngs[rep];
                double inv_T = 1.0 / temps[rep];
                for (long long step = 0; step < CHUNK; ++step) {
                    int mv = rng.next_int(153);
                    int blk = mv / 17, d = mv % 17;
                    int bi = blk / 3, bj = blk % 3;
                    double delta = -2.0 * st.b[bi][bj][d];
                    for (int om = 0; om < 17; ++om) st.chat[bi][bj][om] += delta * W[om][d];
                    double nsc = eval_full(st);
                    double dE = nsc - st.score;
                    if (dE >= 0.0 || rng.next_f() < exp(dE * inv_T)) {
                        st.b[bi][bj][d] = -st.b[bi][bj][d];
                        st.score = nsc;
                    } else {
                        for (int om = 0; om < 17; ++om) st.chat[bi][bj][om] -= delta * W[om][d];
                    }
                }
            }
            for (int r = 0; r < n_reps; ++r) {
                if (reps[r].score > best.score) best = reps[r];
            }
            int parity = (int)(ch & 1);
            for (int r = parity; r + 1 < n_reps; r += 2) {
                double dBeta = (1.0 / temps[r]) - (1.0 / temps[r + 1]);
                double dE = reps[r + 1].score - reps[r].score;
                if (dBeta * dE >= 0.0 || rngs[0].next_f() < exp(dBeta * dE)) swap(reps[r], reps[r + 1]);
            }
        }
        double ver = full_log10_det_51(to_matrix(best));
        double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        cout << fixed << setprecision(12)
             << "[H4-Twisted 3x17 " << tag << "] best=" << ver
             << " (vs #1: " << (ver - WR) << ", err=" << scientific << setprecision(1) << fabs(ver - best.score)
             << fixed << setprecision(2) << ", t=" << el << "s)\n" << flush;
    }
};

int main() {
    cout << "=== PART 1: Twisted 2x25+1 (105 bits) ===\n" << flush;
    for (int k : {24, 7, 6}) {
        Twisted2x25 solver(k);
        solver.run(250000, 8, 100000ULL + k);
    }

    cout << "\n=== PART 2: H4-Twisted 3x17 (153 bits, all 8 new classes) ===\n" << flush;
    vector<array<int, 4>> h4_classes = {
        {1, 1, 1, 4},
        {1, 1, 4, 16},
        {1, 4, 4, 1},
        {1, 4, 4, 4},
        {1, 4, 4, 13},
        {1, 4, 16, 1},
        {1, 16, 16, 4},
        {4, 16, 16, 4}
    };
    for (size_t i = 0; i < h4_classes.size(); ++i) {
        auto c = h4_classes[i];
        string tag = "(" + to_string(c[0]) + "," + to_string(c[1]) + "," + to_string(c[2]) + "," + to_string(c[3]) + ")";
        Twisted3x17 solver(c[0], c[1], c[2], c[3]);
        solver.run(tag, 120000, 8, 200000ULL + i * 97);
    }
    return 0;
}
