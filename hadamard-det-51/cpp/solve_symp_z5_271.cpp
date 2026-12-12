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

cd W5[3][5]; // W5[k][d] = exp(+2*pi*i * k * d / 5) for k=0,1,2

double log_abs_det_real11(double M[11][11]) {
    double ld = 0.0;
    for (int i = 0; i < 11; ++i) {
        int piv = i;
        double best = fabs(M[i][i]);
        for (int r = i + 1; r < 11; ++r)
            if (fabs(M[r][i]) > best) { best = fabs(M[r][i]); piv = r; }
        if (best < 1e-13) return -1e9;
        if (piv != i) for (int j = i; j < 11; ++j) swap(M[i][j], M[piv][j]);
        ld += log(fabs(M[i][i]));
        double inv = 1.0 / M[i][i];
        for (int r = i + 1; r < 11; ++r) {
            double f = M[r][i] * inv;
            for (int j = i + 1; j < 11; ++j) M[r][j] -= f * M[i][j];
        }
    }
    return ld;
}

double log_abs_det_c10(cd M[10][10]) {
    double ld = 0.0;
    for (int i = 0; i < 10; ++i) {
        int piv = i;
        double best = norm(M[i][i]);
        for (int r = i + 1; r < 10; ++r)
            if (norm(M[r][i]) > best) { best = norm(M[r][i]); piv = r; }
        if (best < 1e-24) return -1e9;
        if (piv != i) for (int j = i; j < 10; ++j) swap(M[i][j], M[piv][j]);
        ld += 0.5 * log(norm(M[i][i]));
        cd inv = cd(1.0, 0.0) / M[i][i];
        for (int r = i + 1; r < 10; ++r) {
            cd f = M[r][i] * inv;
            for (int j = i + 1; j < 10; ++j) M[r][j] -= f * M[i][j];
        }
    }
    return ld;
}

double full_log10_det_51(const vector<vector<double>>& A_in) {
    double A[51][51];
    for (int i = 0; i < 51; ++i)
        for (int j = 0; j < 51; ++j) A[i][j] = A_in[i][j];
    double ld = 0.0;
    for (int i = 0; i < 51; ++i) {
        int piv = i;
        double best = fabs(A[i][i]);
        for (int r = i + 1; r < 51; ++r)
            if (fabs(A[r][i]) > best) { best = fabs(A[r][i]); piv = r; }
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
    // B0[ba][bb][d], B1[ba][bb][d] in {-1, +1} (250 bits)
    int8_t B0[5][5][5], B1[5][5][5];
    // Border: u[5], v[5], w[5], z[5], c (21 bits) -> total 271 bits
    int8_t u[5], v[5], w[5], z[5], c;

    double H0_0[5][5], H1_0[5][5]; // k=0 (real)
    cd H0_1[5][5], H1_1[5][5];     // k=1 (complex)
    cd H0_2[5][5], H1_2[5][5];     // k=2 (complex)
    double score;

    void recompute_H() {
        for (int a = 0; a < 5; ++a) {
            for (int b = 0; b < 5; ++b) {
                double r0 = 0.0, r1 = 0.0;
                cd c01(0, 0), c11(0, 0), c02(0, 0), c12(0, 0);
                for (int d = 0; d < 5; ++d) {
                    double x0 = B0[a][b][d], x1 = B1[a][b][d];
                    r0 += x0; r1 += x1;
                    c01 += x0 * W5[1][d]; c11 += x1 * W5[1][d];
                    c02 += x0 * W5[2][d]; c12 += x1 * W5[2][d];
                }
                H0_0[a][b] = r0; H1_0[a][b] = r1;
                H0_1[a][b] = c01; H1_1[a][b] = c11;
                H0_2[a][b] = c02; H1_2[a][b] = c12;
            }
        }
        score = eval();
    }

    double eval() const {
        double M0[11][11];
        const double s5 = sqrt(5.0);
        for (int a = 0; a < 5; ++a) {
            for (int b = 0; b < 5; ++b) {
                M0[a][b] = H0_0[a][b];
                M0[a][5 + b] = H1_0[a][b];
                M0[5 + a][b] = -H1_0[b][a];
                M0[5 + a][5 + b] = H0_0[b][a];
            }
            M0[a][10] = s5 * u[a];
            M0[5 + a][10] = s5 * v[a];
            M0[10][a] = s5 * w[a];
            M0[10][5 + a] = s5 * z[a];
        }
        M0[10][10] = (double)c;
        double ld = log_abs_det_real11(M0);
        if (ld < -1e8) return -1e9;

        cd M1[10][10], M2[10][10];
        for (int a = 0; a < 5; ++a) {
            for (int b = 0; b < 5; ++b) {
                M1[a][b] = H0_1[a][b];
                M1[a][5 + b] = H1_1[a][b];
                M1[5 + a][b] = -conj(H1_1[b][a]);
                M1[5 + a][5 + b] = conj(H0_1[b][a]);

                M2[a][b] = H0_2[a][b];
                M2[a][5 + b] = H1_2[a][b];
                M2[5 + a][b] = -conj(H1_2[b][a]);
                M2[5 + a][5 + b] = conj(H0_2[b][a]);
            }
        }
        double ld1 = log_abs_det_c10(M1);
        if (ld1 < -1e8) return -1e9;
        double ld2 = log_abs_det_c10(M2);
        if (ld2 < -1e8) return -1e9;
        return (ld + 2.0 * (ld1 + ld2)) * INV_LN10;
    }

    vector<vector<double>> to_matrix() const {
        vector<vector<double>> A(51, vector<double>(51, 0.0));
        for (int ba = 0; ba < 5; ++ba) {
            for (int bb = 0; bb < 5; ++bb) {
                for (int r = 0; r < 5; ++r) {
                    for (int col = 0; col < 5; ++col) {
                        int d = (col - r + 5) % 5;
                        double x0 = B0[ba][bb][d];
                        double x1 = B1[ba][bb][d];
                        A[ba * 5 + r][bb * 5 + col] = x0;
                        A[ba * 5 + r][25 + bb * 5 + col] = x1;
                        A[25 + bb * 5 + col][ba * 5 + r] = -x1;
                        A[25 + bb * 5 + col][25 + ba * 5 + r] = x0;
                    }
                }
            }
            for (int r = 0; r < 5; ++r) {
                A[ba * 5 + r][50] = u[ba];
                A[25 + ba * 5 + r][50] = v[ba];
                A[50][ba * 5 + r] = w[ba];
                A[50][25 + ba * 5 + r] = z[ba];
            }
        }
        A[50][50] = c;
        return A;
    }

    void randomize(RNG& rng) {
        for (int a = 0; a < 5; ++a) {
            for (int b = 0; b < 5; ++b)
                for (int d = 0; d < 5; ++d) {
                    B0[a][b][d] = (rng.next_u64() & 1) ? 1 : -1;
                    B1[a][b][d] = (rng.next_u64() & 1) ? 1 : -1;
                }
            u[a] = (rng.next_u64() & 1) ? 1 : -1;
            v[a] = (rng.next_u64() & 1) ? 1 : -1;
            w[a] = (rng.next_u64() & 1) ? 1 : -1;
            z[a] = (rng.next_u64() & 1) ? 1 : -1;
        }
        c = (rng.next_u64() & 1) ? 1 : -1;
        recompute_H();
    }

    bool load_warm(const string& path) {
        ifstream fin(path);
        if (!fin) return false;
        int val;
        for (int a = 0; a < 5; ++a) for (int b = 0; b < 5; ++b) for (int d = 0; d < 5; ++d) { fin >> val; B0[a][b][d] = val; }
        for (int a = 0; a < 5; ++a) for (int b = 0; b < 5; ++b) for (int d = 0; d < 5; ++d) { fin >> val; B1[a][b][d] = val; }
        for (int a = 0; a < 5; ++a) { fin >> val; u[a] = val; }
        for (int a = 0; a < 5; ++a) { fin >> val; v[a] = val; }
        for (int a = 0; a < 5; ++a) { fin >> val; w[a] = val; }
        for (int a = 0; a < 5; ++a) { fin >> val; z[a] = val; }
        fin >> val; c = val;
        recompute_H();
        return true;
    }

    int polish() {
        int flips = 0;
        while (true) {
            bool imp = false;
            for (int mv = 0; mv < 271; ++mv) {
                double nsc;
                if (mv < 250) {
                    bool isB1 = (mv >= 125);
                    int idx = isB1 ? (mv - 125) : mv;
                    int a = idx / 25, b = (idx / 5) % 5, d = idx % 5;
                    double delta = isB1 ? -2.0 * B1[a][b][d] : -2.0 * B0[a][b][d];
                    if (isB1) { H1_0[a][b] += delta; H1_1[a][b] += delta * W5[1][d]; H1_2[a][b] += delta * W5[2][d]; }
                    else { H0_0[a][b] += delta; H0_1[a][b] += delta * W5[1][d]; H0_2[a][b] += delta * W5[2][d]; }
                    nsc = eval();
                    if (nsc > score + 1e-11) {
                        if (isB1) B1[a][b][d] = -B1[a][b][d]; else B0[a][b][d] = -B0[a][b][d];
                        score = nsc; ++flips; imp = true;
                    } else {
                        if (isB1) { H1_0[a][b] -= delta; H1_1[a][b] -= delta * W5[1][d]; H1_2[a][b] -= delta * W5[2][d]; }
                        else { H0_0[a][b] -= delta; H0_1[a][b] -= delta * W5[1][d]; H0_2[a][b] -= delta * W5[2][d]; }
                    }
                } else {
                    int bi = mv - 250;
                    int8_t* ptr = (bi < 5) ? &u[bi] : (bi < 10) ? &v[bi-5] : (bi < 15) ? &w[bi-10] : (bi < 20) ? &z[bi-15] : &c;
                    *ptr = -(*ptr);
                    nsc = eval();
                    if (nsc > score + 1e-11) { score = nsc; ++flips; imp = true; }
                    else *ptr = -(*ptr);
                }
            }
            if (!imp) break;
        }
        return flips;
    }
};

void run_pt(const string& tag, bool warm, int n_reps, long long steps_per_rep, uint64_t seed) {
    vector<State> reps(n_reps);
    vector<RNG> rngs;
    vector<double> temps(n_reps);
    double t_min = 0.0005, t_max = 0.08;
    for (int r = 0; r < n_reps; ++r) {
        rngs.emplace_back(seed + 1000003ULL * (r + 1));
        temps[r] = t_min * pow(t_max / t_min, (double)r / max(1, n_reps - 1));
        if (warm) {
            reps[r].load_warm("warm_symp_z5_271.txt");
            if (r > 0) {
                for (int p = 0; p < r * 3; ++p) {
                    int mv = rngs[r].next_int(250);
                    int a = (mv % 125) / 25, b = ((mv % 125) / 5) % 5, d = mv % 5;
                    if (mv < 125) reps[r].B0[a][b][d] = -reps[r].B0[a][b][d];
                    else reps[r].B1[a][b][d] = -reps[r].B1[a][b][d];
                }
                reps[r].recompute_H();
            }
        } else {
            reps[r].randomize(rngs[r]);
        }
    }
    State best = reps[0];
    for (int r = 1; r < n_reps; ++r) if (reps[r].score > best.score) best = reps[r];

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
                int mv = rng.next_int(271);
                if (mv < 250) {
                    bool isB1 = (mv >= 125);
                    int idx = isB1 ? (mv - 125) : mv;
                    int a = idx / 25, b = (idx / 5) % 5, d = idx % 5;
                    double delta = isB1 ? -2.0 * st.B1[a][b][d] : -2.0 * st.B0[a][b][d];
                    if (isB1) { st.H1_0[a][b] += delta; st.H1_1[a][b] += delta * W5[1][d]; st.H1_2[a][b] += delta * W5[2][d]; }
                    else { st.H0_0[a][b] += delta; st.H0_1[a][b] += delta * W5[1][d]; st.H0_2[a][b] += delta * W5[2][d]; }
                    double nsc = st.eval();
                    double dE = nsc - st.score;
                    if (dE >= 0.0 || rng.next_f() < exp(dE * inv_T)) {
                        if (isB1) st.B1[a][b][d] = -st.B1[a][b][d]; else st.B0[a][b][d] = -st.B0[a][b][d];
                        st.score = nsc;
                    } else {
                        if (isB1) { st.H1_0[a][b] -= delta; st.H1_1[a][b] -= delta * W5[1][d]; st.H1_2[a][b] -= delta * W5[2][d]; }
                        else { st.H0_0[a][b] -= delta; st.H0_1[a][b] -= delta * W5[1][d]; st.H0_2[a][b] -= delta * W5[2][d]; }
                    }
                } else {
                    int bi = mv - 250;
                    int8_t* ptr = (bi < 5) ? &st.u[bi] : (bi < 10) ? &st.v[bi-5] : (bi < 15) ? &st.w[bi-10] : (bi < 20) ? &st.z[bi-15] : &st.c;
                    *ptr = -(*ptr);
                    double nsc = st.eval();
                    double dE = nsc - st.score;
                    if (dE >= 0.0 || rng.next_f() < exp(dE * inv_T)) st.score = nsc;
                    else *ptr = -(*ptr);
                }
            }
        }
        for (int r = 0; r < n_reps; ++r)
            if (reps[r].score > best.score) best = reps[r];
        int parity = (int)(ch & 1);
        for (int r = parity; r + 1 < n_reps; r += 2) {
            double dBeta = (1.0 / temps[r]) - (1.0 / temps[r + 1]);
            double dE = reps[r + 1].score - reps[r].score;
            if (dBeta * dE >= 0.0 || rngs[0].next_f() < exp(dBeta * dE)) swap(reps[r], reps[r + 1]);
        }
    }
    int pf = best.polish();
    double ver = full_log10_det_51(best.to_matrix());
    double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << fixed << setprecision(12)
         << "[Symp-Z5 271b " << tag << "] best=" << ver
         << " (vs #1: " << (ver - WR) << ", err=" << scientific << setprecision(1) << fabs(ver - best.score)
         << fixed << setprecision(2) << ", polish=" << pf << ", t=" << el << "s)\n" << flush;
    if (ver > 43.289) {
        auto M = best.to_matrix();
        ofstream fout("best_symp_z5_271_" + tag + ".txt");
        for (int i = 0; i < 51; ++i)
            for (int j = 0; j < 51; ++j)
                fout << (int)M[i][j] << (j == 50 ? '\n' : ' ');
    }
}

int main() {
    for (int k = 0; k < 3; ++k)
        for (int d = 0; d < 5; ++d)
            W5[k][d] = exp(cd(0.0, 2.0 * PI * k * d / 5.0));

    // Self-verify on warm start
    State ws;
    if (!ws.load_warm("warm_symp_z5_271.txt")) { cerr << "Missing warm file\n"; return 1; }
    double ver = full_log10_det_51(ws.to_matrix());
    cout << fixed << setprecision(12) << "Warm-start verify: dft=" << ws.score << ", full51=" << ver
         << ", err=" << scientific << setprecision(1) << fabs(ws.score - ver) << "\n" << flush;
    if (fabs(ws.score - ver) > 1e-10) { cerr << "VERIFY FAILED!\n"; return 1; }

    run_pt("warm", true, 8, 500000, 111111ULL);
    run_pt("fresh1", false, 8, 500000, 222222ULL);
    run_pt("fresh2", false, 8, 500000, 333333ULL);
    return 0;
}
