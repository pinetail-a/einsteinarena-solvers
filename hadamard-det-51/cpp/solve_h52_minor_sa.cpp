#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <thread>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <cstring>

using namespace std;

const int N = 51;

// Build Paley Type II Hadamard matrix of order 52 (from GF(25), 25 = 1 mod 4):
// GF(25) = F_5[x] / (x^2 - 2) (2 is non-square mod 5)
void build_H52(int H[52][52]) {
    // 25 elements (a, b) with a, b in 0..4, index = 5*a + b
    auto add = [](int u, int v) {
        int a1 = u / 5, b1 = u % 5, a2 = v / 5, b2 = v % 5;
        return 5 * ((a1 + a2) % 5) + ((b1 + b2) % 5);
    };
    auto sub = [](int u, int v) {
        int a1 = u / 5, b1 = u % 5, a2 = v / 5, b2 = v % 5;
        return 5 * ((a1 - a2 + 5) % 5) + ((b1 - b2 + 5) % 5);
    };
    auto mul = [](int u, int v) {
        int a1 = u / 5, b1 = u % 5, a2 = v / 5, b2 = v % 5;
        // (a1 x + b1)(a2 x + b2) = (a1*b2 + b1*a2) x + (2*a1*a2 + b1*b2)
        int a3 = (a1 * b2 + b1 * a2) % 5;
        int b3 = (2 * a1 * a2 + b1 * b2) % 5;
        return 5 * a3 + b3;
    };
    int chi[25];
    for (int i = 0; i < 25; ++i) chi[i] = -1;
    chi[0] = 0;
    for (int i = 1; i < 25; ++i) chi[mul(i, i)] = 1;

    // Jacobsthal / Conference matrix Q of order 26 (0 on diag, +/-1 off-diag, symmetric since 25 = 1 mod 4)
    int Q[26][26];
    Q[0][0] = 0;
    for (int i = 1; i < 26; ++i) { Q[0][i] = 1; Q[i][0] = 1; }
    for (int i = 0; i < 25; ++i)
        for (int j = 0; j < 25; ++j)
            Q[i + 1][j + 1] = chi[sub(i, j)];

    // Paley Type II: H_52 = Q (x) [[1,1],[1,-1]] + I_26 (x) [[1,-1],[-1,-1]]
    for (int i = 0; i < 26; ++i) {
        for (int j = 0; j < 26; ++j) {
            if (i == j) {
                H[2*i][2*j]     =  1; H[2*i][2*j+1]     = -1;
                H[2*i+1][2*j]   = -1; H[2*i+1][2*j+1]   = -1;
            } else {
                int q = Q[i][j];
                H[2*i][2*j]     =  q; H[2*i][2*j+1]     =  q;
                H[2*i+1][2*j]   =  q; H[2*i+1][2*j+1]   = -q;
            }
        }
    }
}

double log10_det51(const int A[N][N]) {
    double M[N][N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) M[i][j] = (double)A[i][j];
    double logdet = 0.0;
    for (int i = 0; i < N; ++i) {
        int piv = i; double mx = fabs(M[i][i]);
        for (int r = i + 1; r < N; ++r)
            if (fabs(M[r][i]) > mx) { mx = fabs(M[r][i]); piv = r; }
        if (mx < 1e-12) return -1e9;
        if (piv != i) for (int c = i; c < N; ++c) swap(M[i][c], M[piv][c]);
        logdet += log(mx);
        double inv_p = 1.0 / M[i][i];
        for (int r = i + 1; r < N; ++r) {
            double f = M[r][i] * inv_p;
            if (f != 0.0) for (int c = i + 1; c < N; ++c) M[r][c] -= f * M[i][c];
        }
    }
    return logdet / log(10.0);
}

struct SMState {
    int A[N][N];
    double invA[N][N];
    double logdet;

    bool init_from(const int src[N][N]) {
        memcpy(A, src, sizeof(A));
        return recompute_inv();
    }

    bool recompute_inv() {
        double M[N][2 * N];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                M[i][j] = (double)A[i][j];
                M[i][N + j] = (i == j) ? 1.0 : 0.0;
            }
        logdet = 0.0;
        for (int i = 0; i < N; ++i) {
            int piv = i; double mx = fabs(M[i][i]);
            for (int r = i + 1; r < N; ++r)
                if (fabs(M[r][i]) > mx) { mx = fabs(M[r][i]); piv = r; }
            if (mx < 1e-11) return false;
            if (piv != i) for (int c = 0; c < 2 * N; ++c) swap(M[i][c], M[piv][c]);
            logdet += log(mx);
            double inv_p = 1.0 / M[i][i];
            for (int c = 0; c < 2 * N; ++c) M[i][c] *= inv_p;
            for (int r = 0; r < N; ++r) {
                if (r == i) continue;
                double f = M[r][i];
                if (f != 0.0) for (int c = 0; c < 2 * N; ++c) M[r][c] -= f * M[i][c];
            }
        }
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) invA[i][j] = M[i][N + j];
        return true;
    }

    inline double flip_ratio(int r, int c) const {
        return fabs(1.0 - 2.0 * A[r][c] * invA[c][r]);
    }

    void apply_flip(int r, int c) {
        double delta = -2.0 * A[r][c];
        double denom = 1.0 + delta * invA[c][r];
        double col_u[N], row_v[N];
        for (int i = 0; i < N; ++i) col_u[i] = invA[i][r];
        for (int j = 0; j < N; ++j) row_v[j] = invA[c][j];
        double coeff = delta / denom;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                invA[i][j] -= coeff * col_u[i] * row_v[j];
        A[r][c] = -A[r][c];
        logdet += log(fabs(denom));
    }

    void steepest_ascent(int max_steps = 500) {
        for (int s = 0; s < max_steps; ++s) {
            int br = -1, bc = -1;
            double bfac = 1.0 + 1e-9;
            for (int r = 0; r < N; ++r)
                for (int c = 0; c < N; ++c) {
                    double fac = flip_ratio(r, c);
                    if (fac > bfac) { bfac = fac; br = r; bc = c; }
                }
            if (br == -1) break;
            apply_flip(br, bc);
            if ((s & 63) == 63) recompute_inv();
        }
        recompute_inv();
    }
};

int main() {
    int H52[52][52];
    build_H52(H52);
    // Verify H52 * H52^T == 52 I
    for (int i = 0; i < 52; ++i)
        for (int j = 0; j < 52; ++j) {
            int s = 0;
            for (int k = 0; k < 52; ++k) s += H52[i][k] * H52[j][k];
            if (s != (i == j ? 52 : 0)) { cerr << "H52 invalid!" << endl; return 1; }
        }
    int baseA[N][N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) baseA[i][j] = H52[i][j];
    cout << "Verified Paley Type II H_52! 51x51 minor log10|det| = "
         << fixed << setprecision(6) << log10_det51(baseA) << endl;

    auto t0 = chrono::steady_clock::now();
    double max_sec = 22.0;
    double best_scores[2] = {-1e9, -1e9};
    int best_mats[2][N][N];

    auto worker = [&](int tid) {
        mt19937_64 rng(909091ULL * (tid + 1));
        uniform_real_distribution<double> u01(0.0, 1.0);
        SMState st;
        st.init_from(baseA);
        // Thread 0: SA directly from H52 minor; Thread 1: SA from H52 minor with ruin-and-recreate
        double best_sc = st.logdet / log(10.0);
        memcpy(best_mats[tid], st.A, sizeof(st.A));
        long long steps = 0;
        int restarts = 0;
        while (chrono::duration<double>(chrono::steady_clock::now() - t0).count() < max_sec) {
            // Anneal from T=0.06 down to T=0.0005 over 40,000 steps
            int K = 40000;
            for (int k = 0; k < K; ++k) {
                double frac = (double)k / K;
                double T = 0.05 * pow(0.0004 / 0.05, frac);
                int r = rng() % N, c = rng() % N;
                double fac = st.flip_ratio(r, c);
                if (fac < 1e-6) continue;
                double d_log10 = log(fac) / log(10.0);
                if (d_log10 >= 0 || u01(rng) < exp(d_log10 / T)) {
                    st.apply_flip(r, c);
                    double sc = st.logdet / log(10.0);
                    if (sc > best_sc) {
                        best_sc = sc;
                        memcpy(best_mats[tid], st.A, sizeof(st.A));
                    }
                }
                if ((k & 255) == 255) st.recompute_inv();
                steps++;
            }
            st.steepest_ascent(300);
            double sc = st.logdet / log(10.0);
            if (sc > best_sc) {
                best_sc = sc;
                memcpy(best_mats[tid], st.A, sizeof(st.A));
            }
            restarts++;
            // Restart from best matrix with 30-60 random flips (or from H52 minor every 3rd restart)
            if (restarts % 3 == 0) st.init_from(baseA);
            else st.init_from(best_mats[tid]);
            int n_kick = 25 + (rng() % 45);
            for (int i = 0; i < n_kick; ++i) {
                int r = rng() % N, c = rng() % N;
                st.A[r][c] = -st.A[r][c];
            }
            if (!st.recompute_inv()) st.init_from(baseA);
        }
        best_scores[tid] = log10_det51(best_mats[tid]);
        cout << "Thread " << tid << " (H52-minor SM-SA): best = " << fixed << setprecision(6)
             << best_scores[tid] << " (restarts=" << restarts << ", steps=" << steps << ")" << endl;
    };

    thread th0(worker, 0), th1(worker, 1);
    th0.join(); th1.join();
    double gbest = max(best_scores[0], best_scores[1]);
    cout << "Global best from H52-minor unrestricted SM-SA: " << fixed << setprecision(6) << gbest << endl;
    if (gbest > 43.34108292115729) {
        int win = (best_scores[0] >= best_scores[1]) ? 0 : 1;
        ofstream out("/tmp/new_record_h52_sa.txt");
        out << setprecision(15) << gbest << "\n";
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                out << best_mats[win][i][j] << (j + 1 == N ? '\n' : ' ');
        cout << "*** NEW WORLD RECORD CANDIDATE SAVED!! ***" << endl;
    }
    return 0;
}
