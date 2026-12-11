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

    int steepest_ascent(int max_steps = 500) {
        int flips = 0;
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
            flips++;
            if ((s & 63) == 63) recompute_inv();
        }
        recompute_inv();
        return flips;
    }
};

int main() {
    int baseA[N][N];
    ifstream in("/tmp/h48_bordered_best.txt");
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) in >> baseA[i][j];

    SMState st0;
    st0.init_from(baseA);
    cout << "Initial 3-bordered H_48: " << fixed << setprecision(6) << log10_det51(st0.A) << endl;
    int f0 = st0.steepest_ascent(500);
    double sc0 = log10_det51(st0.A);
    cout << "Direct unrestricted 1-flip ascent: " << sc0 << " (" << f0 << " flips)" << endl;

    auto t0 = chrono::steady_clock::now();
    double max_sec = 20.0;
    double best_scores[2] = {sc0, sc0};
    int best_mats[2][N][N];
    memcpy(best_mats[0], st0.A, sizeof(st0.A));
    memcpy(best_mats[1], st0.A, sizeof(st0.A));

    auto worker = [&](int tid) {
        mt19937_64 rng(31415926ULL * (tid + 1));
        uniform_real_distribution<double> u01(0.0, 1.0);
        SMState st;
        st.init_from(st0.A);
        double best_sc = sc0;
        long long steps = 0;
        int restarts = 0;
        while (chrono::duration<double>(chrono::steady_clock::now() - t0).count() < max_sec) {
            int K = 35000;
            for (int k = 0; k < K; ++k) {
                double frac = (double)k / K;
                double T = 0.04 * pow(0.0003 / 0.04, frac);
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
            st.steepest_ascent(400);
            double sc = st.logdet / log(10.0);
            if (sc > best_sc) {
                best_sc = sc;
                memcpy(best_mats[tid], st.A, sizeof(st.A));
            }
            restarts++;
            st.init_from(best_mats[tid]);
            int n_kick = 15 + (rng() % 35);
            for (int i = 0; i < n_kick; ++i) {
                int r = rng() % N, c = rng() % N;
                st.A[r][c] = -st.A[r][c];
            }
            if (!st.recompute_inv()) st.init_from(best_mats[tid]);
        }
        best_scores[tid] = log10_det51(best_mats[tid]);
        cout << "Thread " << tid << ": best = " << fixed << setprecision(6)
             << best_scores[tid] << " (restarts=" << restarts << ", steps=" << steps << ")" << endl;
    };

    thread th0(worker, 0), th1(worker, 1);
    th0.join(); th1.join();
    double gbest = max(best_scores[0], best_scores[1]);
    cout << "Global best from 3-bordered H_48 unrestricted SM-SA: " << fixed << setprecision(6) << gbest << endl;
    if (gbest > 43.34108292115729) {
        int win = (best_scores[0] >= best_scores[1]) ? 0 : 1;
        ofstream out("/tmp/new_record_h48_sa.txt");
        out << setprecision(15) << gbest << "\n";
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                out << best_mats[win][i][j] << (j + 1 == N ? '\n' : ' ');
        cout << "*** NEW WORLD RECORD CANDIDATE SAVED!! ***" << endl;
    }
    return 0;
}
