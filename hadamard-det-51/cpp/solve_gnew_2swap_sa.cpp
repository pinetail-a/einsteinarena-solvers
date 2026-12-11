#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <thread>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>

using namespace std;

const int N = 51;
int Gnew[N][N];
const int b_start[8] = {0, 3, 6, 9, 12, 24, 36, 48};
const int b_len[8]   = {3, 3, 3, 3, 12, 12, 12, 3};
int col_sums[N][8];

void init_Gnew() {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            Gnew[i][j] = (i == j) ? 51 : -1;
    // Same clique: +3
    for (int b = 0; b < 8; ++b)
        for (int i = b_start[b]; i < b_start[b] + b_len[b]; ++i)
            for (int j = b_start[b]; j < b_start[b] + b_len[b]; ++j)
                if (i != j) Gnew[i][j] = 3;
    // Plus3 cross-cliques: (0,2), (0,3), (1,2), (1,3)
    int pairs[4][2] = {{0,2}, {0,3}, {1,2}, {1,3}};
    for (auto& pr : pairs) {
        int a = pr[0], b = pr[1];
        for (int i = b_start[a]; i < b_start[a] + b_len[a]; ++i)
            for (int j = b_start[b]; j < b_start[b] + b_len[b]; ++j)
                Gnew[i][j] = Gnew[j][i] = 3;
    }
    ifstream in("/tmp/gnew_stage48_sol.txt");
    for (int c = 0; c < N; ++c)
        for (int b = 0; b < 8; ++b)
            in >> col_sums[c][b];
}

struct Replica {
    int A[N][N];
    int G[N][N];
    long long E;
    double beta;
    mt19937_64 rng;

    void init(uint64_t seed, double b_val) {
        rng.seed(seed);
        beta = b_val;
        for (int c = 0; c < N; ++c) {
            for (int b = 0; b < 8; ++b) {
                int st = b_start[b], len = b_len[b];
                int n_pos = (len + col_sums[c][b]) / 2;
                vector<int> vals(len, -1);
                for (int k = 0; k < n_pos; ++k) vals[k] = 1;
                shuffle(vals.begin(), vals.end(), rng);
                for (int k = 0; k < len; ++k) A[st + k][c] = vals[k];
            }
        }
        recompute();
    }

    void recompute() {
        E = 0;
        for (int i = 0; i < N; ++i) {
            G[i][i] = N;
            for (int j = i + 1; j < N; ++j) {
                int s = 0;
                for (int c = 0; c < N; ++c) s += A[i][c] * A[j][c];
                G[i][j] = G[j][i] = s;
                long long d = s - Gnew[i][j];
                E += d * d;
            }
        }
    }

    // Exact 2-bit swap in column c: flip r1 (A[r1][c]=+1) and r2 (A[r2][c]=-1)
    inline long long delta_col_swap(int c, int r1, int r2) const {
        // Flipping r1 (+1 -> -1) and r2 (-1 -> +1):
        // Note G[r1][r2] does NOT change! (both flip, product stays -1)
        // For i != r1, r2:
        //   G[r1][i] changes by -2 * A[i][c]
        //   G[r2][i] changes by +2 * A[i][c]
        long long dE = 0;
        const int* Gr1 = G[r1];
        const int* Gr2 = G[r2];
        const int* Gn1 = Gnew[r1];
        const int* Gn2 = Gnew[r2];
        for (int i = 0; i < N; ++i) {
            if (i == r1 || i == r2) continue;
            int aic = A[i][c];
            int del1 = -2 * aic;
            int del2 =  2 * aic;
            dE += 4 + 2 * del1 * (Gr1[i] - Gn1[i]);
            dE += 4 + 2 * del2 * (Gr2[i] - Gn2[i]);
        }
        return dE;
    }

    inline void apply_col_swap(int c, int r1, int r2, long long dE) {
        A[r1][c] = -1;
        A[r2][c] =  1;
        for (int i = 0; i < N; ++i) {
            if (i == r1 || i == r2) continue;
            int del1 = -2 * A[i][c];
            int del2 = -del1;
            G[r1][i] += del1; G[i][r1] += del1;
            G[r2][i] += del2; G[i][r2] += del2;
        }
        E += dE;
    }
};

int main(int argc, char** argv) {
    double max_sec = (argc > 1) ? atof(argv[1]) : 30.0;
    int n_threads = (argc > 2) ? atoi(argv[2]) : 2;
    init_Gnew();

    // Precompute movable (c, b) pairs where |col_sums[c][b]| < b_len[b]
    vector<pair<int,int>> movables;
    for (int c = 0; c < N; ++c)
        for (int b = 0; b < 8; ++b)
            if (abs(col_sums[c][b]) < b_len[b])
                movables.push_back({c, b});
    cout << "G_new (43.345425) 2-bit-swap PT-SA: " << movables.size() << " movable (col, clique) pairs." << endl;

    atomic<long long> global_best_E(1e18);
    auto t0 = chrono::steady_clock::now();

    auto worker = [&](int tid) {
        const int R = 16;
        vector<Replica> reps(R);
        double T_min = 0.6, T_max = 30.0;
        for (int r = 0; r < R; ++r) {
            double T = T_min * pow(T_max / T_min, (double)r / (R - 1));
            reps[r].init(555557ULL * (tid + 1) + 9973ULL * r, 1.0 / T);
        }
        mt19937_64 swap_rng(271828ULL * (tid + 1));
        uniform_real_distribution<double> u01(0.0, 1.0);

        long long local_best = 1e18;
        int local_best_A[N][N];
        long long total_moves = 0;
        int n_mov = movables.size();

        while (true) {
            double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            if (elapsed >= max_sec) break;

            for (int r = 0; r < R; ++r) {
                auto& rep = reps[r];
                for (int step = 0; step < 3000; ++step) {
                    auto [c, b] = movables[rep.rng() % n_mov];
                    int st = b_start[b], len = b_len[b];
                    // Pick random r1 with +1 and r2 with -1
                    int r1 = st + (rep.rng() % len);
                    int r2 = st + (rep.rng() % len);
                    if (rep.A[r1][c] == rep.A[r2][c]) continue;
                    if (rep.A[r1][c] == -1) swap(r1, r2);
                    long long dE = rep.delta_col_swap(c, r1, r2);
                    if (dE <= 0 || u01(rep.rng) < exp(-rep.beta * dE)) {
                        rep.apply_col_swap(c, r1, r2, dE);
                        if (rep.E < local_best) {
                            local_best = rep.E;
                            for (int i = 0; i < N; ++i)
                                for (int j = 0; j < N; ++j)
                                    local_best_A[i][j] = rep.A[i][j];
                            if (local_best == 0) break;
                        }
                    }
                }
                total_moves += 3000;
            }
            for (int r = 0; r < R - 1; ++r) {
                double d_acc = (reps[r].beta - reps[r + 1].beta) * (reps[r + 1].E - reps[r].E);
                if (d_acc >= 0 || u01(swap_rng) < exp(d_acc)) {
                    swap(reps[r].beta, reps[r + 1].beta);
                }
            }
            if (local_best == 0) break;
        }
        long long prev = global_best_E.load();
        while (local_best < prev && !global_best_E.compare_exchange_weak(prev, local_best)) {}
        ofstream out("/tmp/gnew_best_" + to_string(tid) + ".txt");
        out << local_best << "\n";
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                out << (local_best_A[i][j] > 0 ? 1 : -1) << (j + 1 == N ? '\n' : ' ');
        cout << "Thread " << tid << ": best E = " << local_best
             << " (RMS err/pair = " << fixed << setprecision(3) << sqrt((double)local_best / (N*(N-1)/2))
             << "), moves = " << total_moves << endl;
    };

    vector<thread> threads;
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();
    cout << "Global best E = " << global_best_E.load() << endl;
    return 0;
}
