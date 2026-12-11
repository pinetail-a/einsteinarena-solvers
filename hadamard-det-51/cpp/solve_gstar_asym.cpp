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
int Gstar[N][N];

void init_Gstar() {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            Gstar[i][j] = (i == j) ? 51 : -1;
    int S_arr[7] = {2, 3, 4, 6, 8, 9, 10};
    bool inS[12] = {false};
    for (int x : S_arr) inS[x] = true;
    for (int b = 0; b < 3; ++b) {
        int off = b * 12;
        for (int i = 0; i < 12; ++i)
            for (int j = 0; j < 12; ++j)
                if (i != j && inS[(j - i + 12) % 12])
                    Gstar[off + i][off + j] = 3;
    }
    // K_6 (36..41), K_6 (42..47), K_3 (48..50)
    int starts[3] = {36, 42, 48};
    int sizes[3]  = {6, 6, 3};
    for (int k = 0; k < 3; ++k)
        for (int i = starts[k]; i < starts[k] + sizes[k]; ++i)
            for (int j = starts[k]; j < starts[k] + sizes[k]; ++j)
                if (i != j) Gstar[i][j] = 3;
}

struct Replica {
    int A[N][N];
    int G[N][N];
    long long E;
    double beta;
    mt19937_64 rng;

    void init(uint64_t seed, double b) {
        rng.seed(seed);
        beta = b;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                A[i][j] = (rng() & 1) ? 1 : -1;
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
                long long d = s - Gstar[i][j];
                E += d * d;
            }
        }
    }

    inline long long delta_flip(int r, int c) const {
        int arc = A[r][c];
        long long dE = 0;
        const int* Gr = G[r];
        const int* Gsr = Gstar[r];
        for (int i = 0; i < N; ++i) {
            if (i == r) continue;
            int diff = Gr[i] - Gsr[i];
            int del = -2 * arc * A[i][c]; // +/- 2
            dE += 4 + 2 * del * diff;
        }
        return dE;
    }

    inline void apply_flip(int r, int c, long long dE) {
        int arc = A[r][c];
        A[r][c] = -arc;
        for (int i = 0; i < N; ++i) {
            if (i == r) continue;
            int del = -2 * arc * A[i][c];
            G[r][i] += del;
            G[i][r] += del;
        }
        E += dE;
    }

    // 2-bit swap in same row (preserves row sum, useful at low T)
    inline long long delta_row_swap(int r, int c1, int c2) const {
        // Assumes A[r][c1] != A[r][c2]
        int a1 = A[r][c1];
        long long dE = 0;
        const int* Gr = G[r];
        const int* Gsr = Gstar[r];
        for (int i = 0; i < N; ++i) {
            if (i == r) continue;
            int del = -2 * a1 * (A[i][c1] - A[i][c2]); // in {-4, 0, +4}
            if (del != 0) {
                int diff = Gr[i] - Gsr[i];
                dE += del * (del + 2 * diff);
            }
        }
        return dE;
    }

    inline void apply_row_swap(int r, int c1, int c2, long long dE) {
        int a1 = A[r][c1];
        A[r][c1] = -a1;
        A[r][c2] = a1;
        for (int i = 0; i < N; ++i) {
            if (i == r) continue;
            int del = -2 * a1 * (A[i][c1] - A[i][c2]);
            if (del != 0) {
                G[r][i] += del;
                G[i][r] += del;
            }
        }
        E += dE;
    }
};

int main(int argc, char** argv) {
    double max_sec = (argc > 1) ? atof(argv[1]) : 25.0;
    int n_threads = (argc > 2) ? atoi(argv[2]) : 2;
    init_Gstar();

    atomic<long long> global_best_E(1e18);
    int best_A[N][N];
    auto t0 = chrono::steady_clock::now();

    auto worker = [&](int tid) {
        const int R = 12;
        vector<Replica> reps(R);
        // Geometric temperature ladder: T from 1.2 to 45.0
        double T_min = 1.0, T_max = 40.0;
        for (int r = 0; r < R; ++r) {
            double T = T_min * pow(T_max / T_min, (double)r / (R - 1));
            reps[r].init(1000003ULL * (tid + 1) + 7919ULL * r, 1.0 / T);
        }
        mt19937_64 swap_rng(999983ULL * (tid + 1));
        uniform_real_distribution<double> u01(0.0, 1.0);

        long long local_best = 1e18;
        int local_best_A[N][N];
        long long total_steps = 0;

        while (true) {
            double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            if (elapsed >= max_sec) break;

            for (int r = 0; r < R; ++r) {
                auto& rep = reps[r];
                for (int step = 0; step < 3000; ++step) {
                    int row = rep.rng() % N;
                    if ((step & 3) != 3) {
                        int col = rep.rng() % N;
                        long long dE = rep.delta_flip(row, col);
                        if (dE <= 0 || u01(rep.rng) < exp(-rep.beta * dE)) {
                            rep.apply_flip(row, col, dE);
                            if (rep.E < local_best) {
                                local_best = rep.E;
                                for (int i = 0; i < N; ++i)
                                    for (int j = 0; j < N; ++j)
                                        local_best_A[i][j] = rep.A[i][j];
                                if (local_best == 0) break;
                            }
                        }
                    } else {
                        int c1 = rep.rng() % N;
                        int c2 = rep.rng() % N;
                        if (c1 != c2 && rep.A[row][c1] != rep.A[row][c2]) {
                            long long dE = rep.delta_row_swap(row, c1, c2);
                            if (dE <= 0 || u01(rep.rng) < exp(-rep.beta * dE)) {
                                rep.apply_row_swap(row, c1, c2, dE);
                                if (rep.E < local_best) {
                                    local_best = rep.E;
                                    for (int i = 0; i < N; ++i)
                                        for (int j = 0; j < N; ++j)
                                            local_best_A[i][j] = rep.A[i][j];
                                    if (local_best == 0) break;
                                }
                            }
                        }
                    }
                }
                total_steps += 3000;
            }
            // Parallel tempering swaps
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
        if (local_best == global_best_E.load()) {
            ofstream out("/tmp/gstar_asym_best_" + to_string(tid) + ".txt");
            out << local_best << "\n";
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) out << (local_best_A[i][j] > 0 ? 1 : -1) << (j + 1 == N ? '\n' : ' ');
            }
        }
        cout << "Thread " << tid << ": best E = " << local_best
             << " (RMS err/pair = " << fixed << setprecision(3) << sqrt((double)local_best / (N*(N-1)/2))
             << "), steps = " << total_steps << endl;
    };

    vector<thread> threads;
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();
    cout << "Global best E = " << global_best_E.load() << endl;
    return 0;
}
