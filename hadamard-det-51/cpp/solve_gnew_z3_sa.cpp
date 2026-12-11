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

const int M = 17; // 17 orbits of size 3 => 51
int T[M][M][3];

void init_target() {
    bool p3[5][5] = {{false}};
    p3[0][2] = p3[2][0] = true;
    p3[0][3] = p3[3][0] = true;
    p3[1][2] = p3[2][1] = true;
    p3[1][3] = p3[3][1] = true;

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < M; ++j) {
            for (int d = 0; d < 3; ++d) {
                if (i == j) {
                    if (d == 0) T[i][j][d] = 51;
                    else T[i][j][d] = (i < 5) ? 3 : -1;
                } else if (i < 5 && j < 5) {
                    T[i][j][d] = p3[i][j] ? 3 : -1;
                } else if (i >= 5 && j >= 5) {
                    T[i][j][d] = (d == 0) ? 3 : -1;
                } else {
                    T[i][j][d] = -1;
                }
            }
        }
    }
}

struct Replica {
    int A[M][M][3]; // +/- 1
    int H[M][M][3]; // H[i][j][d] = sum_{c,t} A[i][c][t] * A[j][c][(t+d)%3]
    long long E;
    double beta;
    mt19937_64 rng;

    void init(uint64_t seed, double b) {
        rng.seed(seed);
        beta = b;
        for (int i = 0; i < M; ++i)
            for (int c = 0; c < M; ++c)
                for (int t = 0; t < 3; ++t)
                    A[i][c][t] = (rng() & 1) ? 1 : -1;
        recompute();
    }

    void recompute() {
        E = 0;
        for (int i = 0; i < M; ++i) {
            for (int j = i; j < M; ++j) {
                for (int d = 0; d < 3; ++d) {
                    int s = 0;
                    for (int c = 0; c < M; ++c)
                        for (int t = 0; t < 3; ++t)
                            s += A[i][c][t] * A[j][c][(t + d) % 3];
                    H[i][j][d] = s;
                    H[j][i][(3 - d) % 3] = s;
                }
            }
        }
        // Energy: count each distinct off-diagonal pair once
        // For i == j: d=1 (d=2 is identical!) -> weight 1 (or 2 to match full 51x51? Let's weight by multiplicity in 51x51 / 3:
        // In 51x51: (i,i,1) appears 3 times (same as (i,i,2)), so weight 1; (i<j, d) appears 3 times, weight 1!)
        for (int i = 0; i < M; ++i) {
            long long d1 = H[i][i][1] - T[i][i][1];
            E += d1 * d1;
            for (int j = i + 1; j < M; ++j) {
                for (int d = 0; d < 3; ++d) {
                    long long dd = H[i][j][d] - T[i][j][d];
                    E += dd * dd;
                }
            }
        }
    }

    inline long long delta_flip(int r, int c, int t) const {
        int a = A[r][c][t];
        long long dE = 0;
        // Self-pair (r, r, d=1): A[r][c][t] pairs with A[r][c][(t+1)%3] and A[r][c][(t+2)%3]
        {
            int del = -2 * a * (A[r][c][(t + 1) % 3] + A[r][c][(t + 2) % 3]);
            if (del != 0) {
                int diff = H[r][r][1] - T[r][r][1];
                dE += (long long)del * (del + 2 * diff);
            }
        }
        // Cross-pairs (r, j, d) for j != r
        for (int j = 0; j < M; ++j) {
            if (j == r) continue;
            for (int d = 0; d < 3; ++d) {
                int del = -2 * a * A[j][c][(t + d) % 3]; // +/- 2
                int diff = H[r][j][d] - T[r][j][d];
                dE += 4 + 2 * del * diff;
            }
        }
        return dE;
    }

    inline void apply_flip(int r, int c, int t, long long dE) {
        int a = A[r][c][t];
        A[r][c][t] = -a;
        int del_self = -2 * a * (A[r][c][(t + 1) % 3] + A[r][c][(t + 2) % 3]);
        H[r][r][1] += del_self;
        H[r][r][2] += del_self;
        for (int j = 0; j < M; ++j) {
            if (j == r) continue;
            for (int d = 0; d < 3; ++d) {
                int del = -2 * a * A[j][c][(t + d) % 3];
                H[r][j][d] += del;
                H[j][r][(3 - d) % 3] += del;
            }
        }
        E += dE;
    }
};

int main(int argc, char** argv) {
    double max_sec = (argc > 1) ? atof(argv[1]) : 35.0;
    int n_threads = (argc > 2) ? atoi(argv[2]) : 2;
    init_target();

    atomic<long long> global_best_E(1e18);
    auto t0 = chrono::steady_clock::now();

    auto worker = [&](int tid) {
        const int R = 16;
        vector<Replica> reps(R);
        double T_min = 0.4, T_max = 35.0;
        for (int r = 0; r < R; ++r) {
            double Temp = T_min * pow(T_max / T_min, (double)r / (R - 1));
            reps[r].init(1234567ULL * (tid + 1) + 7919ULL * r, 1.0 / Temp);
        }
        mt19937_64 swap_rng(9876543ULL * (tid + 1));
        uniform_real_distribution<double> u01(0.0, 1.0);

        long long local_best = 1e18;
        int local_best_A[M][M][3];
        long long total_steps = 0;

        while (true) {
            double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            if (elapsed >= max_sec) break;

            for (int r = 0; r < R; ++r) {
                auto& rep = reps[r];
                for (int step = 0; step < 4000; ++step) {
                    int row = rep.rng() % M;
                    int col = rep.rng() % M;
                    int t   = rep.rng() % 3;
                    long long dE = rep.delta_flip(row, col, t);
                    if (dE <= 0 || u01(rep.rng) < exp(-rep.beta * dE)) {
                        rep.apply_flip(row, col, t, dE);
                        if (rep.E < local_best) {
                            local_best = rep.E;
                            for (int i = 0; i < M; ++i)
                                for (int j = 0; j < M; ++j)
                                    for (int k = 0; k < 3; ++k)
                                        local_best_A[i][j][k] = rep.A[i][j][k];
                            if (local_best == 0) break;
                        }
                    }
                }
                total_steps += 4000;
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
        ofstream out("/tmp/gnew_z3_best_" + to_string(tid) + ".txt");
        out << local_best << "\n";
        // Expand to 51x51 and save!
        for (int i = 0; i < M; ++i) {
            for (int ti = 0; ti < 3; ++ti) {
                for (int j = 0; j < M; ++j) {
                    for (int tj = 0; tj < 3; ++tj) {
                        int val = local_best_A[i][j][(tj - ti + 3) % 3];
                        out << val << ((j == M - 1 && tj == 2) ? '\n' : ' ');
                    }
                }
            }
        }
        cout << "Thread " << tid << ": best E_z3 = " << local_best
             << " (full 51x51 E = " << 3 * local_best
             << ", RMS/pair = " << fixed << setprecision(3) << sqrt((double)(3 * local_best) / (51*50/2))
             << "), steps = " << total_steps << endl;
    };

    vector<thread> threads;
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();
    cout << "Global best E_z3 = " << global_best_E.load() << " (full E = " << 3 * global_best_E.load() << ")" << endl;
    return 0;
}
