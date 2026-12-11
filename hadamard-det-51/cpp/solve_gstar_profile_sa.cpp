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
vector<vector<int>> m12_pools; // mask -> 12-bit int
vector<vector<int>> k6_pools;  // index (s+6)/2 -> list of 6-bit masks
vector<vector<int>> k3_pools;  // index (s+3)/2 -> list of 3-bit masks
int sol_prof[N][6];            // [c][0..2]=m12_idx, [3]=sa, [4]=sb, [5]=sc

const int b_start[6] = {0, 12, 24, 36, 42, 48};
const int b_len[6]   = {12, 12, 12, 6, 6, 3};

void init_Gstar_and_pools() {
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
    int starts[3] = {36, 42, 48};
    int sizes[3]  = {6, 6, 3};
    for (int k = 0; k < 3; ++k)
        for (int i = starts[k]; i < starts[k] + sizes[k]; ++i)
            for (int j = starts[k]; j < starts[k] + sizes[k]; ++j)
                if (i != j) Gstar[i][j] = 3;

    k6_pools.resize(7);
    for (int m = 0; m < 64; ++m) {
        int pc = __builtin_popcount(m);
        k6_pools[pc].push_back(m);
    }
    k3_pools.resize(4);
    for (int m = 0; m < 8; ++m) {
        int pc = __builtin_popcount(m);
        k3_pools[pc].push_back(m);
    }

    ifstream in("/tmp/gstar_m12_masks.txt");
    int n_keys;
    in >> n_keys;
    m12_pools.resize(n_keys);
    for (int i = 0; i < n_keys; ++i) {
        int cnt;
        in >> cnt;
        m12_pools[i].resize(cnt);
        for (int j = 0; j < cnt; ++j) in >> m12_pools[i][j];
    }
    for (int c = 0; c < N; ++c)
        for (int b = 0; b < 6; ++b)
            in >> sol_prof[c][b];
}

inline const vector<int>& get_pool(int c, int b) {
    if (b < 3) return m12_pools[sol_prof[c][b]];
    if (b < 5) return k6_pools[(sol_prof[c][b] + 6) / 2];
    return k3_pools[(sol_prof[c][5] + 3) / 2];
}

struct Replica {
    int A[N][N];
    int G[N][N];
    int cur_mask[N][6];
    long long E;
    double beta;
    mt19937_64 rng;

    void set_block(int c, int b, int mask) {
        cur_mask[c][b] = mask;
        int st = b_start[b], len = b_len[b];
        for (int k = 0; k < len; ++k)
            A[st + k][c] = ((mask >> k) & 1) ? 1 : -1;
    }

    void init(uint64_t seed, double b_val) {
        rng.seed(seed);
        beta = b_val;
        for (int c = 0; c < N; ++c) {
            for (int b = 0; b < 6; ++b) {
                const auto& pool = get_pool(c, b);
                int mask = pool[rng() % pool.size()];
                set_block(c, b, mask);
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
                long long d = s - Gstar[i][j];
                E += d * d;
            }
        }
    }

    inline long long flip_one(int r, int c) {
        int arc = A[r][c];
        long long dE = 0;
        int* Gr = G[r];
        const int* Gsr = Gstar[r];
        A[r][c] = -arc;
        for (int i = 0; i < N; ++i) {
            if (i == r) continue;
            int diff = Gr[i] - Gsr[i];
            int del = -2 * arc * A[i][c];
            dE += 4 + 2 * del * diff;
            Gr[i] += del;
            G[i][r] += del;
        }
        E += dE;
        return dE;
    }

    // Try replacing block b of column c with new_mask; returns true if accepted
    inline bool try_block_move(int c, int b, int new_mask, uniform_real_distribution<double>& u01) {
        int old_mask = cur_mask[c][b];
        int diff_mask = old_mask ^ new_mask;
        if (diff_mask == 0) return false;
        int st = b_start[b], len = b_len[b];
        int flipped[12];
        int nf = 0;
        long long dE = 0;
        for (int k = 0; k < len; ++k) {
            if ((diff_mask >> k) & 1) {
                flipped[nf++] = st + k;
                dE += flip_one(st + k, c);
            }
        }
        if (dE <= 0 || u01(rng) < exp(-beta * dE)) {
            cur_mask[c][b] = new_mask;
            return true;
        } else {
            // Undo flips
            for (int i = nf - 1; i >= 0; --i) flip_one(flipped[i], c);
            return false;
        }
    }
};

int main(int argc, char** argv) {
    double max_sec = (argc > 1) ? atof(argv[1]) : 35.0;
    int n_threads = (argc > 2) ? atoi(argv[2]) : 2;
    init_Gstar_and_pools();

    // Build list of movable (c, b) pairs (pool size > 1)
    vector<pair<int,int>> movables;
    for (int c = 0; c < N; ++c)
        for (int b = 0; b < 6; ++b)
            if (get_pool(c, b).size() > 1)
                movables.push_back({c, b});
    cout << "Profile-constrained G* PT-SA: " << movables.size() << " movable (col, block) pairs." << endl;

    atomic<long long> global_best_E(1e18);
    auto t0 = chrono::steady_clock::now();

    auto worker = [&](int tid) {
        const int R = 16;
        vector<Replica> reps(R);
        double T_min = 0.8, T_max = 60.0;
        for (int r = 0; r < R; ++r) {
            double T = T_min * pow(T_max / T_min, (double)r / (R - 1));
            reps[r].init(777777ULL * (tid + 1) + 12347ULL * r, 1.0 / T);
        }
        mt19937_64 swap_rng(314159ULL * (tid + 1));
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
                for (int step = 0; step < 1500; ++step) {
                    auto [c, b] = movables[rep.rng() % n_mov];
                    const auto& pool = get_pool(c, b);
                    int nm = pool[rep.rng() % pool.size()];
                    if (rep.try_block_move(c, b, nm, u01)) {
                        if (rep.E < local_best) {
                            local_best = rep.E;
                            for (int i = 0; i < N; ++i)
                                for (int j = 0; j < N; ++j)
                                    local_best_A[i][j] = rep.A[i][j];
                            if (local_best == 0) break;
                        }
                    }
                }
                total_moves += 1500;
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
        ofstream out("/tmp/gstar_prof_best_" + to_string(tid) + ".txt");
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
