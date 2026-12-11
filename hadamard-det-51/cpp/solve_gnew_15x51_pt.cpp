#include <bits/stdc++.h>
using namespace std;

// Parallel Tempering 3-coloring swap SA for G_new 15x51 (A+B+C+D+K3) under Stage-4.9 profiles!
// 8 replicas with geometric temperatures T in [0.5, 40.0], replica exchange every 2000 steps.
// Prints exact residual matrix (G - T) at bestE to diagnose the 15x51 coupling wall!
struct Replica {
    int A[15][51];
    int color[4][51];
    int G[15][15];
    long long E;
};

int main(int argc, char** argv) {
    string in_path = (argc > 1) ? argv[1] : "/tmp/gnew_s49_0.txt";
    int steps = (argc > 2) ? atoi(argv[2]) : 12000000;
    int seed = (argc > 3) ? atoi(argv[3]) : 1;

    ifstream ifs(in_path);
    int prof[51][8], k3g[51];
    for (int c = 0; c < 51; c++) {
        for (int b = 0; b < 8; b++) ifs >> prof[c][b];
        ifs >> k3g[c];
    }

    int Tmat[15][15];
    for (int i = 0; i < 15; i++)
        for (int j = 0; j < 15; j++) {
            if (i == j) Tmat[i][j] = 51;
            else {
                int bi = i / 3, bj = j / 3;
                if (bi == bj) Tmat[i][j] = 3;
                else if (bi < 4 && bj < 4 && ((bi < 2 && bj >= 2) || (bi >= 2 && bj < 2))) Tmat[i][j] = 3;
                else Tmat[i][j] = -1;
            }
        }

    vector<int> flex[4];
    for (int b = 0; b < 4; b++)
        for (int c = 0; c < 51; c++)
            if (abs(prof[c][b]) == 1) flex[b].push_back(c);

    const int NR = 8;
    double temps[NR];
    for (int r = 0; r < NR; r++)
        temps[r] = 0.6 * pow(50.0 / 0.6, (double)r / (NR - 1));

    mt19937_64 rng(seed * 1000003ULL + 17);
    uniform_real_distribution<double> u01(0.0, 1.0);

    vector<Replica> reps(NR);
    long long global_bestE = 1e18;
    Replica best_rep;

    for (int r = 0; r < NR; r++) {
        auto& R = reps[r];
        for (int c = 0; c < 51; c++) {
            for (int k = 0; k < 3; k++) R.A[12 + k][c] = 1;
            if (k3g[c] > 0) R.A[12 + k3g[c] - 1][c] = -1;
        }
        for (int b = 0; b < 4; b++) {
            for (int c = 0; c < 51; c++) {
                int s = prof[c][b];
                if (s == 3) for (int k = 0; k < 3; k++) R.A[3*b+k][c] = 1;
                else if (s == -3) for (int k = 0; k < 3; k++) R.A[3*b+k][c] = -1;
            }
            vector<int> cs(36);
            for (int i = 0; i < 36; i++) cs[i] = i % 3;
            shuffle(cs.begin(), cs.end(), rng);
            for (int i = 0; i < 36; i++) {
                int c = flex[b][i], col = cs[i];
                R.color[b][c] = col;
                int maj = (prof[c][b] == 1) ? 1 : -1;
                for (int k = 0; k < 3; k++) R.A[3*b+k][c] = (k == col) ? -maj : maj;
            }
        }
        R.E = 0;
        for (int i = 0; i < 15; i++)
            for (int j = 0; j < 15; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.A[i][c] * R.A[j][c];
                R.G[i][j] = s;
                if (i < j) { long long d = s - Tmat[i][j]; R.E += 2 * d * d; }
            }
        if (R.E < global_bestE) { global_bestE = R.E; best_rep = R; }
    }

    int per_rep = steps / NR;
    for (int st = 0; st < per_rep; st++) {
        if (global_bestE == 0) break;
        for (int r = 0; r < NR; r++) {
            auto& R = reps[r];
            int b = rng() % 4;
            int i1 = rng() % 36, i2 = rng() % 35;
            if (i2 >= i1) i2++;
            int c1 = flex[b][i1], c2 = flex[b][i2];
            int k1 = R.color[b][c1], k2 = R.color[b][c2];
            if (k1 == k2) continue;
            int r1 = 3*b + k1, r2 = 3*b + k2;
            int d1_c1 = -2 * R.A[r1][c1], d1_c2 = -2 * R.A[r1][c2];
            int d2_c1 = -2 * R.A[r2][c1], d2_c2 = -2 * R.A[r2][c2];
            long long dE = 0;
            for (int j = 0; j < 15; j++) {
                if (j / 3 == b) continue;
                int delta1 = d1_c1 * R.A[j][c1] + d1_c2 * R.A[j][c2];
                int delta2 = d2_c1 * R.A[j][c1] + d2_c2 * R.A[j][c2];
                if (delta1) {
                    int o = R.G[r1][j] - Tmat[r1][j], n = o + delta1;
                    dE += 2LL * (1LL * n * n - 1LL * o * o);
                }
                if (delta2) {
                    int o = R.G[r2][j] - Tmat[r2][j], n = o + delta2;
                    dE += 2LL * (1LL * n * n - 1LL * o * o);
                }
            }
            if (dE <= 0 || u01(rng) < exp(-dE / temps[r])) {
                R.A[r1][c1] = -R.A[r1][c1]; R.A[r1][c2] = -R.A[r1][c2];
                R.A[r2][c1] = -R.A[r2][c1]; R.A[r2][c2] = -R.A[r2][c2];
                R.color[b][c1] = k2; R.color[b][c2] = k1;
                for (int j = 0; j < 15; j++) {
                    if (j / 3 == b) continue;
                    int delta1 = d1_c1 * R.A[j][c1] + d1_c2 * R.A[j][c2];
                    int delta2 = d2_c1 * R.A[j][c1] + d2_c2 * R.A[j][c2];
                    if (delta1) { R.G[r1][j] += delta1; R.G[j][r1] = R.G[r1][j]; }
                    if (delta2) { R.G[r2][j] += delta2; R.G[j][r2] = R.G[r2][j]; }
                }
                R.E += dE;
                if (R.E < global_bestE) {
                    global_bestE = R.E;
                    best_rep = R;
                }
            }
        }
        if ((st & 1023) == 1023) {
            for (int r = 0; r < NR - 1; r++) {
                double beta_diff = (1.0 / temps[r]) - (1.0 / temps[r + 1]);
                double acc = beta_diff * (reps[r].E - reps[r + 1].E);
                if (acc >= 0.0 || u01(rng) < exp(acc)) {
                    swap(reps[r], reps[r + 1]);
                }
            }
        }
    }
    // Count residual errors by block-pair
    int n_err_pairs = 0;
    map<pair<int,int>, int> blk_err;
    for (int i = 0; i < 15; i++)
        for (int j = i + 1; j < 15; j++) {
            int d = best_rep.G[i][j] - Tmat[i][j];
            if (d != 0) {
                n_err_pairs++;
                blk_err[{i/3, j/3}]++;
            }
        }
    cout << in_path << " | bestE=" << global_bestE << " (err_pairs=" << n_err_pairs << ") blk_errs:";
    for (auto& kv : blk_err) cout << " (" << kv.first.first << "," << kv.first.second << "):" << kv.second;
    cout << endl;
    return 0;
}
