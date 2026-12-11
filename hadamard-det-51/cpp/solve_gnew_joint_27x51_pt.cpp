#include <bits/stdc++.h>
using namespace std;

// Route B: Joint Unconstrained 27x51 (M_12^{deg=8} + K_12 + fixed unique K_3) PT-SA!
// K_3 (rows 24, 25, 26) is fixed to its UNIQUE form (15 cols [+,+,+], 12/12/12 cols [-,+,+]/[+,-,+]/[+,+,-]).
// All 24 remaining rows (0..11 = M_12^{deg=8}, 12..23 = K_12) are COMPLETELY FREE (no fixed A_15, no fixed column sums!).
// 8-replica Parallel Tempering with optimal temperature ladder [4.0, 220.0]!
struct Rep {
    int A[27][51];
    int G[27][27];
    long long E;
};

int main(int argc, char** argv) {
    int steps = (argc > 1) ? atoi(argv[1]) : 120000000;
    int seed = (argc > 2) ? atoi(argv[2]) : 1;

    int Tmat[27][27];
    for (int i = 0; i < 27; i++)
        for (int j = 0; j < 27; j++) {
            if (i == j) Tmat[i][j] = 51;
            else if (i < 12 && j < 12) {
                int bi = i / 3, bj = j / 3;
                Tmat[i][j] = (bi == bj || (bi < 2 && bj >= 2) || (bi >= 2 && bj < 2)) ? 3 : -1;
            } else if (i >= 12 && i < 24 && j >= 12 && j < 24) {
                Tmat[i][j] = 3; // K_12
            } else if (i >= 24 && j >= 24) {
                Tmat[i][j] = 3; // K_3
            } else {
                Tmat[i][j] = -1;
            }
        }

    const int NR = 8;
    double temps[NR];
    for (int r = 0; r < NR; r++)
        temps[r] = 4.0 * pow(220.0 / 4.0, (double)r / (NR - 1));

    mt19937_64 rng(seed * 1000003ULL + 911);
    uniform_real_distribution<double> u01(0.0, 1.0);

    vector<Rep> reps(NR);
    long long bestE = 1e18;
    Rep best_rep;

    for (int r = 0; r < NR; r++) {
        auto& R = reps[r];
        // Set unique K_3 on rows 24, 25, 26
        for (int c = 0; c < 51; c++) {
            R.A[24][c] = (c >= 15 && c < 27) ? -1 : 1;
            R.A[25][c] = (c >= 27 && c < 39) ? -1 : 1;
            R.A[26][c] = (c >= 39 && c < 51) ? -1 : 1;
        }
        for (int i = 0; i < 24; i++)
            for (int c = 0; c < 51; c++)
                R.A[i][c] = (rng() & 1) ? 1 : -1;
        R.E = 0;
        for (int i = 0; i < 27; i++)
            for (int j = 0; j < 27; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.A[i][c] * R.A[j][c];
                R.G[i][j] = s;
                if (i < j) { long long d = s - Tmat[i][j]; R.E += 2 * d * d; }
            }
        if (R.E < bestE) { bestE = R.E; best_rep = R; }
    }

    int per_rep = steps / NR;
    for (int st = 0; st < per_rep; st++) {
        if (bestE == 0) break;
        for (int r = 0; r < NR; r++) {
            auto& R = reps[r];
            int row = rng() % 24, c = rng() % 51;
            int d = -2 * R.A[row][c];
            long long dE = 0;
            for (int j = 0; j < 27; j++) if (j != row) {
                int o = R.G[row][j] - Tmat[row][j];
                int n = o + d * R.A[j][c];
                dE += 2LL * (1LL*n*n - 1LL*o*o);
            }
            if (dE <= 0 || u01(rng) < exp(-dE / temps[r])) {
                R.A[row][c] = -R.A[row][c];
                for (int j = 0; j < 27; j++) if (j != row) {
                    R.G[row][j] += d * R.A[j][c];
                    R.G[j][row] = R.G[row][j];
                }
                R.E += dE;
                if (R.E < bestE) { bestE = R.E; best_rep = R; }
            }
        }
        if ((st & 1023) == 1023) {
            for (int r = 0; r < NR - 1; r++) {
                double acc = ((1.0 / temps[r]) - (1.0 / temps[r + 1])) * (reps[r].E - reps[r + 1].E);
                if (acc >= 0.0 || u01(rng) < exp(acc)) swap(reps[r], reps[r + 1]);
            }
        }
    }
    int err_m12 = 0, err_k12 = 0, err_cross = 0;
    for (int i = 0; i < 27; i++)
        for (int j = i + 1; j < 27; j++)
            if (best_rep.G[i][j] != Tmat[i][j]) {
                if (i < 12 && j < 12) err_m12++;
                else if (i >= 12 && i < 24 && j >= 12 && j < 24) err_k12++;
                else err_cross++;
            }
    double rms = sqrt((double)bestE / (2.0 * 351.0));
    cout << "Joint 27x51 (K3-fixed, 24 free rows, seed=" << seed << "): bestE=" << bestE
         << " (RMS=" << fixed << setprecision(3) << rms
         << ", errs m12=" << err_m12 << "/66, k12=" << err_k12 << "/66, cross=" << err_cross << "/216)" << endl;
    return 0;
}
