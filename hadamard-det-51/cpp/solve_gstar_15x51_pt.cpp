#include <bits/stdc++.h>
using namespace std;

// Unconstrained 15x51 PT-SA for G* bottom core: K6^(1) + K6^(2) + K3
// K3 (rows 12..14) is fixed to its unique canonical form (15 cols (+++), 12 (-++), 12 (+-+), 12 (++-)).
// Rows 0..11 (K6^(1) and K6^(2)) are completely free in {-1,+1}^51.
// Target Gram: intra-K6 = +3, cross K6^(1)-K6^(2) = -1, K6-K3 = -1.
struct Rep {
    int A[15][51];
    int G[15][15];
    long long E;
};

int main(int argc, char** argv) {
    int steps = (argc > 1) ? atoi(argv[1]) : 40000000;
    int seed = (argc > 2) ? atoi(argv[2]) : 1;
    string out_path = (argc > 3) ? argv[3] : "/tmp/gstar_15x51_exact.txt";

    int Tmat[15][15];
    for (int i = 0; i < 15; i++)
        for (int j = 0; j < 15; j++) {
            if (i == j) Tmat[i][j] = 51;
            else if ((i < 6 && j < 6) || (i >= 6 && i < 12 && j >= 6 && j < 12) || (i >= 12 && j >= 12))
                Tmat[i][j] = 3;
            else
                Tmat[i][j] = -1;
        }

    const int NR = 8;
    double temps[NR];
    for (int r = 0; r < NR; r++)
        temps[r] = 4.0 * pow(160.0 / 4.0, (double)r / (NR - 1));

    mt19937_64 rng(seed * 1000003ULL + 19);
    uniform_real_distribution<double> u01(0.0, 1.0);

    vector<Rep> reps(NR);
    long long bestE = 1e18;
    Rep best_rep;

    for (int r = 0; r < NR; r++) {
        auto& R = reps[r];
        for (int c = 0; c < 51; c++) {
            for (int k = 0; k < 3; k++) R.A[12 + k][c] = 1;
            if (c >= 15 && c < 27) R.A[12][c] = -1;
            else if (c >= 27 && c < 39) R.A[13][c] = -1;
            else if (c >= 39) R.A[14][c] = -1;
        }
        for (int i = 0; i < 12; i++)
            for (int c = 0; c < 51; c++)
                R.A[i][c] = (rng() & 1) ? 1 : -1;
        R.E = 0;
        for (int i = 0; i < 15; i++)
            for (int j = 0; j < 15; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.A[i][c] * R.A[j][c];
                R.G[i][j] = s;
                if (i < j) { long long d = s - Tmat[i][j]; R.E += d * d; }
            }
        if (R.E < bestE) { bestE = R.E; best_rep = R; }
    }

    int per_rep = steps / NR;
    for (int st = 0; st < per_rep; st++) {
        if (bestE == 0) break;
        for (int r = 0; r < NR; r++) {
            auto& R = reps[r];
            int row = rng() % 12;
            int col = rng() % 51;
            int dv = -2 * R.A[row][col];
            long long dE = 0;
            for (int j = 0; j < 15; j++) {
                if (j == row) continue;
                int delta = dv * R.A[j][col];
                int o = R.G[row][j] - Tmat[row][j];
                int n = o + delta;
                dE += 1LL * n * n - 1LL * o * o;
            }
            if (dE <= 0 || u01(rng) < exp(-dE / temps[r])) {
                R.A[row][col] = -R.A[row][col];
                for (int j = 0; j < 15; j++) {
                    if (j == row) continue;
                    int delta = dv * R.A[j][col];
                    R.G[row][j] += delta;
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
    cout << "G* 15x51 (K6+K6+K3) seed=" << seed << " | bestE=" << bestE << endl;
    if (bestE == 0) {
        ofstream ofs(out_path);
        for (int i = 0; i < 15; i++) {
            for (int c = 0; c < 51; c++) ofs << (c ? " " : "") << best_rep.A[i][c];
            ofs << "\n";
        }
    }
    return 0;
}
