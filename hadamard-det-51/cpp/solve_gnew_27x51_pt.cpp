#include <bits/stdc++.h>
using namespace std;

// Parallel Tempering 2-swap SA extending the EXACT 15x51 G_new core (A+B+C+D+K3)
// to 27x51 by solving for one 12x51 K12 block (blk in {4, 5, 6}) with exact Stage-4.9 column sums!
struct Rep27 {
    int K[12][51];
    int Gkk[12][12];
    int Gka[12][15];
    long long E;
};

int main(int argc, char** argv) {
    int blk = (argc > 1) ? atoi(argv[1]) : 4;
    int steps = (argc > 2) ? atoi(argv[2]) : 24000000;
    int seed = (argc > 3) ? atoi(argv[3]) : 1;

    int prof[51][8], k3g[51];
    {
        ifstream ifs("/tmp/gnew_s49_3.txt");
        for (int c = 0; c < 51; c++) {
            for (int b = 0; b < 8; b++) ifs >> prof[c][b];
            ifs >> k3g[c];
        }
    }
    int A15[15][51];
    {
        ifstream ifs("/tmp/gnew_15x51_exact.txt");
        for (int i = 0; i < 15; i++)
            for (int c = 0; c < 51; c++) ifs >> A15[i][c];
    }

    vector<int> flex_cols;
    for (int c = 0; c < 51; c++) {
        int np = (12 + prof[c][blk]) / 2;
        if (np > 0 && np < 12) flex_cols.push_back(c);
    }
    int nf = flex_cols.size();

    const int NR = 8;
    double temps[NR];
    for (int r = 0; r < NR; r++)
        temps[r] = 1.5 * pow(80.0 / 1.5, (double)r / (NR - 1));

    mt19937_64 rng(seed * 1000003ULL + blk * 97ULL);
    uniform_real_distribution<double> u01(0.0, 1.0);

    vector<Rep27> reps(NR);
    long long global_bestE = 1e18;
    Rep27 best_rep;

    for (int r = 0; r < NR; r++) {
        auto& R = reps[r];
        for (int c = 0; c < 51; c++) {
            int np = (12 + prof[c][blk]) / 2;
            vector<int> v(12, -1);
            for (int i = 0; i < np; i++) v[i] = 1;
            shuffle(v.begin(), v.end(), rng);
            for (int i = 0; i < 12; i++) R.K[i][c] = v[i];
        }
        R.E = 0;
        for (int i = 0; i < 12; i++) {
            for (int j = i + 1; j < 12; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.K[i][c] * R.K[j][c];
                R.Gkk[i][j] = R.Gkk[j][i] = s;
                long long d = s - 3;
                R.E += 2 * d * d;
            }
            for (int j = 0; j < 15; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.K[i][c] * A15[j][c];
                R.Gka[i][j] = s;
                long long d = s + 1;
                R.E += 2 * d * d;
            }
        }
        if (R.E < global_bestE) { global_bestE = R.E; best_rep = R; }
    }

    int per_rep = steps / NR;
    for (int st = 0; st < per_rep; st++) {
        if (global_bestE == 0) break;
        for (int r = 0; r < NR; r++) {
            auto& R = reps[r];
            int c = flex_cols[rng() % nf];
            int r1 = rng() % 12, r2 = rng() % 11;
            if (r2 >= r1) r2++;
            if (R.K[r1][c] == R.K[r2][c]) continue;
            int d1 = -2 * R.K[r1][c];
            int d2 = -d1;
            long long dE = 0;
            for (int j = 0; j < 12; j++) {
                if (j == r1 || j == r2) continue;
                int kj = R.K[j][c];
                int o1 = R.Gkk[r1][j] - 3, n1 = o1 + d1 * kj;
                int o2 = R.Gkk[r2][j] - 3, n2 = o2 + d2 * kj;
                dE += 2LL * (1LL*n1*n1 - 1LL*o1*o1 + 1LL*n2*n2 - 1LL*o2*o2);
            }
            for (int j = 0; j < 15; j++) {
                int aj = A15[j][c];
                int o1 = R.Gka[r1][j] + 1, n1 = o1 + d1 * aj;
                int o2 = R.Gka[r2][j] + 1, n2 = o2 + d2 * aj;
                dE += 2LL * (1LL*n1*n1 - 1LL*o1*o1 + 1LL*n2*n2 - 1LL*o2*o2);
            }
            if (dE <= 0 || u01(rng) < exp(-dE / temps[r])) {
                R.K[r1][c] = -R.K[r1][c]; R.K[r2][c] = -R.K[r2][c];
                for (int j = 0; j < 12; j++) {
                    if (j == r1 || j == r2) continue;
                    int kj = R.K[j][c];
                    R.Gkk[r1][j] += d1 * kj; R.Gkk[j][r1] = R.Gkk[r1][j];
                    R.Gkk[r2][j] += d2 * kj; R.Gkk[j][r2] = R.Gkk[r2][j];
                }
                for (int j = 0; j < 15; j++) {
                    int aj = A15[j][c];
                    R.Gka[r1][j] += d1 * aj;
                    R.Gka[r2][j] += d2 * aj;
                }
                R.E += dE;
                if (R.E < global_bestE) { global_bestE = R.E; best_rep = R; }
            }
        }
        if ((st & 1023) == 1023) {
            for (int r = 0; r < NR - 1; r++) {
                double acc = ((1.0 / temps[r]) - (1.0 / temps[r + 1])) * (reps[r].E - reps[r + 1].E);
                if (acc >= 0.0 || u01(rng) < exp(acc)) swap(reps[r], reps[r + 1]);
            }
        }
    }
    int err_kk = 0, err_ka = 0;
    for (int i = 0; i < 12; i++) {
        for (int j = i + 1; j < 12; j++) if (best_rep.Gkk[i][j] != 3) err_kk++;
        for (int j = 0; j < 15; j++) if (best_rep.Gka[i][j] != -1) err_ka++;
    }
    cout << "G_new 27x51 (15x51_exact + K12 blk=" << blk << "): bestE=" << global_bestE
         << " (err_kk=" << err_kk << "/66, err_ka=" << err_ka << "/180)" << endl;
    return 0;
}
