#include <bits/stdc++.h>
using namespace std;

// Unconstrained 1-bit flip Parallel Tempering SA for G_new 15x51 (A+B+C+D+K3).
// K3 (rows 12..14) is fixed to its canonical unique form; rows 0..11 are free {+1,-1}.
struct Rep {
    int A[15][51];
    int G[15][15];
    long long E;
};

int main(int argc, char** argv) {
    long long steps = (argc > 1) ? atoll(argv[1]) : 1000000000LL;
    int seed = (argc > 2) ? atoi(argv[2]) : 1;
    string out_path = (argc > 3) ? argv[3] : "";

    int Tmat[15][15];
    for (int i = 0; i < 15; i++) {
        for (int j = 0; j < 15; j++) {
            if (i == j) Tmat[i][j] = 51;
            else {
                int bi = i / 3, bj = j / 3;
                if (bi == bj) Tmat[i][j] = 3;
                else if (bi < 4 && bj < 4 && ((bi < 2 && bj >= 2) || (bi >= 2 && bj < 2))) Tmat[i][j] = 3;
                else Tmat[i][j] = -1;
            }
        }
    }

    int K3[3][51];
    for (int c = 0; c < 51; c++) {
        K3[0][c] = 1; K3[1][c] = 1; K3[2][c] = 1;
        if (c >= 15 && c < 27) K3[0][c] = -1;
        else if (c >= 27 && c < 39) K3[1][c] = -1;
        else if (c >= 39) K3[2][c] = -1;
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            int s = 0;
            for (int c = 0; c < 51; c++) s += K3[i][c] * K3[j][c];
            assert(s == (i == j ? 51 : 3));
        }
    }

    const int NR = 10;
    double temps[NR];
    for (int r = 0; r < NR; r++) {
        temps[r] = 0.5 * pow(40.0 / 0.5, (double)r / (NR - 1));
    }

    mt19937_64 rng((uint64_t)seed * 1000003ULL + 17);
    uniform_real_distribution<double> u01(0.0, 1.0);

    vector<Rep> reps(NR);
    long long best_E = (long long)1e18;
    Rep best_rep;

    for (int r = 0; r < NR; r++) {
        auto& R = reps[r];
        for (int i = 0; i < 12; i++)
            for (int c = 0; c < 51; c++)
                R.A[i][c] = (rng() & 1ULL) ? 1 : -1;
        for (int i = 0; i < 3; i++)
            for (int c = 0; c < 51; c++)
                R.A[12 + i][c] = K3[i][c];
        R.E = 0;
        for (int i = 0; i < 15; i++) {
            for (int j = 0; j < 15; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.A[i][c] * R.A[j][c];
                R.G[i][j] = s;
                if (i < j) {
                    long long d = s - Tmat[i][j];
                    R.E += 2LL * d * d;
                }
            }
        }
        if (R.E < best_E) {
            best_E = R.E;
            best_rep = R;
        }
    }

    long long per_rep = steps / NR;
    for (long long st = 0; st < per_rep; st++) {
        if (best_E == 0) break;
        for (int rep = 0; rep < NR; rep++) {
            auto& R = reps[rep];
            int r = (int)(rng() % 12);
            int c = (int)(rng() % 51);
            int d_rc = -2 * R.A[r][c];
            long long dE = 0;
            for (int j = 0; j < 15; j++) {
                if (j == r) continue;
                int delta = d_rc * R.A[j][c];
                int o = R.G[r][j] - Tmat[r][j];
                int n = o + delta;
                dE += 2LL * (1LL * n * n - 1LL * o * o);
            }
            if (dE <= 0 || u01(rng) < exp(-(double)dE / temps[rep])) {
                R.A[r][c] = -R.A[r][c];
                for (int j = 0; j < 15; j++) {
                    if (j == r) continue;
                    int delta = d_rc * R.A[j][c];
                    R.G[r][j] += delta;
                    R.G[j][r] = R.G[r][j];
                }
                R.E += dE;
                if (R.E < best_E) {
                    best_E = R.E;
                    best_rep = R;
                    if (best_E == 0) break;
                }
            }
        }
        if ((st & 1023) == 1023) {
            for (int r = 0; r < NR - 1; r++) {
                double acc = ((1.0 / temps[r]) - (1.0 / temps[r + 1])) * (double)(reps[r].E - reps[r + 1].E);
                if (acc >= 0.0 || u01(rng) < exp(acc)) swap(reps[r], reps[r + 1]);
            }
        }
    }

    cout << "free_15x51 seed=" << seed << " | bestE=" << best_E << endl;
    if (best_E == 0) {
        for (int i = 0; i < 15; i++) {
            for (int j = 0; j < 15; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += best_rep.A[i][c] * best_rep.A[j][c];
                assert(s == Tmat[i][j]);
            }
        }
        if (!out_path.empty()) {
            ofstream ofs(out_path);
            for (int i = 0; i < 15; i++) {
                for (int c = 0; c < 51; c++) ofs << (c ? " " : "") << best_rep.A[i][c];
                ofs << "\n";
            }
        }
    }
    return 0;
}
