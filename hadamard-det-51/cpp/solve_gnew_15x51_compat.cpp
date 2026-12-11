#include <bits/stdc++.h>
using namespace std;

// Parallel Tempering 3-coloring SA for G_new 15x51 (A+B+C+D+K3) enforcing BOTH:
//   1) A_15 * A_15^T == G_15  (all 105 row pairs exact)
//   2) A_15 * s_{K12}^{(m)} == -12 * 1_15  for m = 0, 1, 2
struct Rep {
    int A[15][51];
    int color[4][51];
    int G[15][15];
    int dotS[12][3];
    long long E_gram, E_lin;
};

int main(int argc, char** argv) {
    string in_path = (argc > 1) ? argv[1] : "/tmp/gnew_s49_1.txt";
    int steps = (argc > 2) ? atoi(argv[2]) : 80000000;
    int seed = (argc > 3) ? atoi(argv[3]) : 1;
    long long w_gram = (argc > 4) ? atoll(argv[4]) : 8;
    string out_path = (argc > 5) ? argv[5] : "";
    long long w_lin = (argc > 6) ? atoll(argv[6]) : 1;

    int prof[51][8], k3g[51];
    ifstream ifs(in_path);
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

    const int NR = 10;
    double temps[NR];
    for (int r = 0; r < NR; r++)
        temps[r] = 8.0 * pow(2500.0 / 8.0, (double)r / (NR - 1));

    mt19937_64 rng(seed * 1000003ULL + 73);
    uniform_real_distribution<double> u01(0.0, 1.0);

    vector<Rep> reps(NR);
    long long best_raw = 1e18;
    Rep best_rep;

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
        R.E_gram = 0;
        for (int i = 0; i < 15; i++)
            for (int j = 0; j < 15; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.A[i][c] * R.A[j][c];
                R.G[i][j] = s;
                if (i < j) { long long d = s - Tmat[i][j]; R.E_gram += 2 * d * d; }
            }
        R.E_lin = 0;
        for (int i = 0; i < 12; i++)
            for (int m = 0; m < 3; m++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.A[i][c] * prof[c][4 + m];
                R.dotS[i][m] = s;
                long long d = s + 12;
                R.E_lin += d * d;
            }
        long long raw = R.E_gram + (w_lin > 0 ? R.E_lin : 0);
        if (raw < best_raw) { best_raw = raw; best_rep = R; }
    }

    int per_rep = steps / NR;
    for (int st = 0; st < per_rep; st++) {
        if (best_raw == 0) break;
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
            long long dEg = 0, dEl = 0;
            for (int j = 0; j < 15; j++) {
                if (j / 3 == b) continue;
                int delta1 = d1_c1 * R.A[j][c1] + d1_c2 * R.A[j][c2];
                int delta2 = d2_c1 * R.A[j][c1] + d2_c2 * R.A[j][c2];
                if (delta1) { int o = R.G[r1][j] - Tmat[r1][j], n = o + delta1; dEg += 2LL * (1LL*n*n - 1LL*o*o); }
                if (delta2) { int o = R.G[r2][j] - Tmat[r2][j], n = o + delta2; dEg += 2LL * (1LL*n*n - 1LL*o*o); }
            }
            for (int m = 0; m < 3; m++) {
                int s1 = prof[c1][4 + m], s2 = prof[c2][4 + m];
                int dl1 = d1_c1 * s1 + d1_c2 * s2;
                int dl2 = d2_c1 * s1 + d2_c2 * s2;
                if (dl1) { int o = R.dotS[r1][m] + 12, n = o + dl1; dEl += 1LL*n*n - 1LL*o*o; }
                if (dl2) { int o = R.dotS[r2][m] + 12, n = o + dl2; dEl += 1LL*n*n - 1LL*o*o; }
            }
            long long dE = w_gram * dEg + w_lin * dEl;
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
                for (int m = 0; m < 3; m++) {
                    int s1 = prof[c1][4 + m], s2 = prof[c2][4 + m];
                    R.dotS[r1][m] += d1_c1 * s1 + d1_c2 * s2;
                    R.dotS[r2][m] += d2_c1 * s1 + d2_c2 * s2;
                }
                R.E_gram += dEg; R.E_lin += dEl;
                long long raw = R.E_gram + (w_lin > 0 ? R.E_lin : 0);
                if (raw < best_raw) { best_raw = raw; best_rep = R; }
            }
        }
        if ((st & 1023) == 1023) {
            for (int r = 0; r < NR - 1; r++) {
                long long E1 = w_gram * reps[r].E_gram + w_lin * reps[r].E_lin;
                long long E2 = w_gram * reps[r + 1].E_gram + w_lin * reps[r + 1].E_lin;
                double acc = ((1.0 / temps[r]) - (1.0 / temps[r + 1])) * (E1 - E2);
                if (acc >= 0.0 || u01(rng) < exp(acc)) swap(reps[r], reps[r + 1]);
            }
        }
    }
    cout << in_path << " seed=" << seed << " w=(" << w_gram << "," << w_lin << ") | best_raw=" << best_raw
         << " (E_gram=" << best_rep.E_gram << ", E_lin=" << best_rep.E_lin << ")" << endl;
    if (best_raw == 0 && !out_path.empty()) {
        ofstream ofs(out_path);
        for (int i = 0; i < 15; i++) {
            for (int c = 0; c < 51; c++) ofs << (c ? " " : "") << best_rep.A[i][c];
            ofs << "\n";
        }
    }
    return 0;
}
