#include <bits/stdc++.h>
using namespace std;

// 8-replica PT-SA searching for an M12^{deg=7} block (12x51, S={2,3,4,6,8,9,10})
// inside S(A_15*) = {r in {-1,+1}^51 : A_15* r = -1_15} for G* (43.341115),
// using exact LLL short {-1,0,+1} kernel moves + penalized single-bit flips!
struct Move {
    vector<pair<int,int>> entries; // (col, val in {-1,+1})
};

struct Rep {
    int R[12][51];
    int G[12][12];
    int dotA[12][15]; // target -1
    long long E_m12, E_cross;
};

int main(int argc, char** argv) {
    int steps = (argc > 1) ? atoi(argv[1]) : 100000000;
    int seed = (argc > 2) ? atoi(argv[2]) : 1;
    string out_path = (argc > 3) ? argv[3] : "/tmp/gstar_27x51_exact.txt";

    int A15[15][51];
    {
        ifstream ifs("/tmp/gstar_15x51_exact.txt");
        for (int i = 0; i < 15; i++)
            for (int c = 0; c < 51; c++) ifs >> A15[i][c];
    }
    vector<Move> moves;
    {
        ifstream ifs("/tmp/gstar_kernel_moves.txt");
        string line;
        while (getline(ifs, line)) {
            if (line.empty()) continue;
            stringstream ss(line);
            Move m;
            int v;
            for (int c = 0; c < 51; c++) {
                ss >> v;
                if (v != 0) m.entries.push_back({c, v});
            }
            if (!m.entries.empty()) moves.push_back(m);
        }
    }
    vector<array<int,51>> seeds;
    {
        ifstream ifs("/tmp/gstar_seeds.txt");
        array<int,51> row;
        while (ifs >> row[0]) {
            for (int c = 1; c < 51; c++) ifs >> row[c];
            seeds.push_back(row);
        }
    }

    int T12[12][12];
    set<int> S = {2, 3, 4, 6, 8, 9, 10};
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 12; j++) {
            if (i == j) T12[i][j] = 51;
            else T12[i][j] = S.count((j - i + 12) % 12) ? 3 : -1;
        }

    const int NR = 8;
    double temps[NR];
    for (int r = 0; r < NR; r++)
        temps[r] = 4.0 * pow(200.0 / 4.0, (double)r / (NR - 1));

    mt19937_64 rng(seed * 1000003ULL + 31);
    uniform_real_distribution<double> u01(0.0, 1.0);

    vector<Rep> reps(NR);
    long long best_raw = 1e18;
    Rep best_rep;

    for (int r = 0; r < NR; r++) {
        auto& X = reps[r];
        for (int i = 0; i < 12; i++) {
            int si = (r * 12 + i) % seeds.size();
            for (int c = 0; c < 51; c++) X.R[i][c] = seeds[si][c];
        }
        X.E_m12 = 0; X.E_cross = 0;
        for (int i = 0; i < 12; i++) {
            for (int j = 0; j < 12; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += X.R[i][c] * X.R[j][c];
                X.G[i][j] = s;
                if (i < j) { long long d = s - T12[i][j]; X.E_m12 += d * d; }
            }
            for (int a = 0; a < 15; a++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += X.R[i][c] * A15[a][c];
                X.dotA[i][a] = s;
                long long d = s + 1;
                X.E_cross += d * d;
            }
        }
        if (X.E_m12 + X.E_cross < best_raw) { best_raw = X.E_m12 + X.E_cross; best_rep = X; }
    }

    long long km_acc = 0;
    int per_rep = steps / NR;
    int n_moves = moves.size();
    for (int st = 0; st < per_rep; st++) {
        if (best_raw == 0) break;
        for (int r = 0; r < NR; r++) {
            auto& X = reps[r];
            int row = rng() % 12;
            if ((rng() & 3) == 0 && n_moves > 0) {
                // Try exact LLL kernel move (preserves A15 * R[row] == -1_15!)
                const auto& mv = moves[rng() % n_moves];
                int sgn = (rng() & 1) ? 1 : -1;
                bool ok = true;
                for (auto [c, v] : mv.entries) {
                    if (X.R[row][c] != -sgn * v) { ok = false; break; }
                }
                if (!ok) continue;
                long long dEm = 0;
                for (int j = 0; j < 12; j++) {
                    if (j == row) continue;
                    int delta = 0;
                    for (auto [c, v] : mv.entries) delta += 2 * sgn * v * X.R[j][c];
                    if (delta) {
                        int o = X.G[row][j] - T12[row][j], n = o + delta;
                        dEm += 1LL*n*n - 1LL*o*o;
                    }
                }
                if (dEm <= 0 || u01(rng) < exp(-dEm / temps[r])) {
                    for (auto [c, v] : mv.entries) X.R[row][c] = sgn * v;
                    for (int j = 0; j < 12; j++) {
                        if (j == row) continue;
                        int delta = 0;
                        for (auto [c, v] : mv.entries) delta += 2 * sgn * v * X.R[j][c];
                        if (delta) { X.G[row][j] += delta; X.G[j][row] = X.G[row][j]; }
                    }
                    X.E_m12 += dEm;
                    km_acc++;
                    if (X.E_m12 + X.E_cross < best_raw) { best_raw = X.E_m12 + X.E_cross; best_rep = X; }
                }
            } else {
                // Single-bit flip with 2x penalty on E_cross
                int col = rng() % 51;
                int dv = -2 * X.R[row][col];
                long long dEm = 0, dEc = 0;
                for (int j = 0; j < 12; j++) {
                    if (j == row) continue;
                    int delta = dv * X.R[j][col];
                    int o = X.G[row][j] - T12[row][j], n = o + delta;
                    dEm += 1LL*n*n - 1LL*o*o;
                }
                for (int a = 0; a < 15; a++) {
                    int delta = dv * A15[a][col];
                    int o = X.dotA[row][a] + 1, n = o + delta;
                    dEc += 1LL*n*n - 1LL*o*o;
                }
                long long dE = dEm + 2 * dEc;
                if (dE <= 0 || u01(rng) < exp(-dE / temps[r])) {
                    X.R[row][col] = -X.R[row][col];
                    for (int j = 0; j < 12; j++) {
                        if (j == row) continue;
                        int delta = dv * X.R[j][col];
                        X.G[row][j] += delta; X.G[j][row] = X.G[row][j];
                    }
                    for (int a = 0; a < 15; a++) X.dotA[row][a] += dv * A15[a][col];
                    X.E_m12 += dEm; X.E_cross += dEc;
                    if (X.E_m12 + X.E_cross < best_raw) { best_raw = X.E_m12 + X.E_cross; best_rep = X; }
                }
            }
        }
        if ((st & 1023) == 1023) {
            for (int r = 0; r < NR - 1; r++) {
                long long E1 = reps[r].E_m12 + 2 * reps[r].E_cross;
                long long E2 = reps[r + 1].E_m12 + 2 * reps[r + 1].E_cross;
                double acc = ((1.0 / temps[r]) - (1.0 / temps[r + 1])) * (E1 - E2);
                if (acc >= 0.0 || u01(rng) < exp(acc)) swap(reps[r], reps[r + 1]);
            }
        }
    }
    int err_m12 = 0, err_cross = 0;
    for (int i = 0; i < 12; i++) {
        for (int j = i + 1; j < 12; j++) if (best_rep.G[i][j] != T12[i][j]) err_m12++;
        for (int a = 0; a < 15; a++) if (best_rep.dotA[i][a] != -1) err_cross++;
    }
    double rms = sqrt((double)best_raw / (66.0 + 180.0));
    cout << "G* 27x51 (M12 in S(A15*)) seed=" << seed << " | best_raw=" << best_raw
         << " (E_m12=" << best_rep.E_m12 << ", E_cross=" << best_rep.E_cross
         << ", errs=" << err_m12 << "/66+" << err_cross << "/180, RMS=" << fixed << setprecision(3) << rms
         << ", km_acc=" << km_acc << ")" << endl;
    if (best_raw == 0) {
        ofstream ofs(out_path);
        for (int i = 0; i < 12; i++) {
            for (int c = 0; c < 51; c++) ofs << (c ? " " : "") << best_rep.R[i][c];
            ofs << "\n";
        }
        for (int i = 0; i < 15; i++) {
            for (int c = 0; c < 51; c++) ofs << (c ? " " : "") << A15[i][c];
            ofs << "\n";
        }
    }
    return 0;
}
