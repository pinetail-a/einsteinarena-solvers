#include <bits/stdc++.h>
using namespace std;

// Parallel Tempering SA searching for a FREE-column-sum 12x51 K_12 block inside S(A_15)
// (i.e., A_15 * K_12^T == -J_{15,12} AND K_12 * K_12^T == 48*I_12 + 3*J_12),
// initialized from exact S(A_15) seeds and combining:
//   - Exact LLL-reduced short kernel moves r_i <- r_i + 2*v (preserve A_15 r_i == -1 identically!)
//   - Single-bit flips with weighted penalty on E_lin = sum_i ||A_15 r_i + 1_15||_2^2!
struct Move {
    vector<pair<int, int>> nz; // (col, val in {-1, +1})
};

struct Rep {
    int K[12][51];
    int Gkk[12][12];
    int Gka[12][15];
    long long E_kk, E_ka;
};

int main(int argc, char** argv) {
    int steps = (argc > 1) ? atoi(argv[1]) : 40000000;
    int seed = (argc > 2) ? atoi(argv[2]) : 1;
    int W_ka = (argc > 3) ? atoi(argv[3]) : 2; // weight on E_ka vs E_kk

    int A15[15][51];
    {
        ifstream ifs("/tmp/gnew_15x51_exact.txt");
        for (int i = 0; i < 15; i++)
            for (int c = 0; c < 51; c++) ifs >> A15[i][c];
    }
    vector<Move> moves;
    {
        ifstream ifs("/tmp/a15_kernel_moves.txt");
        int nm; ifs >> nm;
        moves.resize(nm);
        for (int i = 0; i < nm; i++) {
            int k; ifs >> k;
            moves[i].nz.resize(k);
            for (int j = 0; j < k; j++) ifs >> moves[i].nz[j].first >> moves[i].nz[j].second;
        }
    }
    vector<vector<int>> seeds;
    {
        ifstream ifs("/tmp/a15_seeds.txt");
        int ns; ifs >> ns;
        seeds.assign(ns, vector<int>(51));
        for (int i = 0; i < ns; i++)
            for (int c = 0; c < 51; c++) ifs >> seeds[i][c];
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
        auto& R = reps[r];
        for (int i = 0; i < 12; i++) {
            int si = (r * 12 + i) % seeds.size();
            for (int c = 0; c < 51; c++) R.K[i][c] = seeds[si][c];
        }
        R.E_kk = 0; R.E_ka = 0;
        for (int i = 0; i < 12; i++) {
            for (int j = i + 1; j < 12; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.K[i][c] * R.K[j][c];
                R.Gkk[i][j] = R.Gkk[j][i] = s;
                long long d = s - 3;
                R.E_kk += 2 * d * d;
            }
            for (int j = 0; j < 15; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += R.K[i][c] * A15[j][c];
                R.Gka[i][j] = s;
                long long d = s + 1;
                R.E_ka += 2 * d * d;
            }
        }
        if (R.E_kk + R.E_ka < best_raw) { best_raw = R.E_kk + R.E_ka; best_rep = R; }
    }

    int per_rep = steps / NR;
    int nm = moves.size();
    long long ker_acc = 0;
    for (int st = 0; st < per_rep; st++) {
        if (best_raw == 0) break;
        for (int r = 0; r < NR; r++) {
            auto& R = reps[r];
            // 20% LLL exact kernel move, 80% single-bit flip
            if ((rng() % 5) == 0 && nm > 0) {
                int row = rng() % 12;
                const auto& mv = moves[rng() % nm];
                int sgn = (rng() & 1) ? 1 : -1;
                // Check applicability: for each (c, v), we need K[row][c] == -sgn*v
                bool ok = true;
                for (auto& kv : mv.nz) {
                    if (R.K[row][kv.first] != -sgn * kv.second) { ok = false; break; }
                }
                if (!ok) continue;
                // Exact kernel move preserves Gka identically! Only E_kk changes!
                long long dEkk = 0;
                for (int j = 0; j < 12; j++) {
                    if (j == row) continue;
                    int delta = 0;
                    for (auto& kv : mv.nz) delta += 2 * sgn * kv.second * R.K[j][kv.first];
                    if (delta) {
                        int o = R.Gkk[row][j] - 3, n = o + delta;
                        dEkk += 2LL * (1LL*n*n - 1LL*o*o);
                    }
                }
                if (dEkk <= 0 || u01(rng) < exp(-dEkk / temps[r])) {
                    for (auto& kv : mv.nz) R.K[row][kv.first] = -R.K[row][kv.first];
                    for (int j = 0; j < 12; j++) {
                        if (j == row) continue;
                        int delta = 0;
                        for (auto& kv : mv.nz) delta += 2 * sgn * kv.second * R.K[j][kv.first];
                        if (delta) { R.Gkk[row][j] += delta; R.Gkk[j][row] = R.Gkk[row][j]; }
                    }
                    R.E_kk += dEkk;
                    ker_acc++;
                    if (R.E_kk + R.E_ka < best_raw) { best_raw = R.E_kk + R.E_ka; best_rep = R; }
                }
            } else {
                int row = rng() % 12, c = rng() % 51;
                int d = -2 * R.K[row][c];
                long long dEkk = 0, dEka = 0;
                for (int j = 0; j < 12; j++) {
                    if (j == row) continue;
                    int o = R.Gkk[row][j] - 3, n = o + d * R.K[j][c];
                    dEkk += 2LL * (1LL*n*n - 1LL*o*o);
                }
                for (int j = 0; j < 15; j++) {
                    int o = R.Gka[row][j] + 1, n = o + d * A15[j][c];
                    dEka += 2LL * (1LL*n*n - 1LL*o*o);
                }
                long long dObj = dEkk + W_ka * dEka;
                if (dObj <= 0 || u01(rng) < exp(-dObj / temps[r])) {
                    R.K[row][c] = -R.K[row][c];
                    for (int j = 0; j < 12; j++) {
                        if (j == row) continue;
                        R.Gkk[row][j] += d * R.K[j][c]; R.Gkk[j][row] = R.Gkk[row][j];
                    }
                    for (int j = 0; j < 15; j++) R.Gka[row][j] += d * A15[j][c];
                    R.E_kk += dEkk; R.E_ka += dEka;
                    if (R.E_kk + R.E_ka < best_raw) { best_raw = R.E_kk + R.E_ka; best_rep = R; }
                }
            }
        }
        if ((st & 1023) == 1023) {
            for (int r = 0; r < NR - 1; r++) {
                long long obj_r = reps[r].E_kk + W_ka * reps[r].E_ka;
                long long obj_n = reps[r + 1].E_kk + W_ka * reps[r + 1].E_ka;
                double acc = ((1.0 / temps[r]) - (1.0 / temps[r + 1])) * (obj_r - obj_n);
                if (acc >= 0.0 || u01(rng) < exp(acc)) swap(reps[r], reps[r + 1]);
            }
        }
    }
    int err_kk = 0, err_ka = 0;
    for (int i = 0; i < 12; i++) {
        for (int j = i + 1; j < 12; j++) if (best_rep.Gkk[i][j] != 3) err_kk++;
        for (int j = 0; j < 15; j++) if (best_rep.Gka[i][j] != -1) err_ka++;
    }
    cout << "Free-K12 in S(A_15) (seed=" << seed << ", W_ka=" << W_ka << "): best_raw=" << best_raw
         << " (E_kk=" << best_rep.E_kk << " [" << err_kk << "/66], E_ka=" << best_rep.E_ka
         << " [" << err_ka << "/180], ker_acc=" << ker_acc << ")" << endl;
    if (best_raw == 0) {
        ofstream ofs("/tmp/gnew_27x51_exact.txt");
        for (int i = 0; i < 15; i++) {
            for (int c = 0; c < 51; c++) { if (c) ofs << " "; ofs << A15[i][c]; }
            ofs << "\n";
        }
        for (int i = 0; i < 12; i++) {
            for (int c = 0; c < 51; c++) { if (c) ofs << " "; ofs << best_rep.K[i][c]; }
            ofs << "\n";
        }
    }
    return 0;
}
