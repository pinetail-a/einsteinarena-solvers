#include <bits/stdc++.h>
using namespace std;

// Exact K3-invariant 24-row joint PT-SA for G* 27x51 (M12^{deg=7} + K6^(1) + K6^(2) + K3):
// K3 (3 rows) is fixed to its unique canonical form:
//   G0 = cols 0..14  (15 cols, +++)
//   G1 = cols 15..26 (12 cols, -++)
//   G2 = cols 27..38 (12 cols, +-+)
//   G3 = cols 39..50 (12 cols, ++-)
// Every row r in 0..23 satisfies r * K3^T == (-1, -1, -1) EXACTLY BY CONSTRUCTION via:
//   n0 = -1 - 2k, n1 = n2 = n3 = 2k  (k in [-6, +6]).
// Two exact K3-preserving moves:
//   1) Intra-group (+1 <-> -1) swap in Gg (preserves k)
//   2) 4-col shift: flip 1 col in G0 and 1 col in each of G1,G2,G3 (changes k by +-1)
struct Rep {
    int A[24][51];
    int G[24][24];
    int k_val[24];
    long long E;
};

static const int G_START[4] = {0, 15, 27, 39};
static const int G_LEN[4]   = {15, 12, 12, 12};

int main(int argc, char** argv) {
    int steps = (argc > 1) ? atoi(argv[1]) : 150000000;
    int seed  = (argc > 2) ? atoi(argv[2]) : 1;
    string out_path = (argc > 3) ? argv[3] : "/tmp/gstar_joint_27x51_exact.txt";

    // Target 24x24 Gram: rows 0..11 = M12^{deg=7}, rows 12..17 = K6^(1), rows 18..23 = K6^(2)
    int T[24][24];
    set<int> S = {2, 3, 4, 6, 8, 9, 10};
    for (int i = 0; i < 24; i++) {
        for (int j = 0; j < 24; j++) {
            if (i == j) T[i][j] = 51;
            else if (i < 12 && j < 12) T[i][j] = S.count((j - i + 12) % 12) ? 3 : -1;
            else if (i >= 12 && i < 18 && j >= 12 && j < 18) T[i][j] = 3;
            else if (i >= 18 && j >= 18) T[i][j] = 3;
            else T[i][j] = -1;
        }
    }

    const int NR = 10;
    double temps[NR];
    for (int r = 0; r < NR; r++)
        temps[r] = 2.5 * pow(180.0 / 2.5, (double)r / (NR - 1));

    mt19937_64 rng(seed * 1000003ULL + 97);
    uniform_real_distribution<double> u01(0.0, 1.0);

    vector<Rep> reps(NR);
    long long bestE = 1e18;
    Rep best_rep;

    for (int r = 0; r < NR; r++) {
        auto& X = reps[r];
        for (int i = 0; i < 24; i++) {
            int kv = (int)(rng() % 5) - 2; // start k in [-2, 2]
            X.k_val[i] = kv;
            int npos0 = (15 + (-1 - 2 * kv)) / 2; // = 7 - kv
            int nposg = (12 + 2 * kv) / 2;        // = 6 + kv
            for (int g = 0; g < 4; g++) {
                int len = G_LEN[g], st = G_START[g];
                int np = (g == 0) ? npos0 : nposg;
                vector<int> vals(len, -1);
                for (int t = 0; t < np; t++) vals[t] = 1;
                shuffle(vals.begin(), vals.end(), rng);
                for (int t = 0; t < len; t++) X.A[i][st + t] = vals[t];
            }
        }
        X.E = 0;
        for (int i = 0; i < 24; i++)
            for (int j = 0; j < 24; j++) {
                int s = 0;
                for (int c = 0; c < 51; c++) s += X.A[i][c] * X.A[j][c];
                X.G[i][j] = s;
                if (i < j) { long long d = s - T[i][j]; X.E += d * d; }
            }
        if (X.E < bestE) { bestE = X.E; best_rep = X; }
    }

    int per_rep = steps / NR;
    for (int st = 0; st < per_rep; st++) {
        if (bestE == 0) break;
        for (int r = 0; r < NR; r++) {
            auto& X = reps[r];
            int row = rng() % 24;
            if ((rng() & 7) != 0) {
                // Move 1: Intra-group (+1 <-> -1) swap in group g
                int g = rng() % 4;
                int len = G_LEN[g], base = G_START[g];
                int c1 = base + (rng() % len);
                int c2 = base + (rng() % (len - 1));
                if (c2 >= c1) c2++;
                if (X.A[row][c1] == X.A[row][c2]) continue;
                int dv1 = -2 * X.A[row][c1];
                int dv2 = -2 * X.A[row][c2]; // == -dv1
                long long dE = 0;
                for (int j = 0; j < 24; j++) {
                    if (j == row) continue;
                    int delta = dv1 * (X.A[j][c1] - X.A[j][c2]);
                    if (delta) {
                        int o = X.G[row][j] - T[row][j];
                        int n = o + delta;
                        dE += 1LL * n * n - 1LL * o * o;
                    }
                }
                if (dE <= 0 || u01(rng) < exp(-dE / temps[r])) {
                    X.A[row][c1] = -X.A[row][c1];
                    X.A[row][c2] = -X.A[row][c2];
                    for (int j = 0; j < 24; j++) {
                        if (j == row) continue;
                        int delta = dv1 * (X.A[j][c1] - X.A[j][c2]);
                        if (delta) { X.G[row][j] += delta; X.G[j][row] = X.G[row][j]; }
                    }
                    X.E += dE;
                    if (X.E < bestE) { bestE = X.E; best_rep = X; }
                }
            } else {
                // Move 2: 4-col k-shift (k -> k + dir, dir in {-1, +1})
                int dir = (rng() & 1) ? 1 : -1;
                int nk = X.k_val[row] + dir;
                if (nk < -6 || nk > 6) continue;
                // If dir == +1: n0 decreases by 2 (need +1 in G0 -> -1), n1,n2,n3 increase by 2 (need -1 in G1,G2,G3 -> +1)
                int want0 = dir;
                int wantg = -dir;
                int cols[4];
                bool ok = true;
                for (int g = 0; g < 4; g++) {
                    int want = (g == 0) ? want0 : wantg;
                    int base = G_START[g], len = G_LEN[g];
                    int cands[15], nc = 0;
                    for (int t = 0; t < len; t++)
                        if (X.A[row][base + t] == want) cands[nc++] = base + t;
                    if (nc == 0) { ok = false; break; }
                    cols[g] = cands[rng() % nc];
                }
                if (!ok) continue;
                int dv0 = -2 * want0;
                int dvg = -2 * wantg; // == -dv0
                long long dE = 0;
                for (int j = 0; j < 24; j++) {
                    if (j == row) continue;
                    int delta = dv0 * X.A[j][cols[0]] + dvg * (X.A[j][cols[1]] + X.A[j][cols[2]] + X.A[j][cols[3]]);
                    if (delta) {
                        int o = X.G[row][j] - T[row][j];
                        int n = o + delta;
                        dE += 1LL * n * n - 1LL * o * o;
                    }
                }
                if (dE <= 0 || u01(rng) < exp(-dE / temps[r])) {
                    for (int g = 0; g < 4; g++) X.A[row][cols[g]] = -X.A[row][cols[g]];
                    X.k_val[row] = nk;
                    for (int j = 0; j < 24; j++) {
                        if (j == row) continue;
                        int delta = dv0 * X.A[j][cols[0]] + dvg * (X.A[j][cols[1]] + X.A[j][cols[2]] + X.A[j][cols[3]]);
                        if (delta) { X.G[row][j] += delta; X.G[j][row] = X.G[row][j]; }
                    }
                    X.E += dE;
                    if (X.E < bestE) { bestE = X.E; best_rep = X; }
                }
            }
        }
        if ((st & 1023) == 1023) {
            for (int r = 0; r < NR - 1; r++) {
                double acc = ((1.0 / temps[r]) - (1.0 / temps[r + 1])) * (reps[r].E - reps[r + 1].E);
                if (acc >= 0.0 || u01(rng) < exp(acc)) swap(reps[r], reps[r + 1]);
            }
        }
    }

    int err_m12 = 0, err_k6 = 0, err_cross = 0;
    for (int i = 0; i < 24; i++)
        for (int j = i + 1; j < 24; j++)
            if (best_rep.G[i][j] != T[i][j]) {
                if (i < 12 && j < 12) err_m12++;
                else if (i >= 12 && j >= 12) err_k6++;
                else err_cross++;
            }
    double rms = sqrt((double)bestE / 348.0); // 276 + 72 exact K3 pairs
    cout << "G* K3-exact 27x51 seed=" << seed << " | bestE=" << bestE
         << " (RMS=" << fixed << setprecision(3) << rms
         << ", errs: m12=" << err_m12 << "/66, k6k6=" << err_k6 << "/66, cross=" << err_cross << "/144, k3=0/72)" << endl;
    if (bestE == 0) {
        ofstream ofs(out_path);
        for (int i = 0; i < 24; i++) {
            for (int c = 0; c < 51; c++) ofs << (c ? " " : "") << best_rep.A[i][c];
            ofs << "\n";
        }
        for (int kr = 0; kr < 3; kr++) {
            for (int c = 0; c < 51; c++) {
                int v = 1;
                if (kr == 0 && c >= 15 && c < 27) v = -1;
                if (kr == 1 && c >= 27 && c < 39) v = -1;
                if (kr == 2 && c >= 39) v = -1;
                ofs << (c ? " " : "") << v;
            }
            ofs << "\n";
        }
    }
    return 0;
}
