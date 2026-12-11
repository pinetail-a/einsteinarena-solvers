#include <bits/stdc++.h>
using namespace std;

// FULL 51x51 Z3-symmetric G* (43.341115) PT-SA solver!
// Action 1: permute 3 copies of M12^{deg=7}, split K6^(1), K6^(2) into 3+3, cycle K3.
// Action 2: internal +4 mod 12 on each M12^{deg=7}, split K6^(1), K6^(2) into 3+3, cycle K3.
// K3 (orbit 16) is FIXED to its canonical Z3-equivariant form:
//   G0 = cols 0..14 (5 Z3-orbits: (3t, 3t+1, 3t+2))
//   G1,G2,G3 = cols 15..50 (12 Z3-orbits: (15+t, 27+t, 39+t))
// Every orbit-rep row r in 0..15 satisfies r * K3^T == (-1,-1,-1) EXACTLY BY CONSTRUCTION!
// Thus ALL 144 (row x K3) pairs of the 51x51 matrix are EXACTLY -1!
// We optimize the 16 orbit-rep rows (816 bits total) against ALL remaining 376 independent
// Gram equations (16 self-shift + 360 cross-orbit) of the FULL 51x51 G*!

static const int G_START[4] = {0, 15, 27, 39};
static const int G_LEN[4]   = {15, 12, 12, 12};

int sig_col[51], sig2_col[51];

struct Rep {
    int A[16][51];
    int G[16][16][3]; // G[a][b][s] = <r_a, sigma^s(r_b)> for s in {0, 1, 2}
    int k_val[16];
    long long E;
};

int main(int argc, char** argv) {
    int action = (argc > 1) ? atoi(argv[1]) : 1; // 1 or 2
    int steps  = (argc > 2) ? atoi(argv[2]) : 150000000;
    int seed   = (argc > 3) ? atoi(argv[3]) : 1;
    string out_path = (argc > 4) ? argv[4] : "/tmp/gstar_z3_51x51_exact.txt";

    // Build column permutation sigma_col
    for (int t = 0; t < 5; t++) {
        sig_col[3*t] = 3*t + 1;
        sig_col[3*t + 1] = 3*t + 2;
        sig_col[3*t + 2] = 3*t;
    }
    for (int t = 0; t < 12; t++) {
        sig_col[15 + t] = 27 + t;
        sig_col[27 + t] = 39 + t;
        sig_col[39 + t] = 15 + t;
    }
    for (int c = 0; c < 51; c++) sig2_col[c] = sig_col[sig_col[c]];

    // Build full 51x51 target G*
    int G51[51][51];
    set<int> S = {2, 3, 4, 6, 8, 9, 10};
    for (int i = 0; i < 51; i++)
        for (int j = 0; j < 51; j++) G51[i][j] = (i == j) ? 51 : -1;
    for (int b = 0; b < 3; b++) {
        int off = 12 * b;
        for (int i = 0; i < 12; i++)
            for (int j = 0; j < 12; j++)
                if (i != j && S.count((j - i + 12) % 12)) G51[off + i][off + j] = 3;
    }
    int b_offs[3] = {36, 42, 48}, b_sz[3] = {6, 6, 3};
    for (int bi = 0; bi < 3; bi++)
        for (int i = 0; i < b_sz[bi]; i++)
            for (int j = 0; j < b_sz[bi]; j++)
                if (i != j) G51[b_offs[bi] + i][b_offs[bi] + j] = 3;

    // Define 16 row orbits (excluding K3 orbit 16)
    int orb[16][3];
    if (action == 1) {
        for (int i = 0; i < 12; i++) { orb[i][0] = i; orb[i][1] = 12 + i; orb[i][2] = 24 + i; }
    } else {
        int idx = 0;
        for (int b = 0; b < 3; b++)
            for (int i = 0; i < 4; i++) {
                orb[idx][0] = 12*b + i;
                orb[idx][1] = 12*b + (i + 4) % 12;
                orb[idx][2] = 12*b + (i + 8) % 12;
                idx++;
            }
    }
    orb[12][0]=36; orb[12][1]=37; orb[12][2]=38;
    orb[13][0]=39; orb[13][1]=40; orb[13][2]=41;
    orb[14][0]=42; orb[14][1]=43; orb[14][2]=44;
    orb[15][0]=45; orb[15][1]=46; orb[15][2]=47;

    int T[16][16][3];
    for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++)
            for (int s = 0; s < 3; s++)
                T[a][b][s] = G51[orb[a][0]][orb[b][s]];

    // Note: (sigma(r_b))[c] = r_b[sig_col[c]] (so <r_a, sigma^s(r_b)> = sum_c r_a[c] * r_b[sig^s(c)])
    // And <r_a, sigma^s(r_b)> == <r_b, sigma^{3-s}(r_a)>!
    auto shift_c = [&](int c, int s) -> int {
        if (s == 0) return c;
        if (s == 1) return sig_col[c];
        return sig2_col[c];
    };

    const int NR = 10;
    double temps[NR];
    for (int r = 0; r < NR; r++)
        temps[r] = 4.0 * pow(300.0 / 4.0, (double)r / (NR - 1));

    mt19937_64 rng(seed * 1000003ULL + action * 997 + 13);
    uniform_real_distribution<double> u01(0.0, 1.0);

    vector<Rep> reps(NR);
    long long bestE = 1e18;
    Rep best_rep;

    auto calc_E_full = [&](Rep& X) {
        long long e = 0;
        for (int a = 0; a < 16; a++) {
            for (int b = 0; b < 16; b++) {
                for (int s = 0; s < 3; s++) {
                    int dot = 0;
                    for (int c = 0; c < 51; c++) dot += X.A[a][c] * X.A[b][shift_c(c, s)];
                    X.G[a][b][s] = dot;
                }
            }
            // Self-shift (s=1): counts once (multiplicity 3 in full 51x51)
            long long d = X.G[a][a][1] - T[a][a][1];
            e += d * d;
            for (int b = a + 1; b < 16; b++) {
                for (int s = 0; s < 3; s++) {
                    long long d2 = X.G[a][b][s] - T[a][b][s];
                    e += d2 * d2;
                }
            }
        }
        X.E = e;
    };

    for (int r = 0; r < NR; r++) {
        auto& X = reps[r];
        for (int i = 0; i < 16; i++) {
            int kv = (int)(rng() % 5) - 2;
            X.k_val[i] = kv;
            for (int g = 0; g < 4; g++) {
                int len = G_LEN[g], st = G_START[g];
                int np = (g == 0) ? (7 - kv) : (6 + kv);
                vector<int> vals(len, -1);
                for (int t = 0; t < np; t++) vals[t] = 1;
                shuffle(vals.begin(), vals.end(), rng);
                for (int t = 0; t < len; t++) X.A[i][st + t] = vals[t];
            }
        }
        calc_E_full(X);
        if (X.E < bestE) { bestE = X.E; best_rep = X; }
    }

    int per_rep = steps / NR;
    int flip_cols[4], flip_dvs[4];

    for (int st = 0; st < per_rep && bestE > 0; st++) {
        for (int r = 0; r < NR; r++) {
            auto& X = reps[r];
            int row = rng() % 16;
            int nf = 0, nk = X.k_val[row];
            if ((rng() & 7) != 0) {
                int g = rng() % 4, len = G_LEN[g], base = G_START[g];
                int c1 = base + (rng() % len), c2 = base + (rng() % (len - 1));
                if (c2 >= c1) c2++;
                if (X.A[row][c1] == X.A[row][c2]) continue;
                nf = 2;
                flip_cols[0] = c1; flip_dvs[0] = -2 * X.A[row][c1];
                flip_cols[1] = c2; flip_dvs[1] = -2 * X.A[row][c2];
            } else {
                int dir = (rng() & 1) ? 1 : -1;
                nk = X.k_val[row] + dir;
                if (nk < -6 || nk > 6) continue;
                int want0 = dir, wantg = -dir;
                bool ok = true;
                for (int g = 0; g < 4; g++) {
                    int want = (g == 0) ? want0 : wantg, base = G_START[g], len = G_LEN[g];
                    int cands[15], nc = 0;
                    for (int t = 0; t < len; t++) if (X.A[row][base + t] == want) cands[nc++] = base + t;
                    if (nc == 0) { ok = false; break; }
                    flip_cols[g] = cands[rng() % nc];
                    flip_dvs[g] = -2 * want;
                }
                if (!ok) continue;
                nf = 4;
            }

            // Compute exact dE over self-shift (row, row, 1) and all (row, b, s) for b != row
            long long dE = 0;
            // Self-shift delta: sum_c A'[c]*A'[sig(c)] - A[c]*A[sig(c)]
            int dself = 0;
            for (int f = 0; f < nf; f++) {
                int c = flip_cols[f], dv = flip_dvs[f];
                dself += dv * (X.A[row][sig_col[c]] + X.A[row][sig2_col[c]]);
            }
            for (int f1 = 0; f1 < nf; f1++) {
                for (int f2 = 0; f2 < nf; f2++) {
                    if (sig_col[flip_cols[f1]] == flip_cols[f2]) {
                        dself += flip_dvs[f1] * flip_dvs[f2];
                    }
                }
            }
            if (dself) {
                int o = X.G[row][row][1] - T[row][row][1], n = o + dself;
                dE += 1LL * n * n - 1LL * o * o;
            }
            int dcross[16][3];
            for (int b = 0; b < 16; b++) {
                if (b == row) continue;
                for (int s = 0; s < 3; s++) {
                    int del = 0;
                    for (int f = 0; f < nf; f++)
                        del += flip_dvs[f] * X.A[b][shift_c(flip_cols[f], s)];
                    dcross[b][s] = del;
                    if (del) {
                        int o = X.G[row][b][s] - T[row][b][s], n = o + del;
                        dE += 1LL * n * n - 1LL * o * o;
                    }
                }
            }

            if (dE <= 0 || u01(rng) < exp(-dE / temps[r])) {
                for (int f = 0; f < nf; f++) X.A[row][flip_cols[f]] = -X.A[row][flip_cols[f]];
                X.k_val[row] = nk;
                X.G[row][row][1] += dself;
                X.G[row][row][2] += dself;
                for (int b = 0; b < 16; b++) {
                    if (b == row) continue;
                    for (int s = 0; s < 3; s++) {
                        int del = dcross[b][s];
                        if (del) {
                            X.G[row][b][s] += del;
                            int inv_s = (3 - s) % 3;
                            X.G[b][row][inv_s] += del;
                        }
                    }
                }
                X.E += dE;
                if (X.E < bestE) { bestE = X.E; best_rep = X; }
            }
        }
        if ((st & 1023) == 1023) {
            for (int r = 0; r < NR - 1; r++) {
                double acc = ((1.0 / temps[r]) - (1.0 / temps[r + 1])) * (reps[r].E - reps[r + 1].E);
                if (acc >= 0.0 || u01(rng) < exp(acc)) swap(reps[r], reps[r + 1]);
            }
        }
    }

    int err_self = 0, err_cross = 0;
    for (int a = 0; a < 16; a++) {
        if (best_rep.G[a][a][1] != T[a][a][1]) err_self++;
        for (int b = a + 1; b < 16; b++)
            for (int s = 0; s < 3; s++)
                if (best_rep.G[a][b][s] != T[a][b][s]) err_cross++;
    }
    double rms = sqrt((double)bestE / 376.0);
    cout << "G* Z3-51x51 action=" << action << " seed=" << seed
         << " | bestE=" << bestE << " (RMS=" << fixed << setprecision(3) << rms
         << ", errs=" << err_self << "/16+" << err_cross << "/360)" << endl;
    if (bestE == 0) {
        // Expand full 51x51 matrix!
        int fullA[51][51];
        for (int a = 0; a < 16; a++) {
            for (int s = 0; s < 3; s++) {
                int r_idx = orb[a][s];
                // Row orb[a][s] = sigma^s(r_a) -> entry at col c is A[a][shift_c(c, s)]
                for (int c = 0; c < 51; c++) fullA[r_idx][c] = best_rep.A[a][shift_c(c, s)];
            }
        }
        for (int kr = 0; kr < 3; kr++)
            for (int c = 0; c < 51; c++) {
                int v = 1;
                if (kr == 0 && c >= 15 && c < 27) v = -1;
                if (kr == 1 && c >= 27 && c < 39) v = -1;
                if (kr == 2 && c >= 39) v = -1;
                fullA[48 + kr][c] = v;
            }
        ofstream ofs(out_path);
        for (int i = 0; i < 51; i++) {
            for (int c = 0; c < 51; c++) ofs << (c ? " " : "") << fullA[i][c];
            ofs << "\n";
        }
        cout << "SAVED FULL 51x51 EXACT G* SOLUTION TO " << out_path << " !!" << endl;
    }
    return 0;
}
