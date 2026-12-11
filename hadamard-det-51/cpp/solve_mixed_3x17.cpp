#include <cstring>
#include <iostream>
#include <vector>
#include <cmath>
#include <complex>
#include <random>
#include <fstream>
#include <iomanip>
#include <algorithm>

using namespace std;
using cd = complex<double>;

// Mixed Circulant / Back-Circulant 3x17 (51x51, ZERO border, 153 bits)!
// Strictly outside the Z_17-circulant 3x17 class (which Pigeonlabs proved maximal at 43.34108292115729)
// whenever the 3x3 binary pattern P[a][b] in {0=circulant, 1=back-circulant} has F_2-rank >= 2!
//
// Block (a, b) is:
//   P[a][b] == 0 (circulant):      A[a*17+i, b*17+j] = c[a][b][(j - i + 17) % 17]
//   P[a][b] == 1 (back-circulant): A[a*17+i, b*17+j] = c[a][b][(j + i) % 17]
//
// In the 17-point unitary DFT basis (F_{m,k} = exp(-2*pi*i*m*k/17) / sqrt(17)):
//   (F C F^*)_{m, n} = delta_{m, n} * chat(m),     where chat(m) = sum_k c[k] * exp(-2*pi*i*m*k/17)
//   (F B F^*)_{m, n} = delta_{m, -n} * bhat(-m)    (Wait: check!
//     sum_{i,j} exp(-2*pi*i*m*i/17) * b[(i+j)%17] * exp(+2*pi*i*n*j/17) / 17
//     Let k = (i+j)%17 => j = (k-i)%17:
//     = (1/17) sum_{i,k} b[k] * exp(2*pi*i*n*k/17) * exp(-2*pi*i*(m+n)*i/17)
//     = delta_{m+n=0 mod 17} * sum_k b[k] * exp(-2*pi*i*m*k/17) = delta_{m, -n} * bhat(m)!! )
//
// Therefore, in the DFT basis, the 51x51 matrix decomposes EXACTLY into:
//   - Mode 0: 3x3 real matrix M0[a, b] = sum_k c[a][b][k]
//   - For each m = 1..8, a 6x6 complex block M_m coupling rows (a, +m) and (a, -m) with cols (b, +m) and (b, -m):
//       If P[a][b] == 0 (circulant):
//         M_m[a,   b  ] = chat(m)
//         M_m[a+3, b+3] = conj(chat(m))
//       If P[a][b] == 1 (back-circulant):
//         M_m[a,   b+3] = chat(m)
//         M_m[a+3, b  ] = conj(chat(m))
//   And |det(A)| = |det(M0)| * prod_{m=1}^8 |det(M_m)| !!
//   Notice: EVERY single bit flip in c[a][b][k] modifies:
//     - 1 entry of M0 (rank-1 SM update on 3x3 real)
//     - 2 entries of each M_m (two sequential rank-1 SM updates on 6x6 complex)!
//   Let's verify |det(A)| against direct 51x51 slogdet at startup!

static const double PI = acos(-1.0);
static const double INV_LN10 = 1.0 / log(10.0);

struct Mixed3x17 {
    int P[3][3];
    cd W[9][17]; // W[m][k] = exp(-2*pi*i*m*k/17)
    int C[3][3][17];

    double M0[9], inv0[9], ldet0;
    cd Mm[8][36], invm[8][36];
    double ldetm[8];
    double total_log10;

    Mixed3x17(const int pat[3][3]) {
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) P[a][b] = pat[a][b];
        for (int m = 0; m <= 8; m++)
            for (int k = 0; k < 17; k++) {
                double ang = -2.0 * PI * m * k / 17.0;
                W[m][k] = cd(cos(ang), sin(ang));
            }
        total_log10 = -1e9;
    }

    static bool inv3(const double A[9], double inv[9], double& ldet) {
        double a[9];
        for (int i = 0; i < 9; i++) { a[i] = A[i]; inv[i] = (i % 4 == 0) ? 1.0 : 0.0; }
        ldet = 0.0;
        for (int i = 0; i < 3; i++) {
            int piv = i;
            double mx = fabs(a[i * 3 + i]);
            for (int r = i + 1; r < 3; r++) if (fabs(a[r * 3 + i]) > mx) { mx = fabs(a[r * 3 + i]); piv = r; }
            if (mx < 1e-11) return false;
            if (piv != i) for (int c = 0; c < 3; c++) { swap(a[i*3+c], a[piv*3+c]); swap(inv[i*3+c], inv[piv*3+c]); }
            double d = a[i*3+i]; ldet += log(fabs(d)); double id = 1.0 / d;
            for (int c = 0; c < 3; c++) { a[i*3+c] *= id; inv[i*3+c] *= id; }
            for (int r = 0; r < 3; r++) if (r != i) {
                double f = a[r*3+i];
                for (int c = 0; c < 3; c++) { a[r*3+c] -= f * a[i*3+c]; inv[r*3+c] -= f * inv[i*3+c]; }
            }
        }
        return true;
    }

    static bool inv6(const cd A[36], cd inv[36], double& ldet) {
        cd a[36];
        for (int i = 0; i < 36; i++) { a[i] = A[i]; inv[i] = (i % 7 == 0) ? cd(1.0, 0.0) : cd(0.0, 0.0); }
        ldet = 0.0;
        for (int i = 0; i < 6; i++) {
            int piv = i;
            double mx = abs(a[i * 6 + i]);
            for (int r = i + 1; r < 6; r++) if (abs(a[r * 6 + i]) > mx) { mx = abs(a[r * 6 + i]); piv = r; }
            if (mx < 1e-11) return false;
            if (piv != i) for (int c = 0; c < 6; c++) { swap(a[i*6+c], a[piv*6+c]); swap(inv[i*6+c], inv[piv*6+c]); }
            cd d = a[i*6+i]; ldet += log(abs(d)); cd id = cd(1.0, 0.0) / d;
            for (int c = 0; c < 6; c++) { a[i*6+c] *= id; inv[i*6+c] *= id; }
            for (int r = 0; r < 6; r++) if (r != i) {
                cd f = a[r*6+i];
                for (int c = 0; c < 6; c++) { a[r*6+c] -= f * a[i*6+c]; inv[r*6+c] -= f * inv[i*6+c]; }
            }
        }
        return true;
    }

    bool recompute() {
        for (int i = 0; i < 9; i++) M0[i] = 0.0;
        for (int m = 0; m < 8; m++) for (int i = 0; i < 36; i++) Mm[m][i] = cd(0.0, 0.0);
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                double s0 = 0.0;
                for (int k = 0; k < 17; k++) s0 += C[a][b][k];
                M0[a * 3 + b] = s0;
                for (int m = 0; m < 8; m++) {
                    cd sm(0.0, 0.0);
                    for (int k = 0; k < 17; k++) sm += (double)C[a][b][k] * W[m + 1][k];
                    if (P[a][b] == 0) {
                        Mm[m][a * 6 + b] = conj(sm);
                        Mm[m][(a + 3) * 6 + (b + 3)] = sm;
                    } else {
                        Mm[m][a * 6 + (b + 3)] = sm;
                        Mm[m][(a + 3) * 6 + b] = conj(sm);
                    }
                }
            }
        }
        if (!inv3(M0, inv0, ldet0)) return false;
        double sum_ld = ldet0;
        for (int m = 0; m < 8; m++) {
            if (!inv6(Mm[m], invm[m], ldetm[m])) return false;
            sum_ld += ldetm[m];
        }
        total_log10 = sum_ld * INV_LN10;
        return true;
    }

    // Exact O(1) evaluation of delta log10|det| for flipping C[a][b][k] using 2x2 determinant lemma!
    // Updating M_m at (r1, c1) by d1 and (r2, c2) by d2:
    //   det(M + U V^T) / det(M) = det(I_2 + [d1*inv[c1,r1], d1*inv[c1,r2]; d2*inv[c2,r1], d2*inv[c2,r2]])
    //   = (1 + d1*inv[c1,r1])*(1 + d2*inv[c2,r2]) - (d1*d2)*inv[c1,r2]*inv[c2,r1] !!
    // ZERO matrix copies needed to evaluate a trial flip!!
    double eval_flip_dlog10(int a, int b, int k) const {
        double delta = -2.0 * C[a][b][k];
        double den0 = 1.0 + delta * inv0[b * 3 + a];
        if (fabs(den0) < 1e-10) return -1e9;
        double dld = log(fabs(den0));
        int r1 = a, r2 = a + 3;
        int c1 = (P[a][b] == 0) ? b : (b + 3);
        int c2 = (P[a][b] == 0) ? (b + 3) : b;
        for (int m = 0; m < 8; m++) {
            cd d1 = (P[a][b] == 0) ? conj(delta * W[m + 1][k]) : (delta * W[m + 1][k]);
            cd d2 = conj(d1);
            const cd* inv = invm[m];
            cd det2 = (cd(1.0, 0.0) + d1 * inv[c1 * 6 + r1]) * (cd(1.0, 0.0) + d2 * inv[c2 * 6 + r2])
                    - (d1 * d2) * inv[c1 * 6 + r2] * inv[c2 * 6 + r1];
            double ad = abs(det2);
            if (ad < 1e-10) return -1e9;
            dld += log(ad);
        }
        return dld * INV_LN10;
    }

    void apply_flip(int a, int b, int k) {
        double delta = -2.0 * C[a][b][k];
        C[a][b][k] = -C[a][b][k];
        // Update inv0
        double den0 = 1.0 + delta * inv0[b * 3 + a];
        ldet0 += log(fabs(den0));
        double sc0 = delta / den0;
        double col0[3], row0[3];
        for (int i = 0; i < 3; i++) { col0[i] = inv0[i*3 + a] * sc0; row0[i] = inv0[b*3 + i]; }
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) inv0[i*3 + j] -= col0[i] * row0[j];

        int r1 = a, r2 = a + 3;
        int c1 = (P[a][b] == 0) ? b : (b + 3);
        int c2 = (P[a][b] == 0) ? (b + 3) : b;
        double sum_ld = ldet0;
        for (int m = 0; m < 8; m++) {
            cd d1 = (P[a][b] == 0) ? conj(delta * W[m + 1][k]) : (delta * W[m + 1][k]);
            cd d2 = conj(d1);
            cd* inv = invm[m];
            // Rank-2 Woodbury update: inv <- inv - [u1, u2] * K^{-1} * [v1^T; v2^T]
            // where u1 = inv[:, r1], u2 = inv[:, r2], v1 = inv[c1, :], v2 = inv[c2, :]
            // and K = [[1/d1 + inv[c1,r1], inv[c1,r2]], [inv[c2,r1], 1/d2 + inv[c2,r2]]]
            // Even cleaner: M_2 = [[1 + d1*inv[c1,r1], d1*inv[c1,r2]], [d2*inv[c2,r1], 1 + d2*inv[c2,r2]]]
            cd k00 = cd(1.0, 0.0) + d1 * inv[c1 * 6 + r1];
            cd k01 = d1 * inv[c1 * 6 + r2];
            cd k10 = d2 * inv[c2 * 6 + r1];
            cd k11 = cd(1.0, 0.0) + d2 * inv[c2 * 6 + r2];
            cd det2 = k00 * k11 - k01 * k10;
            ldetm[m] += log(abs(det2));
            sum_ld += ldetm[m];
            cd idet = cd(1.0, 0.0) / det2;
            // M_2^{-1} * diag(d1, d2)
            cd q00 = k11 * d1 * idet;
            cd q01 = -k01 * d2 * idet;
            cd q10 = -k10 * d1 * idet;
            cd q11 = k00 * d2 * idet;
            cd u1[6], u2[6], v1[6], v2[6];
            for (int i = 0; i < 6; i++) {
                u1[i] = inv[i * 6 + r1]; u2[i] = inv[i * 6 + r2];
                v1[i] = inv[c1 * 6 + i]; v2[i] = inv[c2 * 6 + i];
            }
            for (int i = 0; i < 6; i++) {
                cd w1 = u1[i] * q00 + u2[i] * q10;
                cd w2 = u1[i] * q01 + u2[i] * q11;
                for (int j = 0; j < 6; j++)
                    inv[i * 6 + j] -= w1 * v1[j] + w2 * v2[j];
            }
        }
        total_log10 = sum_ld * INV_LN10;
    }

    void save_json(const string& path) const {
        ofstream ofs(path);
        ofs << "{\"score\": " << fixed << setprecision(12) << total_log10 << ", \"matrix\": [";
        for (int a = 0; a < 3; a++) {
            for (int i = 0; i < 17; i++) {
                int r = a * 17 + i;
                if (r) ofs << ",";
                ofs << "[";
                for (int b = 0; b < 3; b++) {
                    for (int j = 0; j < 17; j++) {
                        int c = b * 17 + j;
                        if (c) ofs << ",";
                        int k = (P[a][b] == 0) ? ((j - i + 17) % 17) : ((j + i) % 17);
                        ofs << C[a][b][k];
                    }
                }
                ofs << "]";
            }
        }
        ofs << "]}\n";
    }
};

int main(int argc, char** argv) {
    int pat_id = (argc > 1) ? atoi(argv[1]) : 0;
    int restarts = (argc > 2) ? atoi(argv[2]) : 80;
    int steps = (argc > 3) ? atoi(argv[3]) : 300000;
    int seed = (argc > 4) ? atoi(argv[4]) : 1;
    string out_path = (argc > 5) ? argv[5] : "/tmp/mixed3x17_best.json";

    // Distinct F_2-equivalence classes of 3x3 binary patterns (up to row/col perms and rank-1 shifts):
    // 0: rank-2 minimal: single back-circulant [[1,0,0],[0,0,0],[0,0,0]] (actually rank 1? Wait: rank-1 shift adds u_a ^ v_b!
    //    If u=(1,0,0), v=(1,0,0), u_a*v_b = [[1,0,0],[0,0,0],[0,0,0]]! Wait: rank-1 ADDITION over F_2 is (u_a + v_b) mod 2, NOT u_a * v_b!
    //    Adding (u_a + v_b) to 0 gives matrices with all rows equal or complementary!
    //    So [[1,0,0],[0,0,0],[0,0,0]] has F_2-rank 1 as a matrix, which CANNOT be written as u_a XOR v_b!!
    //    Let's check: u_0+v_0=1, u_0+v_1=0, u_1+v_0=0, u_1+v_1=0 -> sum of all 4 = 1 != 0! IMPOSSIBLE!
    //    So [[1,0,0],[0,0,0],[0,0,0]] IS strictly non-equivalent to all-circulant!)
    // 1: [[1,0,0],[0,1,0],[0,0,1]] (diagonal back-circulant, off-diagonal circulant)
    // 2: [[1,1,0],[1,0,0],[0,0,0]] (upper-left triangle back-circulant)
    // 3: [[0,1,1],[1,0,1],[1,1,0]] (circulant diag, back-circulant off-diag -> equivalent to 1 by XORing all with 1!)
    //    Actually there are only 4 inequivalent 3x3 patterns up to row/col perm + XOR(u_a, v_b):
    //    pat 0: 0 ones (pure circulant - reference!)
    //    pat 1: 1 one  [[1,0,0],[0,0,0],[0,0,0]]
    //    pat 2: 2 ones [[1,0,0],[0,1,0],[0,0,0]]
    //    pat 3: 3 ones [[1,0,0],[0,1,0],[0,0,1]]
    const int pats[4][3][3] = {
        {{0,0,0},{0,0,0},{0,0,0}},
        {{1,0,0},{0,0,0},{0,0,0}},
        {{1,0,0},{0,1,0},{0,0,0}},
        {{1,0,0},{0,1,0},{0,0,1}}
    };

    mt19937_64 rng(seed * 1000003ULL + pat_id * 97ULL);
    uniform_real_distribution<double> u01(0.0, 1.0);
    Mixed3x17 sol(pats[pat_id]);

    double global_best = -1e9;
    int bestC[3][3][17];

    for (int r = 0; r < restarts; r++) {
        do {
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    for (int k = 0; k < 17; k++)
                        sol.C[a][b][k] = (rng() & 1) ? 1 : -1;
        } while (!sol.recompute());

        double T_start = 0.08, T_end = 0.0002;
        for (int s = 0; s < steps; s++) {
            double T = T_start * pow(T_end / T_start, (double)s / steps);
            int idx = rng() % 153;
            int a = idx / 51, rem = idx % 51, b = rem / 17, k = rem % 17;
            double dlog = sol.eval_flip_dlog10(a, b, k);
            if (dlog <= -1e8) continue;
            if (dlog >= 0.0 || u01(rng) < exp(dlog / T)) {
                sol.apply_flip(a, b, k);
            }
            if ((s & 8191) == 8191) sol.recompute();
            if (sol.total_log10 > global_best + 1e-11) {
                sol.recompute();
                if (sol.total_log10 > global_best + 1e-11) {
                    global_best = sol.total_log10;
                    memcpy(bestC, sol.C, sizeof(bestC));
                    if (global_best > 43.30) sol.save_json(out_path);
                }
            }
        }
        // Greedy 1-flip polish
        sol.recompute();
        while (true) {
            bool imp = false;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    for (int k = 0; k < 17; k++) {
                        double dlog = sol.eval_flip_dlog10(a, b, k);
                        if (dlog > 1e-10) { sol.apply_flip(a, b, k); imp = true; }
                    }
            if (!imp) break;
        }
        sol.recompute();
        if (sol.total_log10 > global_best) {
            global_best = sol.total_log10;
            memcpy(bestC, sol.C, sizeof(bestC));
            if (global_best > 43.30) sol.save_json(out_path);
        }
    }
    cout << "Mixed3x17 pat=" << pat_id << " seed=" << seed
         << " BEST=" << fixed << setprecision(12) << global_best << endl;
    return 0;
}
