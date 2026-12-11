#include <iostream>
#include <vector>
#include <cmath>
#include <complex>
#include <random>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cstring>

using namespace std;
using cd = complex<double>;

// Open Route #2: 2x25 + 1 with 5x5 Z_5-block-circulant A, B and FREE optimal 101-bit border (u, v, d)!
// M_50 = [[A, B], [-B^T, A^T]] where A, B are 5x5 arrays of 5x5 circulants:
//   A_{a,b}[i, j] = A_arr[a][b][(j - i + 5) % 5]
//   B_{a,b}[i, j] = B_arr[a][b][(j - i + 5) % 5]
//
// In the 5-point DFT along each 5-orbit:
//   Mode m = 0: 10x10 real matrix M0 = [[A0, B0], [-B0^T, A0^T]]
//   Mode m = 1: 10x10 complex matrix M1 = [[A1, B1], [-B1^*, A1^*]]
//   Mode m = 2: 10x10 complex matrix M2 = [[A2, B2], [-B2^*, A2^*]]
//   (Notice: (-B^T)_hat(m) = -(B_hat(m))^* because (B^T)_{a,b}(k) = B_{b,a}(-k)!)
//
// Then M_50^{-1} is ALSO Z_5-block-circulant (10x10x5 real entries!), computed in O(1) by inverting M0, M1, M2!
// And for ANY u in {+-1}^50, alternating maximization (v = sign(M_50^{-1} u), u = sign((M_50^{-1})^T v))
// finds the optimal FREE 101-bit border (u, v, d) with:
//   |det([M_50, u; v^T, d])| = |det(M_50)| * (1 + |v^T M_50^{-1} u|)!!

cd W5[5][5];
void init_w5() {
    const double PI = acos(-1.0);
    for (int m = 0; m < 5; m++)
        for (int k = 0; k < 5; k++) {
            double ang = -2.0 * PI * (m * k % 5) / 5.0;
            W5[m][k] = cd(cos(ang), sin(ang));
        }
}

bool invert_real10(double A[10][10], double inv[10][10], double& ldet) {
    memset(inv, 0, sizeof(double) * 100);
    for (int i = 0; i < 10; i++) inv[i][i] = 1.0;
    ldet = 0.0;
    for (int col = 0; col < 10; col++) {
        int piv = col;
        double mx = fabs(A[col][col]);
        for (int r = col + 1; r < 10; r++) {
            double v = fabs(A[r][col]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-10) return false;
        if (piv != col) {
            for (int j = 0; j < 10; j++) {
                swap(A[col][j], A[piv][j]);
                swap(inv[col][j], inv[piv][j]);
            }
        }
        double d = A[col][col];
        ldet += log(fabs(d));
        double id = 1.0 / d;
        for (int j = 0; j < 10; j++) { A[col][j] *= id; inv[col][j] *= id; }
        for (int r = 0; r < 10; r++) {
            if (r == col) continue;
            double f = A[r][col];
            if (f == 0.0) continue;
            for (int j = 0; j < 10; j++) { A[r][j] -= f * A[col][j]; inv[r][j] -= f * inv[col][j]; }
        }
    }
    return true;
}

bool invert_cmplx10(cd A[10][10], cd inv[10][10], double& ldet) {
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < 10; j++) inv[i][j] = (i == j) ? cd(1, 0) : cd(0, 0);
    ldet = 0.0;
    for (int col = 0; col < 10; col++) {
        int piv = col;
        double mx = abs(A[col][col]);
        for (int r = col + 1; r < 10; r++) {
            double v = abs(A[r][col]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-10) return false;
        if (piv != col) {
            for (int j = 0; j < 10; j++) {
                swap(A[col][j], A[piv][j]);
                swap(inv[col][j], inv[piv][j]);
            }
        }
        cd d = A[col][col];
        ldet += log(abs(d));
        cd id = cd(1.0, 0.0) / d;
        for (int j = 0; j < 10; j++) { A[col][j] *= id; inv[col][j] *= id; }
        for (int r = 0; r < 10; r++) {
            if (r == col) continue;
            cd f = A[r][col];
            if (abs(f) == 0.0) continue;
            for (int j = 0; j < 10; j++) { A[r][j] -= f * A[col][j]; inv[r][j] -= f * inv[col][j]; }
        }
    }
    return true;
}

struct EvalRes {
    double score;
    double ldet50;
    double border_fac;
    int u[50], v[50], d;
};

// Evaluate M_50 = [[A, B], [-B^T, A^T]] with FREE border alternating maximization
EvalRes eval_state(const int A_arr[5][5][5], const int B_arr[5][5][5], bool deep = false) {
    EvalRes res;
    res.score = -1.0;

    // Build M0 (10x10 real), M1 (10x10 cmplx), M2 (10x10 cmplx)
    double M0[10][10], inv0[10][10];
    cd M1[10][10], inv1[10][10], M2[10][10], inv2[10][10];
    for (int a = 0; a < 5; a++) {
        for (int b = 0; b < 5; b++) {
            double sa0 = 0, sb0 = 0;
            cd sa1(0, 0), sb1(0, 0), sa2(0, 0), sb2(0, 0);
            for (int k = 0; k < 5; k++) {
                double av = A_arr[a][b][k], bv = B_arr[a][b][k];
                sa0 += av; sb0 += bv;
                sa1 += av * W5[1][k]; sb1 += bv * W5[1][k];
                sa2 += av * W5[2][k]; sb2 += bv * W5[2][k];
            }
            M0[a][b] = sa0; M0[a][5 + b] = sb0;
            M0[5 + b][a] = -sb0; M0[5 + b][5 + a] = sa0;

            M1[a][b] = sa1; M1[a][5 + b] = sb1;
            M1[5 + b][a] = -conj(sb1); M1[5 + b][5 + a] = conj(sa1);

            M2[a][b] = sa2; M2[a][5 + b] = sb2;
            M2[5 + b][a] = -conj(sb2); M2[5 + b][5 + a] = conj(sa2);
        }
    }

    double ld0, ld1, ld2;
    if (!invert_real10(M0, inv0, ld0)) return res;
    if (!invert_cmplx10(M1, inv1, ld1)) return res;
    if (!invert_cmplx10(M2, inv2, ld2)) return res;

    res.ldet50 = (ld0 + 2.0 * ld1 + 2.0 * ld2) / log(10.0);

    // Reconstruct 10x10x5 real block-circulant inverse Inv[p][q][k]
    double Inv[10][10][5];
    for (int p = 0; p < 10; p++) {
        for (int q = 0; q < 10; q++) {
            double v0 = inv0[p][q];
            cd v1 = inv1[p][q], v2 = inv2[p][q];
            for (int k = 0; k < 5; k++) {
                // inverse DFT: (v0 + 2*Re(v1 * conj(W5[1][k])) + 2*Re(v2 * conj(W5[2][k]))) / 5
                double val = v0 + 2.0 * (v1 * conj(W5[1][k])).real() + 2.0 * (v2 * conj(W5[2][k])).real();
                Inv[p][q][k] = val * 0.2;
            }
        }
    }

    // Find the column of Inv (or Inv^T) with maximum L2 norm as starting vector (approximates top singular vector of M_50^{-1}!)
    double best_c_norm = -1.0;
    int best_q = 0;
    for (int q = 0; q < 10; q++) {
        double n2 = 0.0;
        for (int p = 0; p < 10; p++)
            for (int k = 0; k < 5; k++) n2 += Inv[p][q][k] * Inv[p][q][k];
        if (n2 > best_c_norm) { best_c_norm = n2; best_q = q; }
    }

    auto apply_inv = [&](const int u[50], double y[50]) {
        for (int p = 0; p < 10; p++) {
            for (int i = 0; i < 5; i++) {
                double s = 0.0;
                for (int q = 0; q < 10; q++) {
                    const double* row = Inv[p][q];
                    const int* uq = &u[q * 5];
                    for (int j = 0; j < 5; j++) s += row[(j - i + 5) % 5] * uq[j];
                }
                y[p * 5 + i] = s;
            }
        }
    };
    auto apply_invT = [&](const int v[50], double y[50]) {
        for (int q = 0; q < 10; q++) {
            for (int j = 0; j < 5; j++) {
                double s = 0.0;
                for (int p = 0; p < 10; p++) {
                    const double* row = Inv[p][q];
                    const int* vp = &v[p * 5];
                    for (int i = 0; i < 5; i++) s += row[(j - i + 5) % 5] * vp[i];
                }
                y[q * 5 + j] = s;
            }
        }
    };

    double best_l1 = 0.0;
    int n_starts = deep ? 8 : 2;
    for (int st = 0; st < n_starts; st++) {
        int u[50], v[50];
        double y[50];
        if (st == 0) {
            // Start from sign of column best_q of Inv^T (i.e. row best_q of Inv)
            for (int p = 0; p < 10; p++)
                for (int i = 0; i < 5; i++)
                    v[p * 5 + i] = (Inv[p][best_q][(5 - i) % 5] >= 0) ? 1 : -1;
            apply_invT(v, y);
            for (int i = 0; i < 50; i++) u[i] = (y[i] >= 0) ? 1 : -1;
        } else {
            // Deterministic varied starts using columns of Inv
            int q0 = (best_q + st) % 10;
            for (int p = 0; p < 10; p++)
                for (int i = 0; i < 5; i++)
                    v[p * 5 + i] = (Inv[p][q0][(st + 5 - i) % 5] >= 0) ? 1 : -1;
            apply_invT(v, y);
            for (int i = 0; i < 50; i++) u[i] = (y[i] >= 0) ? 1 : -1;
        }

        int iters = deep ? 6 : 2;
        double l1 = 0.0;
        for (int it = 0; it < iters; it++) {
            apply_inv(u, y);
            l1 = 0.0;
            for (int i = 0; i < 50; i++) {
                v[i] = (y[i] >= 0) ? 1 : -1;
                l1 += fabs(y[i]);
            }
            apply_invT(v, y);
            double l1b = 0.0;
            for (int i = 0; i < 50; i++) {
                u[i] = (y[i] >= 0) ? 1 : -1;
                l1b += fabs(y[i]);
            }
            if (fabs(l1b - l1) < 1e-9) break;
            l1 = l1b;
        }
        if (l1 > best_l1) {
            apply_inv(u, y);
            double dot = 0.0;
            for (int i = 0; i < 50; i++) dot += v[i] * y[i];
            if (fabs(dot) > best_l1) {
                best_l1 = fabs(dot);
                memcpy(res.u, u, sizeof(u));
                memcpy(res.v, v, sizeof(v));
                res.d = (dot >= 0) ? -1 : 1;
            }
        }
    }

    res.border_fac = 1.0 + best_l1;
    res.score = res.ldet50 + log10(res.border_fac);
    return res;
}

void save_json(const int A[5][5][5], const int B[5][5][5], const EvalRes& er, const string& path) {
    ofstream f(path);
    f << "{\"matrix\": [";
    for (int r = 0; r < 51; r++) {
        if (r > 0) f << ",";
        f << "[";
        for (int c = 0; c < 51; c++) {
            if (c > 0) f << ",";
            int val;
            if (r < 25 && c < 25) {
                val = A[r / 5][c / 5][(c % 5 - r % 5 + 5) % 5];
            } else if (r < 25 && c < 50) {
                int c2 = c - 25;
                val = B[r / 5][c2 / 5][(c2 % 5 - r % 5 + 5) % 5];
            } else if (r < 50 && c < 25) {
                int r2 = r - 25;
                val = -B[c / 5][r2 / 5][(r2 % 5 - c % 5 + 5) % 5];
            } else if (r < 50 && c < 50) {
                int r2 = r - 25, c2 = c - 25;
                val = A[c2 / 5][r2 / 5][(r2 % 5 - c2 % 5 + 5) % 5];
            } else if (r < 50 && c == 50) {
                val = er.u[r];
            } else if (r == 50 && c < 50) {
                val = er.v[c];
            } else {
                val = er.d;
            }
            f << val;
        }
        f << "]";
    }
    f << "]}\n";
}

int main(int argc, char** argv) {
    init_w5();
    int sym = (argc > 1) ? atoi(argv[1]) : 1; // 1: symmetric A,B (130 bits), 0: general A,B (250 bits)
    int seed = (argc > 2) ? atoi(argv[2]) : 1;
    int restarts = (argc > 3) ? atoi(argv[3]) : 30;
    int steps = (argc > 4) ? atoi(argv[4]) : 8000;
    string out_path = (argc > 5) ? argv[5] : "/tmp/z5_fb_best.json";

    mt19937_64 rng(seed * 1000003ULL + sym * 997ULL + 314159ULL);
    uniform_real_distribution<double> U(0.0, 1.0);

    double gbest = -1.0;
    int gA[5][5][5], gB[5][5][5];
    EvalRes gER;

    for (int rest = 0; rest < restarts; rest++) {
        int A[5][5][5], B[5][5][5];
        EvalRes cur;
        do {
            for (int a = 0; a < 5; a++)
                for (int b = 0; b < 5; b++)
                    for (int k = 0; k < 5; k++) {
                        A[a][b][k] = (rng() & 1) ? 1 : -1;
                        B[a][b][k] = (rng() & 1) ? 1 : -1;
                    }
            if (sym) {
                for (int a = 0; a < 5; a++)
                    for (int b = a; b < 5; b++)
                        for (int k = 0; k < 5; k++) {
                            A[b][a][(5 - k) % 5] = A[a][b][k];
                            B[b][a][(5 - k) % 5] = B[a][b][k];
                        }
            }
            cur = eval_state(A, B, false);
        } while (cur.score < 0);

        double T0 = 0.18, T1 = 0.0005;
        for (int step = 0; step < steps; step++) {
            double T = T0 * pow(T1 / T0, (double)step / steps);
            int which = rng() & 1;
            int a = rng() % 5, b = rng() % 5, k = rng() % 5;
            auto& M = which ? B : A;
            M[a][b][k] = -M[a][b][k];
            if (sym && !(a == b && k == 0)) M[b][a][(5 - k) % 5] = -M[b][a][(5 - k) % 5];

            EvalRes nxt = eval_state(A, B, false);
            double d = nxt.score - cur.score;
            if (nxt.score > 0 && (d >= 0 || U(rng) < exp(d / T))) {
                cur = nxt;
                if (cur.score > gbest) {
                    EvalRes deep = eval_state(A, B, true);
                    if (deep.score > gbest) {
                        gbest = deep.score;
                        memcpy(gA, A, sizeof(A));
                        memcpy(gB, B, sizeof(B));
                        gER = deep;
                        if (gbest > 43.20) {
                            cout << "sym=" << sym << " seed=" << seed << " rest=" << rest
                                 << " NEW BEST=" << fixed << setprecision(12) << gbest
                                 << " (ldet50=" << setprecision(6) << gER.ldet50
                                 << ", border=" << gER.border_fac << ")" << endl;
                            save_json(gA, gB, gER, out_path);
                        }
                    }
                }
            } else {
                M[a][b][k] = -M[a][b][k];
                if (sym && !(a == b && k == 0)) M[b][a][(5 - k) % 5] = -M[b][a][(5 - k) % 5];
            }
        }
    }
    cout << "DONE sym=" << sym << " seed=" << seed << " BEST=" << fixed << setprecision(12) << gbest
         << " (ldet50=" << setprecision(6) << gER.ldet50 << ", border=" << gER.border_fac << ")" << endl;
    return 0;
}
