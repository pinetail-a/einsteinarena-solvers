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

// Open Route #2: 2x25 + 1 over Z_5 x Z_5 with FREE optimal border (u, v, d)!
// M_50 = [[A, B], [-B^T, A^T]] where A, B are Z_5 x Z_5-circulant (50 bits total!).
//
// In 2D 5x5 DFT basis:
//   Mode (p, q) in {0..4}^2 has 2x2 block:
//     [ a_hat(p,q)       b_hat(p,q)      ]
//     [ -conj(b_hat)     conj(a_hat)     ]
//   with determinant lam(p,q) = |a_hat(p,q)|^2 + |b_hat(p,q)|^2!
//   Note: lam(p,q) == lam(-p,-q) (conjugate pairs), so there are 12 pairs + (0,0).
//   det(M_50) = prod_{p,q} lam(p,q)  (actually sqrt of det(M_50 M_50^T) = prod_{p,q} lam(p,q)!).
//
// Exact inverse M_50^{-1}:
//   Since M_50^{-1} = [[A', B'], [-B'^T, A'^T]] where in 2D DFT:
//     a'_hat(p,q) = conj(a_hat(p,q)) / lam(p,q)
//     b'_hat(p,q) = -b_hat(p,q) / lam(p,q)
//   we can compute M_50^{-1} in O(25) via inverse 2D 5x5 DFT!!
//
// And for ANY u in {+-1}^50, the EXACT optimal (v, d) in {+-1}^51 gives:
//   |det([M_50, u; v^T, d])| = |det(M_50)| * (1 + ||M_50^{-1} u||_1)!!
// Even better: alternating maximization on (u, v) for fixed M_50:
//   Start with u = sign(min-singular-vector) or random u;
//   Repeat: v = sign(M_50^{-1} u), u = sign((M_50^{-1})^T v)  (5 iterations -> exact local max of ||M_50^{-1} u||_1!)

cd W5[5][5];
void init_w5() {
    const double PI = acos(-1.0);
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++) {
            double ang = -2.0 * PI * (i * j % 5) / 5.0;
            W5[i][j] = cd(cos(ang), sin(ang));
        }
}

void dft2d(const double in[25], cd out[25]) {
    cd tmp[5][5];
    for (int r = 0; r < 5; r++)
        for (int q = 0; q < 5; q++) {
            cd s(0, 0);
            for (int c = 0; c < 5; c++) s += in[r * 5 + c] * W5[q][c];
            tmp[r][q] = s;
        }
    for (int p = 0; p < 5; p++)
        for (int q = 0; q < 5; q++) {
            cd s(0, 0);
            for (int r = 0; r < 5; r++) s += tmp[r][q] * W5[p][r];
            out[p * 5 + q] = s;
        }
}

void idft2d_real(const cd in[25], double out[25]) {
    cd tmp[5][5];
    for (int r = 0; r < 5; r++)
        for (int c = 0; c < 5; c++) {
            cd s(0, 0);
            for (int q = 0; q < 5; q++) s += in[r * 5 + q] * conj(W5[q][c]);
            tmp[r][c] = s;
        }
    for (int r = 0; r < 5; r++)
        for (int c = 0; c < 5; c++) {
            cd s(0, 0);
            for (int p = 0; p < 5; p++) s += tmp[p][c] * conj(W5[p][r]);
            out[r * 5 + c] = s.real() / 25.0;
        }
}

// Compute fast upper-bound / exact score of (A, B) with optimal border (u, v, d)!
// Fast proxy during SA: log10|det(M_50)| + log10(1 + max_col_L1(M_50^{-1}) * ?)
// Wait: we can do 3-step alternating maximization on 4 starting vectors in ~15 microseconds!
// Even faster: during SA, evaluate log10|det(M_50)| + log10(1 + best_single_mode_L1)!
// Wait: what IS the best border for a near-singular mode (p*, q*)?
//   u_0 = Re(W5[p*, r] * W5[q*, c] * e^{i theta})!
//   If we compute M_50^{-1} (50 reals: a_inv[25], b_inv[25]), then M_50^{-1} * u is a 50-vector!

struct EvalRes {
    double score;
    double ldet50;
    double border_fac;
    int u[50], v[50], d;
};

// Apply M_50^{-1} (represented by a_inv[25], b_inv[25]) to u[50] -> y[50]
// M_50^{-1} = [[A', B'], [-B'^T, A'^T]] where A'_{i,j} = a_inv[j - i], B'_{i,j} = b_inv[j - i]
int sub25[25][25];
void init_sub25() {
    for (int i = 0; i < 25; i++) {
        int r1 = i / 5, c1 = i % 5;
        for (int j = 0; j < 25; j++) {
            int r2 = j / 5, c2 = j % 5;
            sub25[i][j] = ((r2 - r1 + 5) % 5) * 5 + ((c2 - c1 + 5) % 5);
        }
    }
}

void matvec_inv(const double ai[25], const double bi[25], const int u[50], double y[50]) {
    for (int i = 0; i < 25; i++) {
        double s0 = 0.0, s1 = 0.0;
        for (int j = 0; j < 25; j++) {
            int d1 = sub25[i][j];
            int d2 = sub25[j][i];
            s0 += ai[d1] * u[j] + bi[d1] * u[25 + j];
            s1 += -bi[d2] * u[j] + ai[d2] * u[25 + j];
        }
        y[i] = s0;
        y[25 + i] = s1;
    }
}

void matvec_invT(const double ai[25], const double bi[25], const int v[50], double y[50]) {
    for (int j = 0; j < 25; j++) {
        double s0 = 0.0, s1 = 0.0;
        for (int i = 0; i < 25; i++) {
            int d1 = sub25[i][j];
            int d2 = sub25[j][i];
            s0 += ai[d1] * v[i] - bi[d2] * v[25 + i];
            s1 += bi[d1] * v[i] + ai[d2] * v[25 + i];
        }
        y[j] = s0;
        y[25 + j] = s1;
    }
}

EvalRes eval_full(const int A[25], const int B[25], bool deep = false) {
    EvalRes res;
    res.score = -1.0;
    double a_d[25], b_d[25];
    for (int i = 0; i < 25; i++) { a_d[i] = A[i]; b_d[i] = B[i]; }
    cd ah[25], bh[25];
    dft2d(a_d, ah);
    dft2d(b_d, bh);

    double ldet = 0.0;
    double min_lam = 1e18;
    int min_idx = 0;
    cd aih[25], bih[25];
    for (int k = 0; k < 25; k++) {
        double lam = norm(ah[k]) + norm(bh[k]);
        if (lam < 1e-9) return res; // singular M_50 (we handle rank-49 separately if needed)
        if (lam < min_lam) { min_lam = lam; min_idx = k; }
        ldet += log(lam);
        aih[k] = conj(ah[k]) / lam;
        bih[k] = -bh[k] / lam;
    }
    res.ldet50 = ldet / log(10.0);

    double ai[25], bi[25];
    idft2d_real(aih, ai);
    idft2d_real(bih, bi);

    // Quick alternating maximization starting from the min_lam Fourier mode!
    int p = min_idx / 5, q = min_idx % 5;
    double best_l1 = 0.0;
    int n_starts = deep ? 12 : 2;
    const double PI = acos(-1.0);
    for (int st = 0; st < n_starts; st++) {
        int u[50], v[50];
        double y[50];
        if (st == 0 && min_idx == 0) {
            // Constant mode: try [1..1, 1..1] and [1..1, -1..-1]
            for (int i = 0; i < 25; i++) { u[i] = 1; u[25 + i] = 1; }
        } else {
            double phase = (st * PI) / n_starts;
            for (int i = 0; i < 25; i++) {
                int r = i / 5, c = i % 5;
                double ang = 2.0 * PI * (p * r + q * c) / 5.0 + phase;
                u[i] = (cos(ang) >= 0) ? 1 : -1;
                u[25 + i] = (sin(ang) >= 0) ? 1 : -1;
            }
        }
        int iters = deep ? 8 : 3;
        double l1 = 0.0;
        for (int it = 0; it < iters; it++) {
            matvec_inv(ai, bi, u, y);
            l1 = 0.0;
            for (int i = 0; i < 50; i++) {
                v[i] = (y[i] >= 0) ? 1 : -1;
                l1 += fabs(y[i]);
            }
            matvec_invT(ai, bi, v, y);
            double l1_b = 0.0;
            for (int i = 0; i < 50; i++) {
                u[i] = (y[i] >= 0) ? 1 : -1;
                l1_b += fabs(y[i]);
            }
            if (fabs(l1_b - l1) < 1e-10) break;
            l1 = l1_b;
        }
        if (l1 > best_l1) {
            best_l1 = l1;
            for (int i = 0; i < 50; i++) { res.u[i] = u[i]; res.v[i] = v[i]; }
            // Check sign of v^T M_50^{-1} u
            matvec_inv(ai, bi, res.u, y);
            double dot = 0.0;
            for (int i = 0; i < 50; i++) dot += res.v[i] * y[i];
            res.d = (dot >= 0) ? -1 : 1;
            best_l1 = fabs(dot);
        }
    }
    res.border_fac = 1.0 + best_l1;
    res.score = res.ldet50 + log10(res.border_fac);
    return res;
}

void save_json(const int A[25], const int B[25], const EvalRes& er, const string& path) {
    ofstream f(path);
    f << "{\"matrix\": [";
    for (int r = 0; r < 51; r++) {
        if (r > 0) f << ",";
        f << "[";
        for (int c = 0; c < 51; c++) {
            if (c > 0) f << ",";
            int val;
            if (r < 25 && c < 25) val = A[sub25[r][c]];
            else if (r < 25 && c < 50) val = B[sub25[r][c - 25]];
            else if (r < 50 && c < 25) val = -B[sub25[c][r - 25]];
            else if (r < 50 && c < 50) val = A[sub25[c - 25][r - 25]];
            else if (r < 50 && c == 50) val = er.u[r];
            else if (r == 50 && c < 50) val = er.v[c];
            else val = er.d;
            f << val;
        }
        f << "]";
    }
    f << "]}\n";
}

int main(int argc, char** argv) {
    init_w5();
    init_sub25();
    int seed = (argc > 1) ? atoi(argv[1]) : 1;
    int restarts = (argc > 2) ? atoi(argv[2]) : 80;
    int steps = (argc > 3) ? atoi(argv[3]) : 8000;
    string out_path = (argc > 4) ? argv[4] : "/tmp/z5xz5_best.json";

    mt19937_64 rng(seed * 1000003ULL + 777777ULL);
    uniform_real_distribution<double> U(0.0, 1.0);

    double gbest = -1.0;
    int gA[25], gB[25];
    EvalRes gER;

    for (int rest = 0; rest < restarts; rest++) {
        int A[25], B[25];
        EvalRes cur;
        do {
            for (int i = 0; i < 25; i++) {
                A[i] = (rng() & 1) ? 1 : -1;
                B[i] = (rng() & 1) ? 1 : -1;
            }
            cur = eval_full(A, B, false);
        } while (cur.score < 0);

        double T0 = 0.20, T1 = 0.0005;
        for (int step = 0; step < steps; step++) {
            double T = T0 * pow(T1 / T0, (double)step / steps);
            int idx = rng() % 50;
            if (idx < 25) A[idx] = -A[idx]; else B[idx - 25] = -B[idx - 25];
            EvalRes nxt = eval_full(A, B, false);
            double d = nxt.score - cur.score;
            if (nxt.score > 0 && (d >= 0 || U(rng) < exp(d / T))) {
                cur = nxt;
                if (cur.score > gbest) {
                    EvalRes deep = eval_full(A, B, true);
                    if (deep.score > gbest) {
                        gbest = deep.score;
                        memcpy(gA, A, sizeof(A));
                        memcpy(gB, B, sizeof(B));
                        gER = deep;
                        if (gbest > 43.28) {
                            cout << "seed=" << seed << " rest=" << rest
                                 << " NEW BEST=" << fixed << setprecision(12) << gbest
                                 << " (ldet50=" << setprecision(6) << gER.ldet50
                                 << ", border=" << gER.border_fac << ")" << endl;
                            save_json(gA, gB, gER, out_path);
                        }
                    }
                }
            } else {
                if (idx < 25) A[idx] = -A[idx]; else B[idx - 25] = -B[idx - 25];
            }
        }
    }
    cout << "DONE seed=" << seed << " GLOBAL BEST=" << fixed << setprecision(12) << gbest
         << " (ldet50=" << setprecision(6) << gER.ldet50 << ", border=" << gER.border_fac << ")" << endl;
    return 0;
}
