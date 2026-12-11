#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <iomanip>
#include <algorithm>

using namespace std;

// Exact 51x51 Gaussian elimination log10|det|
double log10det51(const int M[51][51]) {
    static double A[51][51];
    for (int i = 0; i < 51; i++)
        for (int j = 0; j < 51; j++)
            A[i][j] = (double)M[i][j];
    double ld = 0.0;
    for (int col = 0; col < 51; col++) {
        int piv = col;
        double mx = fabs(A[col][col]);
        for (int r = col + 1; r < 51; r++) {
            double v = fabs(A[r][col]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-11) return -1.0;
        if (piv != col)
            for (int j = col; j < 51; j++) swap(A[col][j], A[piv][j]);
        ld += log(fabs(A[col][col]));
        double id = 1.0 / A[col][col];
        for (int r = col + 1; r < 51; r++) {
            double f = A[r][col] * id;
            for (int j = col + 1; j < 51; j++) A[r][j] -= f * A[col][j];
        }
    }
    return ld / log(10.0);
}

void save_json(const int M[51][51], const string& path) {
    ofstream f(path);
    f << "{\"matrix\": [";
    for (int r = 0; r < 51; r++) {
        if (r > 0) f << ",";
        f << "[";
        for (int c = 0; c < 51; c++) {
            if (c > 0) f << ",";
            f << M[r][c];
        }
        f << "]";
    }
    f << "]}\n";
}

// Mode 0: Goethals-Seidel 4x12 + 3 (4 circulants A,B,C,D of len 12 + U(4x3), V(3x4), D3(3x3) = 81 bits)
void build_gs_4x12(const vector<int>& x, int M[51][51]) {
    const int P = 12;
    auto c = [&](int t, int k) { return x[t * P + ((k % P) + P) % P]; };
    // (C*R)_{i,j} = C_{i, P-1-j} = c((P-1-j - i) mod P)
    // (C^T*R)_{i,j} = C_{P-1-j, i} = c((i - (P-1-j)) mod P) = c((i + j + 1) mod P)
    for (int i = 0; i < P; i++) {
        for (int j = 0; j < P; j++) {
            int a = c(0, j - i);
            int br = c(1, P - 1 - j - i);
            int cr = c(2, P - 1 - j - i);
            int dr = c(3, P - 1 - j - i);
            int btr = c(1, i + j + 1);
            int ctr = c(2, i + j + 1);
            int dtr = c(3, i + j + 1);
            // Row block 0: A, BR, CR, DR
            M[i][j] = a; M[i][12 + j] = br; M[i][24 + j] = cr; M[i][36 + j] = dr;
            // Row block 1: -BR, A, -D^TR, C^TR
            M[12 + i][j] = -br; M[12 + i][12 + j] = a; M[12 + i][24 + j] = -dtr; M[12 + i][36 + j] = ctr;
            // Row block 2: -CR, D^TR, A, -B^TR
            M[24 + i][j] = -cr; M[24 + i][12 + j] = dtr; M[24 + i][24 + j] = a; M[24 + i][36 + j] = -btr;
            // Row block 3: -DR, -C^TR, B^TR, A
            M[36 + i][j] = -dr; M[36 + i][12 + j] = -ctr; M[36 + i][24 + j] = btr; M[36 + i][36 + j] = a;
        }
    }
    int off = 48;
    for (int p = 0; p < 4; p++)
        for (int c_ = 0; c_ < 3; c_++) {
            int val = x[off + p * 3 + c_];
            for (int i = 0; i < P; i++) M[p * P + i][48 + c_] = val;
        }
    off += 12;
    for (int r = 0; r < 3; r++)
        for (int p = 0; p < 4; p++) {
            int val = x[off + r * 4 + p];
            for (int j = 0; j < P; j++) M[48 + r][p * P + j] = val;
        }
    off += 12;
    for (int r = 0; r < 3; r++)
        for (int c_ = 0; c_ < 3; c_++)
            M[48 + r][48 + c_] = x[off + r * 3 + c_];
}

// Mode 1..N: Outer-circulant (or outer-skew-circulant) B x P + R:
//   Block (a, b) = sgn * circ(x[(b-a) mod B])  (if skew=1: flip sign when b < a)
void build_outer_circ(int B, int P, int R, int skew, const vector<int>& x, int M[51][51]) {
    for (int a = 0; a < B; a++) {
        for (int b = 0; b < B; b++) {
            int idx = (b - a + B) % B;
            int sgn = (skew && b < a) ? -1 : 1;
            for (int i = 0; i < P; i++)
                for (int j = 0; j < P; j++)
                    M[a * P + i][b * P + j] = sgn * x[idx * P + ((j - i + P) % P)];
        }
    }
    int off = B * P;
    for (int a = 0; a < B; a++)
        for (int c = 0; c < R; c++) {
            int val = x[off + a * R + c];
            for (int i = 0; i < P; i++) M[a * P + i][B * P + c] = val;
        }
    off += B * R;
    for (int r = 0; r < R; r++)
        for (int b = 0; b < B; b++) {
            int val = x[off + r * B + b];
            for (int j = 0; j < P; j++) M[B * P + r][b * P + j] = val;
        }
    off += R * B;
    for (int r = 0; r < R; r++)
        for (int c = 0; c < R; c++)
            M[B * P + r][B * P + c] = x[off + r * R + c];
}

void run_family(const string& name, int nbits, int mode, int B, int P, int R, int skew, int restarts, int steps, int seed) {
    mt19937_64 rng(seed * 1000003ULL + nbits * 97ULL + mode * 31ULL);
    uniform_real_distribution<double> U(0.0, 1.0);
    double gbest = -1.0;
    vector<int> gx(nbits);
    static int M[51][51];

    auto eval = [&](const vector<int>& x) {
        if (mode == 0) build_gs_4x12(x, M);
        else build_outer_circ(B, P, R, skew, x, M);
        return log10det51(M);
    };

    for (int rest = 0; rest < restarts; rest++) {
        vector<int> x(nbits);
        double cur;
        do {
            for (int i = 0; i < nbits; i++) x[i] = (rng() & 1) ? 1 : -1;
            cur = eval(x);
        } while (cur < 0);

        double T0 = 0.20, T1 = 0.0005;
        for (int step = 0; step < steps; step++) {
            double T = T0 * pow(T1 / T0, (double)step / steps);
            int i = rng() % nbits;
            x[i] = -x[i];
            double nxt = eval(x);
            double d = nxt - cur;
            if (nxt > 0 && (d >= 0 || U(rng) < exp(d / T))) {
                cur = nxt;
                if (cur > gbest) {
                    gbest = cur;
                    gx = x;
                }
            } else {
                x[i] = -x[i];
            }
        }
    }
    cout << setw(22) << left << name << " (bits=" << setw(2) << nbits << ") BEST = "
         << fixed << setprecision(12) << gbest << endl;
    if (gbest > 43.30) {
        eval(gx);
        save_json(M, "/tmp/best_" + name + ".json");
    }
}

int main() {
    run_family("GS_4x12+3",        81, 0, 4, 12, 3, 0, 15, 2500, 1);
    run_family("OC_3x17_skew",     51, 1, 3, 17, 0, 1, 20, 2500, 1);
    run_family("OC_3x17_circ",     51, 1, 3, 17, 0, 0, 20, 2500, 1);
    run_family("OC_3x16+3_skew",   75, 1, 3, 16, 3, 1, 15, 2500, 1);
    run_family("OC_5x10+1_skew",   61, 1, 5, 10, 1, 1, 15, 2500, 1);
    run_family("OC_5x10+1_circ",   61, 1, 5, 10, 1, 0, 15, 2500, 1);
    run_family("OC_7x7+2_skew",    81, 1, 7, 7,  2, 1, 15, 2500, 1);
    run_family("OC_6x8+3_skew",    93, 1, 6, 8,  3, 1, 15, 2500, 1);
    run_family("OC_2x25+1_skew",   55, 1, 2, 25, 1, 1, 15, 2500, 1);
    run_family("OC_2x24+3_skew",   69, 1, 2, 24, 3, 1, 15, 2500, 1);
    return 0;
}
