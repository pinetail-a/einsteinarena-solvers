#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <iomanip>
#include <algorithm>

using namespace std;

// Fast Goethals-Seidel 4x12 + 3 SA maximizing log10|det(X)|
// Border modes:
//   bmode=0: U, V constant on each 12-block (81 bits total)
//   bmode=1: U, V periodic with period 6 (2 per 12-block -> 48 + 24 + 24 + 9 = 105 bits)
//   bmode=2: U, V periodic with period 4 (3 per 12-block -> 48 + 36 + 36 + 9 = 129 bits)
//   bmode=3: U, V periodic with period 3 (4 per 12-block -> 48 + 48 + 48 + 9 = 153 bits)
//   bmode=4: U, V completely free (48 + 144 + 144 + 9 = 345 bits)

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

void build_gs(int bmode, const vector<int>& x, int M[51][51]) {
    const int P = 12;
    auto c = [&](int t, int k) { return x[t * P + ((k % P) + P) % P]; };
    for (int i = 0; i < P; i++) {
        for (int j = 0; j < P; j++) {
            int a = c(0, j - i);
            int br = c(1, P - 1 - j - i);
            int cr = c(2, P - 1 - j - i);
            int dr = c(3, P - 1 - j - i);
            int btr = c(1, i + j + 1);
            int ctr = c(2, i + j + 1);
            int dtr = c(3, i + j + 1);
            M[i][j] = a;       M[i][12 + j] = br;       M[i][24 + j] = cr;       M[i][36 + j] = dr;
            M[12 + i][j] = -br; M[12 + i][12 + j] = a;  M[12 + i][24 + j] = -dtr; M[12 + i][36 + j] = ctr;
            M[24 + i][j] = -cr; M[24 + i][12 + j] = dtr; M[24 + i][24 + j] = a;  M[24 + i][36 + j] = -btr;
            M[36 + i][j] = -dr; M[36 + i][12 + j] = -ctr; M[36 + i][24 + j] = btr; M[36 + i][36 + j] = a;
        }
    }
    int k_per = (bmode == 0) ? 1 : (bmode == 1 ? 2 : (bmode == 2 ? 3 : (bmode == 3 ? 4 : 12)));
    int off = 48;
    for (int p = 0; p < 4; p++)
        for (int i = 0; i < P; i++)
            for (int c_ = 0; c_ < 3; c_++)
                M[p * P + i][48 + c_] = x[off + (p * k_per + (i % k_per)) * 3 + c_];
    off += 4 * k_per * 3;
    for (int r = 0; r < 3; r++)
        for (int p = 0; p < 4; p++)
            for (int j = 0; j < P; j++)
                M[48 + r][p * P + j] = x[off + r * (4 * k_per) + p * k_per + (j % k_per)];
    off += 3 * 4 * k_per;
    for (int r = 0; r < 3; r++)
        for (int c_ = 0; c_ < 3; c_++)
            M[48 + r][48 + c_] = x[off + r * 3 + c_];
}

int main(int argc, char** argv) {
    int bmode = (argc > 1) ? atoi(argv[1]) : 0;
    int seed = (argc > 2) ? atoi(argv[2]) : 1;
    int restarts = (argc > 3) ? atoi(argv[3]) : 30;
    int steps = (argc > 4) ? atoi(argv[4]) : 12000;
    string out_path = (argc > 5) ? argv[5] : "/tmp/gs_best.json";

    int k_per = (bmode == 0) ? 1 : (bmode == 1 ? 2 : (bmode == 2 ? 3 : (bmode == 3 ? 4 : 12)));
    int nbits = 48 + 2 * (4 * k_per * 3) + 9;

    mt19937_64 rng(seed * 1000003ULL + bmode * 997ULL + 12345ULL);
    uniform_real_distribution<double> U(0.0, 1.0);

    double gbest = -1.0;
    vector<int> gx(nbits);
    static int M[51][51];

    for (int rest = 0; rest < restarts; rest++) {
        vector<int> x(nbits);
        double cur;
        do {
            for (int i = 0; i < nbits; i++) x[i] = (rng() & 1) ? 1 : -1;
            build_gs(bmode, x, M);
            cur = log10det51(M);
        } while (cur < 0);

        double T0 = 0.25, T1 = 0.0002;
        for (int step = 0; step < steps; step++) {
            double T = T0 * pow(T1 / T0, (double)step / steps);
            int i = rng() % nbits;
            x[i] = -x[i];
            build_gs(bmode, x, M);
            double nxt = log10det51(M);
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
    build_gs(bmode, gx, M);
    save_json(M, out_path);
    cout << "bmode=" << bmode << " (bits=" << nbits << ") seed=" << seed
         << " BEST = " << fixed << setprecision(12) << gbest << endl;
    return 0;
}
