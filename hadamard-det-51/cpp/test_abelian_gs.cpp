#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <iomanip>
#include <algorithm>

using namespace std;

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

// Group subtraction table: sub_tbl[i][j] = j - i in finite abelian group G,
// add_tbl[i][j] = i + j in G (for Goethals-Seidel back-circulant R: (C*R)_{i,j} = C(i + j)!)
// Notice: for ANY finite abelian group G, let R_{i,j} = delta_{i + j, 0}.
// Then:
//   (A)_{i,j} = a(j - i)
//   (B R)_{i,j} = b(-j - i)
//   (B^T R)_{i,j} = b(i + j)
//   And (A)(B R)^T = sum_k a(k-i) b(-k-j) = sum_u a(u) b(-u - i - j) is SYMMETRIC in (i,j)!
//   So Goethals-Seidel M_48 M_48^T = I_4 x (A A^T + B B^T + C C^T + D D^T) holds for EVERY finite abelian group G!!
//   AND 2-block [[A, B], [-B^T, A^T]] has M M^T = I_2 x (A A^T + B B^T) for EVERY finite abelian group G!!

struct Group {
    int n;
    vector<int> dims;
    vector<vector<int>> diff_tbl; // j - i
    vector<vector<int>> sum_tbl;  // i + j
    vector<vector<int>> negsum_tbl; // -(i + j)

    Group(vector<int> d) : dims(d) {
        n = 1;
        for (int x : d) n *= x;
        diff_tbl.assign(n, vector<int>(n));
        sum_tbl.assign(n, vector<int>(n));
        negsum_tbl.assign(n, vector<int>(n));
        auto decode = [&](int idx) {
            vector<int> v(dims.size());
            for (int k = (int)dims.size() - 1; k >= 0; k--) {
                v[k] = idx % dims[k];
                idx /= dims[k];
            }
            return v;
        };
        auto encode = [&](const vector<int>& v) {
            int idx = 0;
            for (int k = 0; k < (int)dims.size(); k++) idx = idx * dims[k] + v[k];
            return idx;
        };
        for (int i = 0; i < n; i++) {
            auto vi = decode(i);
            for (int j = 0; j < n; j++) {
                auto vj = decode(j);
                vector<int> vd(dims.size()), vs(dims.size()), vn(dims.size());
                for (int k = 0; k < (int)dims.size(); k++) {
                    vd[k] = (vj[k] - vi[k] + dims[k]) % dims[k];
                    vs[k] = (vi[k] + vj[k]) % dims[k];
                    vn[k] = (2 * dims[k] - vi[k] - vj[k]) % dims[k];
                }
                diff_tbl[i][j] = encode(vd);
                sum_tbl[i][j] = encode(vs);
                negsum_tbl[i][j] = encode(vn);
            }
        }
    }
};

// 2-block [[A, B], [-B^T, A^T]] + R-border (51 = 2*n + R)
void build_2block(const Group& G, int R, const vector<int>& x, int M[51][51]) {
    int n = G.n;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            int a = x[G.diff_tbl[i][j]];
            int b = x[n + G.diff_tbl[i][j]];
            int at = x[G.diff_tbl[j][i]];
            int bt = x[n + G.diff_tbl[j][i]];
            M[i][j] = a;       M[i][n + j] = b;
            M[n + i][j] = -bt; M[n + i][n + j] = at;
        }
    }
    int off = 2 * n;
    for (int p = 0; p < 2; p++)
        for (int c = 0; c < R; c++) {
            int val = x[off + p * R + c];
            for (int i = 0; i < n; i++) M[p * n + i][2 * n + c] = val;
        }
    off += 2 * R;
    for (int r = 0; r < R; r++)
        for (int p = 0; p < 2; p++) {
            int val = x[off + r * 2 + p];
            for (int j = 0; j < n; j++) M[2 * n + r][p * n + j] = val;
        }
    off += 2 * R;
    for (int r = 0; r < R; r++)
        for (int c = 0; c < R; c++)
            M[2 * n + r][2 * n + c] = x[off + r * R + c];
}

// 4-block Goethals-Seidel over any abelian group G of order 12 + 3-border (81 bits)
void build_gs4(const Group& G, const vector<int>& x, int M[51][51]) {
    int n = G.n; // 12
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            int a = x[G.diff_tbl[i][j]];
            int br = x[n + G.negsum_tbl[i][j]];
            int cr = x[2*n + G.negsum_tbl[i][j]];
            int dr = x[3*n + G.negsum_tbl[i][j]];
            int btr = x[n + G.sum_tbl[i][j]];
            int ctr = x[2*n + G.sum_tbl[i][j]];
            int dtr = x[3*n + G.sum_tbl[i][j]];
            M[i][j] = a;         M[i][12+j] = br;        M[i][24+j] = cr;        M[i][36+j] = dr;
            M[12+i][j] = -br;    M[12+i][12+j] = a;      M[12+i][24+j] = -dtr;   M[12+i][36+j] = ctr;
            M[24+i][j] = -cr;    M[24+i][12+j] = dtr;    M[24+i][24+j] = a;      M[24+i][36+j] = -btr;
            M[36+i][j] = -dr;    M[36+i][12+j] = -ctr;   M[36+i][24+j] = btr;    M[36+i][36+j] = a;
        }
    }
    int off = 48;
    for (int p = 0; p < 4; p++)
        for (int c = 0; c < 3; c++) {
            int val = x[off + p * 3 + c];
            for (int i = 0; i < n; i++) M[p * n + i][48 + c] = val;
        }
    off += 12;
    for (int r = 0; r < 3; r++)
        for (int p = 0; p < 4; p++) {
            int val = x[off + r * 4 + p];
            for (int j = 0; j < n; j++) M[48 + r][p * n + j] = val;
        }
    off += 12;
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            M[48 + r][48 + c] = x[off + r * 3 + c];
}

void run_test(const string& name, const Group& G, int kind, int R, int restarts, int steps, int seed) {
    int nbits = (kind == 2) ? (2 * G.n + 4 * R + R * R) : (4 * G.n + 24 + 9);
    mt19937_64 rng(seed * 1000003ULL + nbits * 97ULL + kind * 31ULL);
    uniform_real_distribution<double> U(0.0, 1.0);
    double gbest = -1.0;
    vector<int> gx(nbits);
    static int M[51][51];

    auto eval = [&](const vector<int>& x) {
        if (kind == 2) build_2block(G, R, x, M);
        else build_gs4(G, x, M);
        return log10det51(M);
    };

    for (int rest = 0; rest < restarts; rest++) {
        vector<int> x(nbits);
        double cur;
        do {
            for (int i = 0; i < nbits; i++) x[i] = (rng() & 1) ? 1 : -1;
            cur = eval(x);
        } while (cur < 0);

        double T0 = 0.25, T1 = 0.0002;
        for (int step = 0; step < steps; step++) {
            double T = T0 * pow(T1 / T0, (double)step / steps);
            int i = rng() % nbits;
            x[i] = -x[i];
            double nxt = eval(x);
            double d = nxt - cur;
            if (nxt > 0 && (d >= 0 || U(rng) < exp(d / T))) {
                cur = nxt;
                if (cur > gbest) { gbest = cur; gx = x; }
            } else {
                x[i] = -x[i];
            }
        }
    }
    cout << setw(24) << left << name << " (bits=" << setw(2) << nbits << ") BEST = "
         << fixed << setprecision(12) << gbest << endl;
    if (gbest > 43.25) {
        eval(gx);
        save_json(M, "/tmp/abel_" + name + ".json");
    }
}

int main() {
    run_test("2x25+1_Z25",        Group({25}),       2, 1, 25, 4000, 1);
    run_test("2x25+1_Z5xZ5",      Group({5, 5}),     2, 1, 40, 5000, 1);
    run_test("2x24+3_Z24",        Group({24}),       2, 3, 25, 4000, 1);
    run_test("2x24+3_Z2xZ12",     Group({2, 12}),    2, 3, 25, 4000, 1);
    run_test("2x24+3_Z2xZ2xZ6",   Group({2, 2, 6}),  2, 3, 25, 4000, 1);
    run_test("GS_4x12+3_Z2xZ6",   Group({2, 6}),     4, 3, 30, 5000, 1);
    return 0;
}
