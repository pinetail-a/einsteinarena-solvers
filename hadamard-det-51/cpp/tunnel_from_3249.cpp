#include <bits/stdc++.h>
using namespace std;

// Unrestricted 51x51 Sherman-Morrison Tunneling / Ruin-and-Recreate solver
// initialized from Pigeonlabs #3249 (exact world record 43.34108292115729).
// Tests escaping the 4-row/4-col rigid basin via:
//   1. k-bit kick (k in {6, 8, 10, 12, 16, 24, 36}) + SA/greedy SM polish
//   2. 5..8-row ruin-and-recreate + SM polish
//   3. 1-bit + 2-bit-same-row + row-sign/block moves in full 51x51 space

const int N = 51;
const double INV_LN10 = 1.0 / log(10.0);

struct Mat51 {
    int8_t A[N][N];
    double inv[N][N];
    double ln_det;

    bool recompute() {
        double M[N][N], I[N][N];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                M[i][j] = (double)A[i][j];
                I[i][j] = (i == j) ? 1.0 : 0.0;
            }
        double ld = 0.0;
        for (int col = 0; col < N; ++col) {
            int piv = col;
            double mx = fabs(M[col][col]);
            for (int r = col + 1; r < N; ++r) {
                double v = fabs(M[r][col]);
                if (v > mx) { mx = v; piv = r; }
            }
            if (mx < 1e-11) return false;
            if (piv != col) {
                for (int c = 0; c < N; ++c) {
                    swap(M[col][c], M[piv][c]);
                    swap(I[col][c], I[piv][c]);
                }
            }
            double d = M[col][col];
            ld += log(fabs(d));
            double id = 1.0 / d;
            for (int c = 0; c < N; ++c) { M[col][c] *= id; I[col][c] *= id; }
            for (int r = 0; r < N; ++r) {
                if (r == col) continue;
                double f = M[r][col];
                if (f == 0.0) continue;
                for (int c = 0; c < N; ++c) { M[r][c] -= f * M[col][c]; I[r][c] -= f * I[col][c]; }
            }
        }
        memcpy(inv, I, sizeof(I));
        ln_det = ld;
        return true;
    }

    inline double eval_flip(int r, int c) const {
        double delta = -2.0 * A[r][c];
        double denom = 1.0 + delta * inv[c][r];
        if (fabs(denom) < 1e-11) return -1e9;
        return log(fabs(denom));
    }

    inline void apply_flip(int r, int c) {
        double delta = -2.0 * A[r][c];
        double denom = 1.0 + delta * inv[c][r];
        A[r][c] = -A[r][c];
        ln_det += log(fabs(denom));
        double coef = delta / denom;
        double col_r[N], row_c[N];
        for (int i = 0; i < N; ++i) col_r[i] = inv[i][r];
        for (int j = 0; j < N; ++j) row_c[j] = inv[c][j];
        for (int i = 0; i < N; ++i) {
            double ci = coef * col_r[i];
            double* dst = inv[i];
            for (int j = 0; j < N; ++j) dst[j] -= ci * row_c[j];
        }
    }

    // Steepest-ascent greedy 1-flip polish until local optimum
    void greedy_polish() {
        int acc = 0;
        while (true) {
            double best_d = 1e-12;
            int br = -1, bc = -1;
            for (int r = 0; r < N; ++r) {
                for (int c = 0; c < N; ++c) {
                    double d = eval_flip(r, c);
                    if (d > best_d) { best_d = d; br = r; bc = c; }
                }
            }
            if (br < 0) break;
            apply_flip(br, bc);
            if (++acc % 200 == 0) recompute();
        }
    }

    void save_json(const string& path) const {
        ofstream out(path);
        out << "{\"matrix\":[\n";
        for (int i = 0; i < N; ++i) {
            out << "[";
            for (int j = 0; j < N; ++j) out << (int)A[i][j] << (j + 1 < N ? "," : "");
            out << "]" << (i + 1 < N ? ",\n" : "\n");
        }
        out << "]}\n";
    }
};

void build_3249(Mat51& M) {
    int masks[3][3] = {
        {5245, 130614, 8915},
        {128610, 95367, 125419},
        {2123, 90449, 126529}
    };
    for (int br = 0; br < 3; ++br)
        for (int bc = 0; bc < 3; ++bc) {
            int m = masks[br][bc];
            for (int r = 0; r < 17; ++r)
                for (int c = 0; c < 17; ++c) {
                    int bit = (c - r + 17) % 17;
                    M.A[br * 17 + r][bc * 17 + c] = ((m >> bit) & 1) ? -1 : 1;
                }
        }
    assert(M.recompute());
}

int main(int argc, char** argv) {
    double max_sec = (argc >= 2) ? atof(argv[1]) : 25.0;
    uint64_t seed = (argc >= 3) ? stoull(argv[2]) : 20261211ULL;

    Mat51 base;
    build_3249(base);
    double base_sc = base.ln_det * INV_LN10;
    cout << fixed << setprecision(12) << "Loaded #3249: score = " << base_sc << endl;

    double best_sc = base_sc;
    Mat51 best_M = base;
    double best_other_sc = -1.0; // best distinct local opt != base_sc

    mt19937_64 rng(seed);
    uniform_real_distribution<double> uni(0.0, 1.0);
    auto t0 = chrono::steady_clock::now();

    int trials = 0, distinct_high = 0;
    while (chrono::duration<double>(chrono::steady_clock::now() - t0).count() < max_sec) {
        ++trials;
        Mat51 cur = base;
        int mode = trials % 4;

        if (mode == 0) {
            // Random k-bit kick (k in 6..28)
            int k = 6 + (rng() % 23);
            for (int t = 0; t < k; ++t) {
                int r = rng() % N, c = rng() % N;
                cur.A[r][c] = -cur.A[r][c];
            }
        } else if (mode == 1) {
            // 5..8-row partial ruin (flip ~30-50% of entries in 5..8 chosen rows)
            int nrows = 5 + (rng() % 4);
            vector<int> rows(N); iota(rows.begin(), rows.end(), 0);
            shuffle(rows.begin(), rows.end(), rng);
            for (int i = 0; i < nrows; ++i) {
                int r = rows[i];
                for (int c = 0; c < N; ++c)
                    if ((rng() % 100) < 35) cur.A[r][c] = -cur.A[r][c];
            }
        } else if (mode == 2) {
            // 5..7-row + 5..7-col submatrix flip/kick
            int kr = 5 + (rng() % 3), kc = 5 + (rng() % 3);
            vector<int> rows(N), cols(N);
            iota(rows.begin(), rows.end(), 0); iota(cols.begin(), cols.end(), 0);
            shuffle(rows.begin(), rows.end(), rng); shuffle(cols.begin(), cols.end(), rng);
            for (int i = 0; i < kr; ++i)
                for (int j = 0; j < kc; ++j)
                    if (rng() & 1) cur.A[rows[i]][cols[j]] = -cur.A[rows[i]][cols[j]];
        } else {
            // Short heated SA walk from #3249 then cool + greedy polish
            int steps = 1500;
            double T0 = 0.08, T1 = 0.0005;
            int acc = 0;
            for (int s = 0; s < steps; ++s) {
                double T = T0 * pow(T1 / T0, (double)s / steps);
                int r = rng() % N, c = rng() % N;
                double d = cur.eval_flip(r, c);
                if (d > -1e8 && (d >= 0.0 || uni(rng) < exp(d / T))) {
                    cur.apply_flip(r, c);
                    if (++acc % 250 == 0) cur.recompute();
                }
            }
        }

        if (!cur.recompute()) continue;

        // Short SA anneal + greedy polish
        int sa_steps = 800;
        double T0 = 0.03, T1 = 0.0002;
        int acc = 0;
        for (int s = 0; s < sa_steps; ++s) {
            double T = T0 * pow(T1 / T0, (double)s / sa_steps);
            int r = rng() % N, c = rng() % N;
            double d = cur.eval_flip(r, c);
            if (d > -1e8 && (d >= 0.0 || uni(rng) < exp(d / T))) {
                cur.apply_flip(r, c);
                if (++acc % 250 == 0) cur.recompute();
            }
        }
        cur.recompute();
        cur.greedy_polish();
        cur.recompute();

        double sc = cur.ln_det * INV_LN10;
        if (sc > best_sc + 1e-10) {
            best_sc = sc;
            best_M = cur;
            best_M.save_json("/tmp/new_wr_51.json");
            cout << "!!! WORLD RECORD BROKEN !!! trial=" << trials
                 << " mode=" << mode << " score=" << sc << endl;
        } else if (fabs(sc - base_sc) > 1e-7 && sc > best_other_sc) {
            best_other_sc = sc;
            if (sc > 43.30) ++distinct_high;
            cout << "[trial=" << trials << " mode=" << mode << "] best distinct basin = " << sc << endl;
        }
    }

    cout << "DONE trials=" << trials << " best_sc=" << best_sc
         << " best_distinct_basin=" << best_other_sc << endl;
    return 0;
}
