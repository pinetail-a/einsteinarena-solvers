#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

// Reuse Mat51 from solve_cofactor_lns.cpp by including its core? Better: standalone clean ILS!
constexpr int N = 51;
constexpr double INV_LN10 = 0.43429448190325182765;
constexpr double WR = 43.34108292115729;

struct RNG {
    uint64_t s;
    RNG(uint64_t seed) : s(seed ? seed : 88172645463325252ULL) {}
    inline uint64_t next_u64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline double next_f() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline int next_int(int n) { return (int)(next_u64() % (uint64_t)n); }
};

struct Mat51 {
    int8_t A[N][N];
    double inv[N][N];
    double ln_det;

    bool rebuild() {
        double M[N][N], I[N][N];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) { M[i][j] = A[i][j]; I[i][j] = (i == j) ? 1.0 : 0.0; }
        double ld = 0.0;
        for (int col = 0; col < N; ++col) {
            int piv = col; double best = fabs(M[col][col]);
            for (int r = col + 1; r < N; ++r) if (fabs(M[r][col]) > best) { best = fabs(M[r][col]); piv = r; }
            if (best < 1e-12) return false;
            if (piv != col) {
                for (int c = col; c < N; ++c) swap(M[col][c], M[piv][c]);
                for (int c = 0; c < N; ++c) swap(I[col][c], I[piv][c]);
            }
            ld += log(fabs(M[col][col]));
            double d = 1.0 / M[col][col];
            for (int c = col; c < N; ++c) M[col][c] *= d;
            for (int c = 0; c < N; ++c) I[col][c] *= d;
            for (int r = 0; r < N; ++r) {
                if (r == col || M[r][col] == 0.0) continue;
                double f = M[r][col];
                for (int c = col; c < N; ++c) M[r][c] -= f * M[col][c];
                for (int c = 0; c < N; ++c) I[r][c] -= f * I[col][c];
            }
        }
        memcpy(inv, I, sizeof(I));
        ln_det = ld;
        return true;
    }

    double score() const { return ln_det * INV_LN10; }
    void transpose() {
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j) { swap(A[i][j], A[j][i]); swap(inv[i][j], inv[j][i]); }
    }

    int polish_1flip() {
        int flips = 0;
        while (true) {
            bool imp = false;
            for (int r = 0; r < N; ++r)
                for (int c = 0; c < N; ++c) {
                    double d = -2.0 * A[r][c];
                    double g = 1.0 + d * inv[c][r];
                    if (fabs(g) > 1.0 + 1e-9) {
                        A[r][c] = -A[r][c];
                        double coef = d / g;
                        double cr[N], rc[N];
                        for (int k = 0; k < N; ++k) { cr[k] = inv[k][r]; rc[k] = inv[c][k]; }
                        for (int a = 0; a < N; ++a) {
                            double fa = coef * cr[a];
                            for (int b = 0; b < N; ++b) inv[a][b] -= fa * rc[b];
                        }
                        ln_det += log(fabs(g));
                        ++flips; imp = true;
                    }
                }
            if (!imp) break;
            rebuild();
        }
        return flips;
    }

    int exact_1row_sweep() {
        int mv = 0;
        for (int r = 0; r < N; ++r) {
            double v = 0.0;
            for (int j = 0; j < N; ++j) v += fabs(inv[j][r]);
            if (v > 1.0 + 1e-8) {
                for (int j = 0; j < N; ++j) A[r][j] = (inv[j][r] >= 0.0) ? 1 : -1;
                rebuild(); ++mv;
            }
        }
        return mv;
    }

    bool exact_2row_pair(int r1, int r2) {
        double w1[N], w2[N];
        for (int j = 0; j < N; ++j) { w1[j] = inv[j][r1]; w2[j] = inv[j][r2]; }
        struct Item { double ang; int j; };
        Item items[N];
        double vx = 0.0, vy = 0.0;
        int8_t cur_r[N];
        for (int j = 0; j < N; ++j) {
            double x = w1[j], y = w2[j];
            int sgn = 1;
            if (y < 0.0 || (y == 0.0 && x < 0.0)) { x = -x; y = -y; sgn = -1; }
            items[j] = {atan2(y, x), j};
            cur_r[j] = (int8_t)sgn;
            vx += sgn * w1[j]; vy += sgn * w2[j];
        }
        sort(items, items + N, [](const Item& a, const Item& b) { return a.ang < b.ang; });
        double zx[N], zy[N];
        int8_t verts[N][N];
        for (int k = 0; k < N; ++k) {
            zx[k] = vx; zy[k] = vy; memcpy(verts[k], cur_r, N);
            int j = items[k].j; cur_r[j] = -cur_r[j];
            vx += 2.0 * cur_r[j] * w1[j]; vy += 2.0 * cur_r[j] * w2[j];
        }
        double best_det = 1.0 + 1e-7; int ba = -1, bb = -1;
        for (int a = 0; a < N; ++a)
            for (int b = a + 1; b < N; ++b) {
                double d = fabs(zx[a] * zy[b] - zy[a] * zx[b]);
                if (d > best_det) { best_det = d; ba = a; bb = b; }
            }
        if (ba >= 0) {
            memcpy(A[r1], verts[ba], N); memcpy(A[r2], verts[bb], N);
            rebuild(); return true;
        }
        return false;
    }

    void full_local_opt() {
        while (true) {
            double before = score();
            exact_1row_sweep();
            for (int r1 = 0; r1 < N; ++r1)
                for (int r2 = r1 + 1; r2 < N; ++r2) exact_2row_pair(r1, r2);
            polish_1flip();
            transpose();
            exact_1row_sweep();
            for (int r1 = 0; r1 < N; ++r1)
                for (int r2 = r1 + 1; r2 < N; ++r2) exact_2row_pair(r1, r2);
            polish_1flip();
            transpose();
            if (score() <= before + 1e-7) break;
        }
    }
};

int main() {
    auto t0 = chrono::steady_clock::now();
    double global_best = -1e9;
    #pragma omp parallel for schedule(static)
    for (int tid = 0; tid < 2; ++tid) {
        RNG rng(7777777ULL + tid * 1000003ULL);
        Mat51 cur;
        do {
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) cur.A[i][j] = (rng.next_u64() & 1) ? 1 : -1;
        } while (!cur.rebuild());
        cur.full_local_opt();
        Mat51 best = cur;
        for (int iter = 0; iter < 60; ++iter) {
            Mat51 cand = best;
            // Ruin 3..5 random rows (flip ~30% bits in those rows) + recreate via exact 1-row/2-row zonotope!
            int kr = 3 + rng.next_int(3);
            if (iter & 1) cand.transpose();
            for (int m = 0; m < kr; ++m) {
                int r = rng.next_int(N);
                for (int j = 0; j < N; ++j) if (rng.next_int(3) == 0) cand.A[r][j] = -cand.A[r][j];
            }
            if (iter & 1) cand.transpose();
            if (!cand.rebuild()) continue;
            cand.full_local_opt();
            if (cand.score() > best.score() + 1e-8) best = cand;
        }
        #pragma omp critical
        {
            cout << fixed << setprecision(12) << "Thread " << tid << " ILS best = " << best.score()
                 << " (vs 1-flip 42.5951: +" << setprecision(4) << (best.score() - 42.5951) << ")\n" << flush;
            if (best.score() > global_best) global_best = best.score();
        }
    }
    cout << fixed << setprecision(12) << "Global ILS Cofactor-LNS best = " << global_best
         << " (t=" << setprecision(2) << chrono::duration<double>(chrono::steady_clock::now() - t0).count() << "s)\n";
    return 0;
}
