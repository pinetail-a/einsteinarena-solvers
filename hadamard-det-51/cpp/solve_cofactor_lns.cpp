#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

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
            for (int j = 0; j < N; ++j) {
                M[i][j] = (double)A[i][j];
                I[i][j] = (i == j) ? 1.0 : 0.0;
            }
        double ld = 0.0;
        for (int col = 0; col < N; ++col) {
            int piv = col;
            double best = fabs(M[col][col]);
            for (int r = col + 1; r < N; ++r)
                if (fabs(M[r][col]) > best) { best = fabs(M[r][col]); piv = r; }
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
            for (int j = i + 1; j < N; ++j) {
                swap(A[i][j], A[j][i]);
                swap(inv[i][j], inv[j][i]);
            }
    }

    // 1-flip greedy polish
    int polish_1flip() {
        int flips = 0;
        while (true) {
            bool imp = false;
            for (int r = 0; r < N; ++r) {
                for (int c = 0; c < N; ++c) {
                    double delta = -2.0 * A[r][c];
                    double g = 1.0 + delta * inv[c][r];
                    if (fabs(g) > 1.0 + 1e-9) {
                        A[r][c] = -A[r][c];
                        double coef = delta / g;
                        double col_r[N], row_c[N];
                        for (int k = 0; k < N; ++k) { col_r[k] = inv[k][r]; row_c[k] = inv[c][k]; }
                        for (int a = 0; a < N; ++a) {
                            double fa = coef * col_r[a];
                            for (int b = 0; b < N; ++b) inv[a][b] -= fa * row_c[b];
                        }
                        ln_det += log(fabs(g));
                        ++flips; imp = true;
                    }
                }
            }
            if (!imp) break;
            rebuild();
        }
        return flips;
    }

    // Exact 1-row replacement sweep over all 51 rows (exact global max over 2^51!)
    int exact_1row_sweep() {
        int moves = 0;
        for (int r = 0; r < N; ++r) {
            double val = 0.0;
            for (int j = 0; j < N; ++j) val += fabs(inv[j][r]);
            if (val > 1.0 + 1e-8) {
                for (int j = 0; j < N; ++j) A[r][j] = (inv[j][r] >= 0.0) ? 1 : -1;
                rebuild();
                ++moves;
            }
        }
        return moves;
    }

    // Exact 2-row zonotope maximization over ALL 2^102 pairs for a given pair (r1, r2)!
    // W = [inv[:, r1], inv[:, r2]] (51 x 2).
    // The 51 zonotope vertices (up to sign) are obtained by sorting angles atan2(w2, w1) in [0, pi).
    bool exact_2row_pair(int r1, int r2) {
        double w1[N], w2[N];
        for (int j = 0; j < N; ++j) { w1[j] = inv[j][r1]; w2[j] = inv[j][r2]; }

        // Compute critical angles where cos(t)*w1 + sin(t)*w2 = 0 => tan(t) = -w1/w2
        // Actually even cleaner: normal vector (cos t, sin t) crosses perpendicular to (w1[j], w2[j]).
        // For each j, let vector v_j = (w1[j], w2[j]). Flip sign if v_j.y < 0 (or y==0 && x<0) so all v_j in upper half-plane!
        // Then as angle sweeps [0, pi), the set of positive dot products flips at each v_j in sorted angle order!
        struct Item { double ang; int j; int sgn; };
        Item items[N];
        double vx = 0.0, vy = 0.0;
        int8_t cur_r[N];
        for (int j = 0; j < N; ++j) {
            double x = w1[j], y = w2[j];
            int sgn = 1;
            if (y < 0.0 || (y == 0.0 && x < 0.0)) { x = -x; y = -y; sgn = -1; }
            items[j] = {atan2(y, x), j, sgn};
            // At theta = -eps (just below 0, i.e., direction (1, -eps)):
            // dot((1, -eps), (x, y)) = x - eps*y > 0 iff x > 0 (or x == 0 && y < 0, impossible here)
            // Actually just start with direction (0, 1) (angle pi/2): all upper-half-plane vectors have dot >= 0!
            // Let's sweep direction d(phi) = (-sin phi, cos phi) for phi in [0, pi):
            // dot(d(phi), (x, y)) = -x sin phi + y cos phi > 0 iff atan2(y, x) > phi!
            // So at phi = 0-, ALL sgn*v_j have dot > 0!
            cur_r[j] = (int8_t)sgn;
            vx += sgn * w1[j];
            vy += sgn * w2[j];
        }
        sort(items, items + N, [](const Item& a, const Item& b) { return a.ang < b.ang; });

        // Collect all 51 extreme zonotope vertices (zx[k], zy[k]) and their corresponding binary vectors!
        double zx[N], zy[N];
        int8_t verts[N][N];
        for (int k = 0; k < N; ++k) {
            zx[k] = vx; zy[k] = vy;
            memcpy(verts[k], cur_r, N);
            // Flip item k
            int j = items[k].j;
            cur_r[j] = -cur_r[j];
            vx += 2.0 * cur_r[j] * w1[j];
            vy += 2.0 * cur_r[j] * w2[j];
        }

        // Exact max |det| = max_{a < b} |zx[a]*zy[b] - zy[a]*zx[b]| over all 51*50/2 = 1275 pairs!
        double best_det = 1.0 + 1e-7;
        int best_a = -1, best_b = -1;
        for (int a = 0; a < N; ++a) {
            double xa = zx[a], ya = zy[a];
            for (int b = a + 1; b < N; ++b) {
                double d = fabs(xa * zy[b] - ya * zx[b]);
                if (d > best_det) {
                    best_det = d;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        if (best_a >= 0) {
            memcpy(A[r1], verts[best_a], N);
            memcpy(A[r2], verts[best_b], N);
            rebuild();
            return true;
        }
        return false;
    }

    // Exact 2-row sweep over ALL C(51, 2) = 1275 pairs!
    int exact_2row_all_pairs() {
        int moves = 0;
        for (int r1 = 0; r1 < N; ++r1) {
            for (int r2 = r1 + 1; r2 < N; ++r2) {
                if (exact_2row_pair(r1, r2)) ++moves;
            }
        }
        return moves;
    }

    // k-row alternating exact cofactor projection (k <= 12)
    // Given k row indices S[0..k-1], maximize |det(R * W)| over R in {-1,+1}^{k x 51}
    bool krow_cofactor_opt(const vector<int>& S, int n_starts, RNG& rng, double accept_ratio = 1.0 + 1e-7) {
        int k = S.size();
        double W[N][12];
        for (int j = 0; j < N; ++j)
            for (int a = 0; a < k; ++a) W[j][a] = inv[j][S[a]];

        double best_det = accept_ratio;
        int8_t best_R[12][N];
        bool found = false;

        auto det_and_inv = [&](double M[12][12], double Minv[12][12]) -> double {
            double T[12][12];
            for (int i = 0; i < k; ++i)
                for (int j = 0; j < k; ++j) {
                    T[i][j] = M[i][j];
                    Minv[i][j] = (i == j) ? 1.0 : 0.0;
                }
            double det = 1.0;
            for (int col = 0; col < k; ++col) {
                int piv = col;
                double mx = fabs(T[col][col]);
                for (int r = col + 1; r < k; ++r)
                    if (fabs(T[r][col]) > mx) { mx = fabs(T[r][col]); piv = r; }
                if (mx < 1e-12) return 0.0;
                if (piv != col) {
                    for (int c = col; c < k; ++c) swap(T[col][c], T[piv][c]);
                    for (int c = 0; c < k; ++c) swap(Minv[col][c], Minv[piv][c]);
                    det = -det;
                }
                det *= T[col][col];
                double d = 1.0 / T[col][col];
                for (int c = col; c < k; ++c) T[col][c] *= d;
                for (int c = 0; c < k; ++c) Minv[col][c] *= d;
                for (int r = 0; r < k; ++r) {
                    if (r == col || T[r][col] == 0.0) continue;
                    double f = T[r][col];
                    for (int c = col; c < k; ++c) T[r][c] -= f * T[col][c];
                    for (int c = 0; c < k; ++c) Minv[r][c] -= f * Minv[col][c];
                }
            }
            return fabs(det);
        };

        for (int st = 0; st < n_starts; ++st) {
            int8_t R[12][N];
            if (st == 0) {
                // Perturbed current rows
                for (int a = 0; a < k; ++a)
                    for (int j = 0; j < N; ++j)
                        R[a][j] = (rng.next_int(5) == 0) ? -A[S[a]][j] : A[S[a]][j];
            } else {
                // Random orthogonal-ish start via sign of random linear combination of W columns!
                for (int a = 0; a < k; ++a) {
                    double coef[12];
                    for (int b = 0; b < k; ++b) coef[b] = rng.next_f() - 0.5;
                    for (int j = 0; j < N; ++j) {
                        double s = 0.0;
                        for (int b = 0; b < k; ++b) s += W[j][b] * coef[b];
                        R[a][j] = (s >= 0.0) ? 1 : -1;
                    }
                }
            }

            double M[12][12], Minv[12][12];
            for (int a = 0; a < k; ++a)
                for (int b = 0; b < k; ++b) {
                    double s = 0.0;
                    for (int j = 0; j < N; ++j) s += R[a][j] * W[j][b];
                    M[a][b] = s;
                }
            double cur_det = det_and_inv(M, Minv);
            if (cur_det < 1e-10) continue;

            for (int iter = 0; iter < 15; ++iter) {
                bool imp = false;
                for (int a = 0; a < k; ++a) {
                    // Optimal row a = sign(W * Minv[:, a])!
                    double new_m[12] = {};
                    int8_t new_r[N];
                    double ratio = 0.0;
                    for (int j = 0; j < N; ++j) {
                        double v = 0.0;
                        for (int b = 0; b < k; ++b) v += W[j][b] * Minv[b][a];
                        new_r[j] = (v >= 0.0) ? 1 : -1;
                        ratio += fabs(v);
                    }
                    if (ratio > 1.0 + 1e-7) {
                        memcpy(R[a], new_r, N);
                        for (int b = 0; b < k; ++b) {
                            double s = 0.0;
                            for (int j = 0; j < N; ++j) s += R[a][j] * W[j][b];
                            M[a][b] = s;
                        }
                        cur_det = det_and_inv(M, Minv);
                        imp = true;
                    }
                }
                if (!imp) break;
            }
            if (cur_det > best_det) {
                best_det = cur_det;
                memcpy(best_R, R, sizeof(R));
                found = true;
            }
        }
        if (found) {
            for (int a = 0; a < k; ++a) memcpy(A[S[a]], best_R[a], N);
            rebuild();
            return true;
        }
        return false;
    }
};

bool load_matrix_51(const string& path, Mat51& M) {
    ifstream fin(path);
    if (!fin) return false;
    int v;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            if (!(fin >> v)) return false;
            M.A[i][j] = (int8_t)v;
        }
    return M.rebuild();
}

int main() {
    auto t0 = chrono::steady_clock::now();

    // =========================================================================
    // TEST 1: Exact k-Row / k-Col Cofactor-Projection LNS on 2x25+1 (43.288056)
    // =========================================================================
    {
        Mat51 M;
        if (load_matrix_51("mat_2x25_p1.txt", M)) {
            cout << fixed << setprecision(12) << "=== TEST 1: Cofactor-LNS on 2x25+1 (start=" << M.score() << ") ===\n" << flush;
            int r1 = M.exact_1row_sweep();
            int r2 = M.exact_2row_all_pairs();
            M.transpose();
            int c1 = M.exact_1row_sweep();
            int c2 = M.exact_2row_all_pairs();
            M.transpose();
            cout << "  Exact 1-row/col & ALL 1275 2-row/col pairs: moves=(" << r1 << "," << r2 << "," << c1 << "," << c2
                 << "), score=" << M.score() << "\n" << flush;

            // Now try random k in {3, 4, 5, 6, 8} row & col subsets (2000 trials)!
            RNG rng(123456ULL);
            int kmoves = 0;
            vector<int> idx(N); iota(idx.begin(), idx.end(), 0);
            for (int tr = 0; tr < 1500; ++tr) {
                int k = (tr % 5 == 0) ? 3 : (tr % 5 == 1) ? 4 : (tr % 5 == 2) ? 5 : (tr % 5 == 3) ? 6 : 8;
                if (tr & 1) M.transpose();
                for (int i = 0; i < k; ++i) swap(idx[i], idx[i + rng.next_int(N - i)]);
                vector<int> S(idx.begin(), idx.begin() + k);
                if (M.krow_cofactor_opt(S, 12, rng)) {
                    ++kmoves;
                    M.polish_1flip();
                    cout << "  [IMPROVED!] tr=" << tr << " k=" << k << " score=" << M.score() << "\n" << flush;
                }
                if (tr & 1) M.transpose();
            }
            cout << "  After 1500 k-row/col cofactor trials (k=3..8): kmoves=" << kmoves << ", final=" << M.score() << "\n\n" << flush;
        }
    }

    // =========================================================================
    // TEST 2: Fresh Random 51x51 Exact Cofactor-Projection LNS (8 parallel starts!)
    // =========================================================================
    cout << "=== TEST 2: Fresh Random 51x51 Exact Cofactor-LNS (8 starts) ===\n" << flush;
    double best_fresh = -1e9;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int seed_i = 0; seed_i < 8; ++seed_i) {
        RNG rng(9999991ULL + seed_i * 100003ULL);
        Mat51 M;
        do {
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    M.A[i][j] = (rng.next_u64() & 1) ? 1 : -1;
        } while (!M.rebuild());

        vector<int> idx(N); iota(idx.begin(), idx.end(), 0);
        // Phase A: Alternating 1-row, 2-row, 1-flip, and k-row cofactor sweeps!
        for (int round = 0; round < 20; ++round) {
            double before = M.score();
            M.exact_1row_sweep();
            M.exact_2row_all_pairs();
            M.polish_1flip();
            M.transpose();
            M.exact_1row_sweep();
            M.exact_2row_all_pairs();
            M.polish_1flip();
            M.transpose();
            // k-row cofactor bursts
            for (int tr = 0; tr < 120; ++tr) {
                int k = (tr % 4 == 0) ? 3 : (tr % 4 == 1) ? 4 : (tr % 4 == 2) ? 6 : 8;
                if (tr & 1) M.transpose();
                for (int i = 0; i < k; ++i) swap(idx[i], idx[i + rng.next_int(N - i)]);
                vector<int> S(idx.begin(), idx.begin() + k);
                M.krow_cofactor_opt(S, 10, rng);
                if (tr & 1) M.transpose();
            }
            M.polish_1flip();
            if (M.score() <= before + 1e-8) break;
        }
        #pragma omp critical
        {
            cout << fixed << setprecision(12) << "  Fresh start #" << seed_i << ": score=" << M.score()
                 << " (vs 1-flip baseline 42.5951: +" << setprecision(4) << (M.score() - 42.5951) << ")\n" << flush;
            if (M.score() > best_fresh) best_fresh = M.score();
        }
    }
    double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << fixed << setprecision(12) << "Best fresh Cofactor-LNS: " << best_fresh
         << " (total time=" << setprecision(2) << el << "s)\n";
    return 0;
}
