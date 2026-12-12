#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <random>
#include <iomanip>
#include <map>
#include <cassert>
#include <chrono>
#include <omp.h>

using namespace std;

static const int N = 51;
static const double INV_LN10 = 1.0 / log(10.0);

struct Mat51 {
    int8_t A[N][N];
    double invA[N][N];
    double ln_det;

    bool recompute() {
        double M[N][2 * N];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                M[i][j] = (double)A[i][j];
                M[i][N + j] = (i == j) ? 1.0 : 0.0;
            }
        double ld = 0.0;
        for (int i = 0; i < N; ++i) {
            int piv = i;
            double mx = fabs(M[i][i]);
            for (int r = i + 1; r < N; ++r)
                if (fabs(M[r][i]) > mx) { mx = fabs(M[r][i]); piv = r; }
            if (mx < 1e-12) return false;
            if (piv != i)
                for (int c = 0; c < 2 * N; ++c) swap(M[i][c], M[piv][c]);
            ld += log(mx);
            double inv_p = 1.0 / M[i][i];
            for (int c = 0; c < 2 * N; ++c) M[i][c] *= inv_p;
            for (int r = 0; r < N; ++r) {
                if (r == i) continue;
                double f = M[r][i];
                if (f != 0.0)
                    for (int c = 0; c < 2 * N; ++c) M[r][c] -= f * M[i][c];
            }
        }
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) invA[i][j] = M[i][N + j];
        ln_det = ld;
        return true;
    }

    double score() const { return ln_det * INV_LN10; }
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

// Exact 2D Zonotope maximization: max_{r1, r2 in {-1,+1}^N} |det([r1.u, r1.v; r2.u, r2.v])|
// Returns best ratio, and also second-best non-trivial ratio (ratio < 1 - 1e-9 or > 1 + 1e-9)
struct Zono2Result {
    double best_ratio;
    int8_t r1[N], r2[N];
};

Zono2Result exact_2row_zonotope(const double u[N], const double v[N]) {
    // Points p_j = (u_j, v_j) in R^2.
    // Optimal r1, r2 are sign(a*u_j + b*v_j) for directions (a,b) orthogonal to each p_j (and midpoints).
    // Specifically, max |det( [x1, y1; x2, y2] )| over the 2D zonotope Z = sum [-p_j, p_j]
    // is achieved at vertices of Z!
    // There are at most 2*N = 102 vertices of Z, enumerated by sorting angles of p_j in [0, pi).
    struct Item {
        double ang;
        double x, y;
        int idx;
        int sgn; // +1 if original p_j in [0, pi), -1 if negated
    };
    Item items[N];
    int m = 0;
    for (int j = 0; j < N; ++j) {
        double x = u[j], y = v[j];
        int s = 1;
        if (y < 0.0 || (y == 0.0 && x < 0.0)) { x = -x; y = -y; s = -1; }
        double ang = atan2(y, x); // in [0, pi)
        items[m++] = {ang, x, y, j, s};
    }
    sort(items, items + m, [](const Item& a, const Item& b) { return a.ang < b.ang; });

    // Sweep angle: initial vertex V[0] = sum_{k=0..m-1} (x_k, y_k)
    // Flipping item k in order gives vertices V[0..m-1] (and -V[0..m-1] by symmetry)
    double vx[N], vy[N];
    double sx = 0.0, sy = 0.0;
    for (int k = 0; k < m; ++k) { sx += items[k].x; sy += items[k].y; }
    for (int k = 0; k < m; ++k) {
        vx[k] = sx;
        vy[k] = sy;
        sx -= 2.0 * items[k].x;
        sy -= 2.0 * items[k].y;
    }

    double best = 0.0;
    int bi = 0, bj = 1;
    for (int i = 0; i < m; ++i) {
        double xi = vx[i], yi = vy[i];
        for (int j = i + 1; j < m; ++j) {
            double area = fabs(xi * vy[j] - yi * vx[j]);
            if (area > best) { best = area; bi = i; bj = j; }
        }
    }

    Zono2Result res;
    res.best_ratio = best;
    for (int k = 0; k < m; ++k) {
        int s1 = (k < bi) ? -1 : 1;
        int s2 = (k < bj) ? -1 : 1;
        res.r1[items[k].idx] = (int8_t)(s1 * items[k].sgn);
        res.r2[items[k].idx] = (int8_t)(s2 * items[k].sgn);
    }
    return res;
}

// Compute |det(M)| for small k x k matrix (k <= 10)
double det_small(const double* M_in, int k) {
    double M[10][10];
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) M[i][j] = M_in[i * k + j];
    double d = 1.0;
    for (int i = 0; i < k; ++i) {
        int piv = i;
        double mx = fabs(M[i][i]);
        for (int r = i + 1; r < k; ++r)
            if (fabs(M[r][i]) > mx) { mx = fabs(M[r][i]); piv = r; }
        if (mx < 1e-14) return 0.0;
        if (piv != i) {
            for (int c = i; c < k; ++c) swap(M[i][c], M[piv][c]);
        }
        d *= mx;
        double inv_p = 1.0 / M[i][i];
        for (int r = i + 1; r < k; ++r) {
            double f = M[r][i] * inv_p;
            for (int c = i + 1; c < k; ++c) M[r][c] -= f * M[i][c];
        }
    }
    return d;
}

// Exact k-row cofactor projection LNS on W (N x k): maximize |det(R * W)| over R in {-1,+1}^{k x N}
double solve_k_cofactor(const double W[N][10], int k, int8_t R_best[10][N], int n_starts, uint64_t seed) {
    mt19937_64 rng(seed);
    double global_best = 0.0;

    for (int st = 0; st < n_starts; ++st) {
        int8_t R[10][N];
        if (st == 0) {
            // Start from sign of W^T (greedy orthogonalized)
            for (int i = 0; i < k; ++i)
                for (int j = 0; j < N; ++j) R[i][j] = (W[j][i] >= 0.0) ? 1 : -1;
        } else {
            // Random hyperplane projections in R^k
            for (int i = 0; i < k; ++i) {
                double dir[10];
                for (int c = 0; c < k; ++c) dir[c] = normal_distribution<double>(0.0, 1.0)(rng);
                for (int j = 0; j < N; ++j) {
                    double s = 0.0;
                    for (int c = 0; c < k; ++c) s += dir[c] * W[j][c];
                    R[i][j] = (s >= 0.0) ? 1 : -1;
                }
            }
        }

        // Compute C = R * W (k x k)
        double C[10][10];
        auto recompute_C = [&]() {
            for (int i = 0; i < k; ++i)
                for (int c = 0; c < k; ++c) {
                    double s = 0.0;
                    for (int j = 0; j < N; ++j) s += R[i][j] * W[j][c];
                    C[i][c] = s;
                }
        };
        recompute_C();

        // Coordinate ascent: exact 1-row replacement + exact 2-row zonotope replacement inside R
        for (int iter = 0; iter < 15; ++iter) {
            bool improved = false;
            // Exact 1-row replacement for each row i of R
            for (int i = 0; i < k; ++i) {
                // Cofactor vector of row i in C: cofactor_c = (-1)^(i+c) det(C_{-i, -c})
                double cof[10];
                for (int c = 0; c < k; ++c) {
                    double sub[100];
                    int sr = 0;
                    for (int r = 0; r < k; ++r) {
                        if (r == i) continue;
                        int sc = 0;
                        for (int cc = 0; cc < k; ++cc) {
                            if (cc == c) continue;
                            sub[sr * (k - 1) + sc] = C[r][cc];
                            sc++;
                        }
                        sr++;
                    }
                    double d_sub = (k == 1) ? 1.0 : det_small(sub, k - 1);
                    // Need signed determinant for exact cofactor!
                    // Actually let's compute exact signed cofactor via LU with sign!
                    (void)d_sub;
                }
                // Let's compute exact signed inverse of C (or perturbation if singular)
                double M[10][20];
                for (int r = 0; r < k; ++r)
                    for (int c = 0; c < k; ++c) {
                        M[r][c] = C[r][c] + ((r == c) ? 1e-12 : 0.0);
                        M[r][k + c] = (r == c) ? 1.0 : 0.0;
                    }
                bool ok = true;
                for (int p = 0; p < k; ++p) {
                    int piv = p;
                    double mx = fabs(M[p][p]);
                    for (int r = p + 1; r < k; ++r)
                        if (fabs(M[r][p]) > mx) { mx = fabs(M[r][p]); piv = r; }
                    if (mx < 1e-13) { ok = false; break; }
                    if (piv != p)
                        for (int c = 0; c < 2 * k; ++c) swap(M[p][c], M[piv][c]);
                    double ip = 1.0 / M[p][p];
                    for (int c = 0; c < 2 * k; ++c) M[p][c] *= ip;
                    for (int r = 0; r < k; ++r) {
                        if (r == p) continue;
                        double f = M[r][p];
                        for (int c = 0; c < 2 * k; ++c) M[r][c] -= f * M[p][c];
                    }
                }
                if (!ok) {
                    // random kick
                    for (int j = 0; j < N; ++j) R[i][j] = (rng() & 1) ? 1 : -1;
                    recompute_C();
                    continue;
                }
                // Column i of C^{-1} is proportional to cofactor of row i!
                double old_dot = 0.0, new_dot = 0.0;
                int8_t new_row[N];
                for (int j = 0; j < N; ++j) {
                    double v = 0.0;
                    for (int c = 0; c < k; ++c) v += W[j][c] * M[c][k + i];
                    old_dot += R[i][j] * v;
                    new_row[j] = (v >= 0.0) ? 1 : -1;
                    new_dot += fabs(v);
                }
                if (new_dot > fabs(old_dot) * (1.0 + 1e-11)) {
                    memcpy(R[i], new_row, N);
                    for (int c = 0; c < k; ++c) {
                        double s = 0.0;
                        for (int j = 0; j < N; ++j) s += R[i][j] * W[j][c];
                        C[i][c] = s;
                    }
                    improved = true;
                }
            }
            // Exact 2-row zonotope move on pairs (i1, i2) of R
            if (!improved && k >= 2) {
                double M[10][20];
                for (int r = 0; r < k; ++r)
                    for (int c = 0; c < k; ++c) {
                        M[r][c] = C[r][c];
                        M[r][k + c] = (r == c) ? 1.0 : 0.0;
                    }
                bool ok = true;
                for (int p = 0; p < k; ++p) {
                    int piv = p;
                    double mx = fabs(M[p][p]);
                    for (int r = p + 1; r < k; ++r)
                        if (fabs(M[r][p]) > mx) { mx = fabs(M[r][p]); piv = r; }
                    if (mx < 1e-13) { ok = false; break; }
                    if (piv != p)
                        for (int c = 0; c < 2 * k; ++c) swap(M[p][c], M[piv][c]);
                    double ip = 1.0 / M[p][p];
                    for (int c = 0; c < 2 * k; ++c) M[p][c] *= ip;
                    for (int r = 0; r < k; ++r) {
                        if (r == p) continue;
                        double f = M[r][p];
                        for (int c = 0; c < 2 * k; ++c) M[r][c] -= f * M[p][c];
                    }
                }
                if (ok) {
                    for (int i1 = 0; i1 < k && !improved; ++i1) {
                        for (int i2 = i1 + 1; i2 < k && !improved; ++i2) {
                            double u[N], v[N];
                            for (int j = 0; j < N; ++j) {
                                double su = 0.0, sv = 0.0;
                                for (int c = 0; c < k; ++c) {
                                    su += W[j][c] * M[c][k + i1];
                                    sv += W[j][c] * M[c][k + i2];
                                }
                                u[j] = su; v[j] = sv;
                            }
                            auto z = exact_2row_zonotope(u, v);
                            if (z.best_ratio > 1.0 + 1e-10) {
                                memcpy(R[i1], z.r1, N);
                                memcpy(R[i2], z.r2, N);
                                recompute_C();
                                improved = true;
                            }
                        }
                    }
                }
            }
            if (!improved) break;
        }

        double flat[100];
        for (int i = 0; i < k; ++i)
            for (int c = 0; c < k; ++c) flat[i * k + c] = C[i][c];
        double val = det_small(flat, k);
        if (val > global_best) {
            global_best = val;
            memcpy(R_best, R, sizeof(R));
        }
    }
    return global_best;
}

int main() {
    auto t0 = chrono::steady_clock::now();
    Mat51 M;
    build_3249(M);
    cout << fixed << setprecision(14);
    cout << "=== Exp C: Exact Dissection & LNS on World Record #3249 (3x17) ===" << endl;
    cout << "Verified #3249 log10|det| = " << M.score() << endl;

    // 1. Gram Matrix Dissection: G = A * A^T and G_col = A^T * A
    map<int, int> hist_all, hist_diag_blk, hist_off_blk;
    map<int, int> hist_col_all;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            int g = 0, gc = 0;
            for (int k = 0; k < N; ++k) {
                g += M.A[i][k] * M.A[j][k];
                gc += M.A[k][i] * M.A[k][j];
            }
            hist_all[g]++;
            hist_col_all[gc]++;
            if (i / 17 == j / 17) hist_diag_blk[g]++;
            else hist_off_blk[g]++;
        }
    }
    cout << "\n[Gram G = A*A^T off-diagonal distribution (1275 pairs)]" << endl;
    cout << "  All pairs:    ";
    for (auto& kv : hist_all) cout << "(" << kv.first << ": " << kv.second << ") ";
    cout << "\n  Within 17-blk:";
    for (auto& kv : hist_diag_blk) cout << "(" << kv.first << ": " << kv.second << ") ";
    cout << "\n  Cross 17-blk: ";
    for (auto& kv : hist_off_blk) cout << "(" << kv.first << ": " << kv.second << ") ";
    cout << "\n  Col-Gram A^TA:";
    for (auto& kv : hist_col_all) cout << "(" << kv.first << ": " << kv.second << ") ";
    cout << endl;

    // Also print Gram block first rows (since G is 3x3 block circulant of size 17!)
    cout << "\n[First row of each 17x17 block of G = A*A^T]" << endl;
    for (int bi = 0; bi < 3; ++bi) {
        for (int bj = bi; bj < 3; ++bj) {
            cout << "  G(" << bi << "," << bj << ")[0,:]: ";
            for (int c = 0; c < 17; ++c) {
                int g = 0;
                for (int k = 0; k < N; ++k) g += M.A[bi * 17][k] * M.A[bj * 17 + c][k];
                cout << setw(3) << g << " ";
            }
            cout << endl;
        }
    }

    // 2. Exact 1-Row & 1-Col check
    double max_1row = 0.0, max_1col = 0.0;
    for (int i = 0; i < N; ++i) {
        double sr = 0.0, sc = 0.0;
        for (int j = 0; j < N; ++j) {
            sr += fabs(M.invA[j][i]);
            sc += fabs(M.invA[i][j]);
        }
        max_1row = max(max_1row, sr);
        max_1col = max(max_1col, sc);
    }
    cout << "\n[Exact 1-Row & 1-Col Global Check]" << endl;
    cout << "  max 1-row ratio = " << setprecision(12) << max_1row
         << ", max 1-col ratio = " << max_1col << endl;

    // 3. Exact 2-Row Zonotope (all 1275 row pairs) & Exact 2-Col Zonotope (all 1275 col pairs)
    double max_2row = 0.0, max_2col = 0.0;
    int imp_2row = 0, imp_2col = 0;
    #pragma omp parallel for schedule(dynamic) reduction(max:max_2row,max_2col) reduction(+:imp_2row,imp_2col)
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double u[N], v[N];
            for (int c = 0; c < N; ++c) { u[c] = M.invA[c][i]; v[c] = M.invA[c][j]; }
            auto zr = exact_2row_zonotope(u, v);
            if (zr.best_ratio > max_2row) max_2row = zr.best_ratio;
            if (zr.best_ratio > 1.0 + 1e-9) imp_2row++;

            for (int r = 0; r < N; ++r) { u[r] = M.invA[i][r]; v[r] = M.invA[j][r]; }
            auto zc = exact_2row_zonotope(u, v);
            if (zc.best_ratio > max_2col) max_2col = zc.best_ratio;
            if (zc.best_ratio > 1.0 + 1e-9) imp_2col++;
        }
    }
    cout << "\n[Exact 2-Row & 2-Col Zonotope (all 1275 + 1275 = 2550 pairs)]" << endl;
    cout << "  2-Row: max_ratio = " << max_2row << ", improving_pairs = " << imp_2row << " / 1275" << endl;
    cout << "  2-Col: max_ratio = " << max_2col << ", improving_pairs = " << imp_2col << " / 1275" << endl;

    // 4. Exact k-Row & k-Col Cofactor-Projection LNS for k in {3, 4, 5, 6, 8}
    cout << "\n[k-Row & k-Col Cofactor-Projection LNS on #3249]" << endl;
    int ks[] = {3, 4, 5, 6, 8};
    int trials_per_k[] = {400, 300, 250, 200, 150};
    int starts_per_trial[] = {20, 25, 30, 35, 40};

    for (int ki = 0; ki < 5; ++ki) {
        int k = ks[ki];
        int n_tr = trials_per_k[ki];
        int n_st = starts_per_trial[ki];
        double best_row_rat = 0.0, best_col_rat = 0.0;
        int imp_r = 0, imp_c = 0;

        #pragma omp parallel for schedule(dynamic) reduction(max:best_row_rat,best_col_rat) reduction(+:imp_r,imp_c)
        for (int t = 0; t < n_tr; ++t) {
            mt19937_64 rng(1000000ULL * k + t * 9973ULL + 42ULL);
            int idx[N];
            for (int i = 0; i < N; ++i) idx[i] = i;
            if (t % 3 == 0) {
                // Purely random k indices
                for (int i = 0; i < k; ++i) {
                    int p = i + rng() % (N - i);
                    swap(idx[i], idx[p]);
                }
            } else if (t % 3 == 1) {
                // Same-block concentrated (all from one 17-block)
                int blk = rng() % 3;
                for (int i = 0; i < 17; ++i) idx[i] = blk * 17 + i;
                for (int i = 0; i < k; ++i) {
                    int p = i + rng() % (17 - i);
                    swap(idx[i], idx[p]);
                }
            } else {
                // Balanced cross-block (at least 1 from each 17-block)
                int c0 = 0;
                for (int b = 0; b < 3; ++b) idx[c0++] = b * 17 + (rng() % 17);
                vector<int> pool;
                for (int i = 0; i < N; ++i) {
                    if (i != idx[0] && i != idx[1] && i != idx[2]) pool.push_back(i);
                }
                for (int i = 3; i < k; ++i) {
                    int p = rng() % pool.size();
                    idx[i] = pool[p];
                    pool.erase(pool.begin() + p);
                }
            }

            // Row LNS
            double W[N][10];
            for (int j = 0; j < N; ++j)
                for (int c = 0; c < k; ++c) W[j][c] = M.invA[j][idx[c]];
            int8_t R_best[10][N];
            double rr = solve_k_cofactor(W, k, R_best, n_st, 777777ULL * k + t * 131ULL);
            if (rr > best_row_rat) best_row_rat = rr;
            if (rr > 1.0 + 1e-8) {
                imp_r++;
                #pragma omp critical
                {
                    cout << "  !!! BREAKTHROUGH ROW k=" << k << " ratio=" << rr
                         << " new_score=" << M.score() + log10(rr) << endl;
                }
            }

            // Col LNS
            for (int j = 0; j < N; ++j)
                for (int c = 0; c < k; ++c) W[j][c] = M.invA[idx[c]][j];
            double cr = solve_k_cofactor(W, k, R_best, n_st, 888888ULL * k + t * 137ULL);
            if (cr > best_col_rat) best_col_rat = cr;
            if (cr > 1.0 + 1e-8) {
                imp_c++;
                #pragma omp critical
                {
                    cout << "  !!! BREAKTHROUGH COL k=" << k << " ratio=" << cr
                         << " new_score=" << M.score() + log10(cr) << endl;
                }
            }
        }
        cout << "  k=" << k << " (" << n_tr << " row + " << n_tr << " col subsets, " << n_st << " starts): "
             << "max_row_ratio=" << setprecision(10) << best_row_rat << " (imp=" << imp_r << "), "
             << "max_col_ratio=" << best_col_rat << " (imp=" << imp_c << ")" << endl;
    }

    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "\nElapsed: " << setprecision(2) << dt << " s" << endl;
    return 0;
}
