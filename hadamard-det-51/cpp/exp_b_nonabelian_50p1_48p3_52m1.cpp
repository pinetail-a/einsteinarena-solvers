#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <random>
#include <iomanip>
#include <complex>
#include <cassert>
#include <chrono>
#include <omp.h>

using namespace std;

static const int N51 = 51;
static const double INV_LN10 = 1.0 / log(10.0);
static const double PI = 3.14159265358979323846;

// General small dense LU + inverse (for n <= 52)
bool lu_inv_det(const double* A_in, int n, double* inv_out, double& ln_det_out) {
    double M[52][104];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            M[i][j] = A_in[i * n + j];
            M[i][n + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    double ld = 0.0;
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double mx = fabs(M[i][i]);
        for (int r = i + 1; r < n; ++r) {
            double v = fabs(M[r][i]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-12) return false;
        if (piv != i) {
            for (int c = i; c < 2 * n; ++c) swap(M[i][c], M[piv][c]);
        }
        ld += log(mx);
        double ip = 1.0 / M[i][i];
        for (int c = i; c < 2 * n; ++c) M[i][c] *= ip;
        for (int r = 0; r < n; ++r) {
            if (r == i) continue;
            double f = M[r][i];
            if (f != 0.0) {
                for (int c = i + 1; c < 2 * n; ++c) M[r][c] -= f * M[i][c];
            }
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) inv_out[i * n + j] = M[i][n + j];
    ln_det_out = ld;
    return true;
}

double log10_det51_int8(const int8_t A[N51][N51]) {
    double M[N51][N51];
    for (int i = 0; i < N51; ++i)
        for (int j = 0; j < N51; ++j) M[i][j] = (double)A[i][j];
    double ld = 0.0;
    for (int i = 0; i < N51; ++i) {
        int piv = i;
        double mx = fabs(M[i][i]);
        for (int r = i + 1; r < N51; ++r)
            if (fabs(M[r][i]) > mx) { mx = fabs(M[r][i]); piv = r; }
        if (mx < 1e-12) return -1e9;
        if (piv != i)
            for (int c = i; c < N51; ++c) swap(M[i][c], M[piv][c]);
        ld += log(mx);
        double ip = 1.0 / M[i][i];
        for (int r = i + 1; r < N51; ++r) {
            double f = M[r][i] * ip;
            if (f != 0.0)
                for (int c = i + 1; c < N51; ++c) M[r][c] -= f * M[i][c];
        }
    }
    return ld * INV_LN10;
}

// Exact 2-Row / 2-Col Zonotope + 1-Row + 1-Flip Polish on 51x51 matrix
struct Zono2Res { double ratio; int8_t r1[N51], r2[N51]; };

Zono2Res exact_2row_zono(const double u[N51], const double v[N51]) {
    struct Item { double ang, x, y; int idx, sgn; };
    Item items[N51];
    for (int j = 0; j < N51; ++j) {
        double x = u[j], y = v[j];
        int s = 1;
        if (y < 0.0 || (y == 0.0 && x < 0.0)) { x = -x; y = -y; s = -1; }
        items[j] = {atan2(y, x), x, y, j, s};
    }
    sort(items, items + N51, [](const Item& a, const Item& b) { return a.ang < b.ang; });
    double vx[N51], vy[N51], sx = 0.0, sy = 0.0;
    for (int k = 0; k < N51; ++k) { sx += items[k].x; sy += items[k].y; }
    for (int k = 0; k < N51; ++k) {
        vx[k] = sx; vy[k] = sy;
        sx -= 2.0 * items[k].x; sy -= 2.0 * items[k].y;
    }
    double best = 0.0; int bi = 0, bj = 1;
    for (int i = 0; i < N51; ++i)
        for (int j = i + 1; j < N51; ++j) {
            double area = fabs(vx[i] * vy[j] - vy[i] * vx[j]);
            if (area > best) { best = area; bi = i; bj = j; }
        }
    Zono2Res res; res.ratio = best;
    for (int k = 0; k < N51; ++k) {
        res.r1[items[k].idx] = (int8_t)(((k < bi) ? -1 : 1) * items[k].sgn);
        res.r2[items[k].idx] = (int8_t)(((k < bj) ? -1 : 1) * items[k].sgn);
    }
    return res;
}

double polish_51_zonotope(int8_t A[N51][N51]) {
    double Ad[N51 * N51], invA[N51 * N51], ld;
    auto recompute = [&]() {
        for (int i = 0; i < N51; ++i)
            for (int j = 0; j < N51; ++j) Ad[i * N51 + j] = (double)A[i][j];
        assert(lu_inv_det(Ad, N51, invA, ld));
    };
    recompute();
    for (int pass = 0; pass < 40; ++pass) {
        bool improved = false;
        // 1. Exact 1-row & 1-col
        for (int i = 0; i < N51; ++i) {
            double sr = 0.0;
            for (int j = 0; j < N51; ++j) sr += fabs(invA[j * N51 + i]);
            if (sr > 1.0 + 1e-9) {
                for (int j = 0; j < N51; ++j) A[i][j] = (invA[j * N51 + i] >= 0.0) ? 1 : -1;
                recompute(); improved = true;
            }
        }
        for (int j = 0; j < N51; ++j) {
            double sc = 0.0;
            for (int i = 0; i < N51; ++i) sc += fabs(invA[j * N51 + i]);
            if (sc > 1.0 + 1e-9) {
                for (int i = 0; i < N51; ++i) A[i][j] = (invA[j * N51 + i] >= 0.0) ? 1 : -1;
                recompute(); improved = true;
            }
        }
        if (improved) continue;

        // 2. Exact 2-row zonotope (all 1275 pairs)
        double best_r = 1.0 + 1e-9;
        int br1 = -1, br2 = -1;
        Zono2Res best_zr;
        for (int i = 0; i < N51; ++i) {
            for (int j = i + 1; j < N51; ++j) {
                double u[N51], v[N51];
                for (int c = 0; c < N51; ++c) { u[c] = invA[c * N51 + i]; v[c] = invA[c * N51 + j]; }
                auto z = exact_2row_zono(u, v);
                if (z.ratio > best_r) { best_r = z.ratio; br1 = i; br2 = j; best_zr = z; }
            }
        }
        if (br1 >= 0) {
            memcpy(A[br1], best_zr.r1, N51);
            memcpy(A[br2], best_zr.r2, N51);
            recompute(); improved = true;
            continue;
        }

        // 3. Exact 2-col zonotope (all 1275 pairs)
        double best_c = 1.0 + 1e-9;
        int bc1 = -1, bc2 = -1;
        Zono2Res best_zc;
        for (int i = 0; i < N51; ++i) {
            for (int j = i + 1; j < N51; ++j) {
                double u[N51], v[N51];
                for (int r = 0; r < N51; ++r) { u[r] = invA[i * N51 + r]; v[r] = invA[j * N51 + r]; }
                auto z = exact_2row_zono(u, v);
                if (z.ratio > best_c) { best_c = z.ratio; bc1 = i; bc2 = j; best_zc = z; }
            }
        }
        if (bc1 >= 0) {
            for (int r = 0; r < N51; ++r) { A[r][bc1] = best_zc.r1[r]; A[r][bc2] = best_zc.r2[r]; }
            recompute(); improved = true;
            continue;
        }
        break;
    }
    return ld * INV_LN10;
}

// Group multiplication tables: idx[g][h] = g * h^{-1}
vector<vector<int>> build_reg_idx(const vector<vector<int>>& mul) {
    int n = (int)mul.size();
    vector<int> inv(n, -1);
    int id = 0;
    for (int g = 0; g < n; ++g)
        for (int h = 0; h < n; ++h)
            if (mul[g][h] == id) inv[g] = h;
    for (int g = 0; g < n; ++g) assert(inv[g] >= 0);
    vector<vector<int>> idx(n, vector<int>(n));
    for (int g = 0; g < n; ++g)
        for (int h = 0; h < n; ++h) idx[g][h] = mul[g][inv[h]];
    return idx;
}

// D_{2m} = Z_m rtimes Z_2
vector<vector<int>> mul_D2m(int m) {
    int n = 2 * m;
    vector<vector<int>> mul(n, vector<int>(n));
    for (int a = 0; a < m; ++a)
        for (int e1 = 0; e1 < 2; ++e1)
            for (int b = 0; b < m; ++b)
                for (int e2 = 0; e2 < 2; ++e2) {
                    int g = e1 * m + a;
                    int h = e2 * m + b;
                    int c = (e1 == 0) ? (a + b) % m : (a - b + m) % m;
                    int e = e1 ^ e2;
                    mul[g][h] = e * m + c;
                }
    return mul;
}

// (Z_5 x Z_5) rtimes Z_2 (inversion)
vector<vector<int>> mul_Z5Z5_rtimes_Z2() {
    int n = 50;
    vector<vector<int>> mul(n, vector<int>(n));
    for (int x1 = 0; x1 < 5; ++x1)
        for (int y1 = 0; y1 < 5; ++y1)
            for (int e1 = 0; e1 < 2; ++e1)
                for (int x2 = 0; x2 < 5; ++x2)
                    for (int y2 = 0; y2 < 5; ++y2)
                        for (int e2 = 0; e2 < 2; ++e2) {
                            int g = e1 * 25 + x1 * 5 + y1;
                            int h = e2 * 25 + x2 * 5 + y2;
                            int x = (e1 == 0) ? (x1 + x2) % 5 : (x1 - x2 + 5) % 5;
                            int y = (e1 == 0) ? (y1 + y2) % 5 : (y1 - y2 + 5) % 5;
                            int e = e1 ^ e2;
                            mul[g][h] = e * 25 + x * 5 + y;
                        }
    return mul;
}

// Z_5 x D_10
vector<vector<int>> mul_Z5_x_D10() {
    auto d10 = mul_D2m(5);
    int n = 50;
    vector<vector<int>> mul(n, vector<int>(n));
    for (int a = 0; a < 5; ++a)
        for (int b = 0; b < 10; ++b)
            for (int c = 0; c < 5; ++c)
                for (int d = 0; d < 10; ++d)
                    mul[a * 10 + b][c * 10 + d] = ((a + c) % 5) * 10 + d10[b][d];
    return mul;
}

// S_4 x Z_2 (order 48)
vector<vector<int>> mul_S4_x_Z2() {
    vector<vector<int>> perms;
    vector<int> p = {0, 1, 2, 3};
    do { perms.push_back(p); } while (next_permutation(p.begin(), p.end()));
    assert(perms.size() == 24);
    vector<vector<int>> s4(24, vector<int>(24));
    for (int i = 0; i < 24; ++i)
        for (int j = 0; j < 24; ++j) {
            vector<int> q(4);
            for (int k = 0; k < 4; ++k) q[k] = perms[i][perms[j][k]];
            int idx = (int)(find(perms.begin(), perms.end(), q) - perms.begin());
            s4[i][j] = idx;
        }
    vector<vector<int>> mul(48, vector<int>(48));
    for (int a = 0; a < 24; ++a)
        for (int e1 = 0; e1 < 2; ++e1)
            for (int b = 0; b < 24; ++b)
                for (int e2 = 0; e2 < 2; ++e2)
                    mul[e1 * 24 + a][e2 * 24 + b] = (e1 ^ e2) * 24 + s4[a][b];
    return mul;
}

// ============================================================
// B1: Order-50 Non-Abelian 1-Block + JOINT Free 1-Border
// ============================================================
void run_order50_free1(const string& name, const vector<vector<int>>& mul, double secs) {
    auto reg = build_reg_idx(mul);
    assert(reg.size() == 50);

    // Exact Schur-complement border optimization: max |c - v^T M^{-1} u|
    auto eval_core50 = [&](const int8_t bits[50], int8_t u_out[50], int8_t v_out[50], int8_t& c_out, int n_restarts) -> double {
        double M[50 * 50], invM[50 * 50], ld;
        for (int i = 0; i < 50; ++i)
            for (int j = 0; j < 50; ++j) M[i * 50 + j] = (double)bits[reg[i][j]];
        if (!lu_inv_det(M, 50, invM, ld)) return -1e9;

        double best_schur = 0.0;
        int8_t bu[50], bv[50], bc = 1;
        // Restart 0: from row-sum signs of invM; Restart 1: alternating +/-1
        for (int rs = 0; rs < n_restarts; ++rs) {
            int8_t u[50], v[50];
            if (rs == 0) {
                for (int i = 0; i < 50; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < 50; ++j) s += invM[i * 50 + j];
                    u[i] = (s >= 0.0) ? 1 : -1;
                }
            } else {
                for (int i = 0; i < 50; ++i) u[i] = ((i + rs) & 1) ? 1 : -1;
            }
            double val = 0.0;
            for (int it = 0; it < 4; ++it) {
                // Given u, optimal v maximizes |v^T (invM * u)|
                double w[50];
                double sv = 0.0;
                for (int i = 0; i < 50; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < 50; ++j) s += invM[i * 50 + j] * u[j];
                    w[i] = s;
                    v[i] = (s >= 0.0) ? 1 : -1;
                    sv += fabs(s);
                }
                // Given v, optimal u maximizes |v^T invM u|
                double su = 0.0;
                for (int j = 0; j < 50; ++j) {
                    double s = 0.0;
                    for (int i = 0; i < 50; ++i) s += v[i] * invM[i * 50 + j];
                    u[j] = (s >= 0.0) ? 1 : -1;
                    su += fabs(s);
                }
                if (su <= val + 1e-10) { val = su; break; }
                val = su;
            }
            // Schur complement = |c - v^T invM u| = 1 + |v^T invM u| by choosing c = -sign(v^T invM u)
            double dot = 0.0;
            for (int i = 0; i < 50; ++i) {
                double s = 0.0;
                for (int j = 0; j < 50; ++j) s += invM[i * 50 + j] * u[j];
                dot += v[i] * s;
            }
            double sc = fabs(dot) + 1.0;
            if (sc > best_schur) {
                best_schur = sc;
                memcpy(bu, u, 50); memcpy(bv, v, 50);
                bc = (dot >= 0.0) ? -1 : 1;
            }
        }
        memcpy(u_out, bu, 50); memcpy(v_out, bv, 50); c_out = bc;
        return (ld + log(best_schur)) * INV_LN10;
    };

    double global_best = -1e9;
    int8_t best_bits[50], best_u[50], best_v[50], best_c = 1;
    long long total_evals = 0;

    #pragma omp parallel reduction(+:total_evals)
    {
        int tid = omp_get_thread_num();
        mt19937_64 rng(20261211ULL + tid * 99991ULL + name.size() * 777ULL);
        int8_t cur[50], u[50], v[50], c;
        for (int i = 0; i < 50; ++i) cur[i] = (rng() & 1) ? 1 : -1;
        double cur_sc = eval_core50(cur, u, v, c, 2);
        double loc_best = cur_sc;
        int8_t loc_bits[50], loc_u[50], loc_v[50], loc_c = c;
        memcpy(loc_bits, cur, 50); memcpy(loc_u, u, 50); memcpy(loc_v, v, 50);

        auto t0 = chrono::steady_clock::now();
        double T_hi = 0.12, T_lo = 0.0005;
        int step = 0;
        while (true) {
            if ((step & 63) == 0) {
                double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                if (el >= secs) break;
            }
            double frac = chrono::duration<double>(chrono::steady_clock::now() - t0).count() / secs;
            // Sawtooth cyclic annealing (4 cycles)
            double cyc = fmod(frac * 4.0, 1.0);
            double T = T_hi * pow(T_lo / T_hi, cyc);

            int p1 = rng() % 50;
            int p2 = (rng() % 3 == 0) ? (rng() % 50) : -1;
            cur[p1] = -cur[p1];
            if (p2 >= 0 && p2 != p1) cur[p2] = -cur[p2];

            double nsc = eval_core50(cur, u, v, c, 1);
            total_evals++;
            if (nsc >= cur_sc || uniform_real_distribution<double>(0.0, 1.0)(rng) < exp((nsc - cur_sc) / T)) {
                cur_sc = nsc;
                if (nsc > loc_best) {
                    // Re-eval with 4 restarts to squeeze border
                    double nsc4 = eval_core50(cur, u, v, c, 4);
                    if (nsc4 > loc_best) {
                        loc_best = nsc4;
                        memcpy(loc_bits, cur, 50); memcpy(loc_u, u, 50); memcpy(loc_v, v, 50); loc_c = c;
                    }
                }
            } else {
                cur[p1] = -cur[p1];
                if (p2 >= 0 && p2 != p1) cur[p2] = -cur[p2];
            }
            step++;
        }
        #pragma omp critical
        {
            if (loc_best > global_best) {
                global_best = loc_best;
                memcpy(best_bits, loc_bits, 50);
                memcpy(best_u, loc_u, 50); memcpy(best_v, loc_v, 50); best_c = loc_c;
            }
        }
    }

    // Build 51x51 and cross-verify LU
    int8_t A[N51][N51];
    for (int i = 0; i < 50; ++i)
        for (int j = 0; j < 50; ++j) A[i][j] = best_bits[reg[i][j]];
    for (int i = 0; i < 50; ++i) { A[i][50] = best_u[i]; A[50][i] = best_v[i]; }
    A[50][50] = best_c;
    double lu_sc = log10_det51_int8(A);
    assert(fabs(lu_sc - global_best) < 1e-10);
    double pol_sc = polish_51_zonotope(A);
    double lu_pol = log10_det51_int8(A);
    assert(fabs(lu_pol - pol_sc) < 1e-10);

    cout << fixed << setprecision(12)
         << "  [B1 " << setw(18) << left << name << right << "] core+free1=" << global_best
         << " -> 51x51_zono_pol=" << pol_sc
         << " (evals=" << total_evals << ", LU_err=" << scientific << setprecision(1) << fabs(lu_sc - global_best) << ")" << endl;
}

// ============================================================
// B2: Order-48 Non-Abelian 1-Block + JOINT Free 3-Border
// ============================================================
void run_order48_free3(const string& name, const vector<vector<int>>& mul, double secs) {
    auto reg = build_reg_idx(mul);
    assert(reg.size() == 48);

    auto det3 = [](const double S[3][3]) -> double {
        return S[0][0] * (S[1][1] * S[2][2] - S[1][2] * S[2][1])
             - S[0][1] * (S[1][0] * S[2][2] - S[1][2] * S[2][0])
             + S[0][2] * (S[1][0] * S[2][1] - S[1][1] * S[2][0]);
    };

    auto eval_core48 = [&](const int8_t bits[48], int8_t U[48][3], int8_t V[3][48], int8_t D[3][3], uint64_t seed) -> double {
        double M[48 * 48], invM[48 * 48], ld;
        for (int i = 0; i < 48; ++i)
            for (int j = 0; j < 48; ++j) M[i * 48 + j] = (double)bits[reg[i][j]];
        if (!lu_inv_det(M, 48, invM, ld)) return -1e9;

        mt19937_64 rng(seed);
        // Initialize U, V, D
        for (int i = 0; i < 48; ++i)
            for (int k = 0; k < 3; ++k) {
                U[i][k] = (rng() & 1) ? 1 : -1;
                V[k][i] = (rng() & 1) ? 1 : -1;
            }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) D[a][b] = (a == b) ? 1 : -1;

        // S = D - V * invM * U (3x3)
        double W[48][3]; // invM * U
        double S[3][3];
        auto recompute_S = [&]() {
            for (int i = 0; i < 48; ++i)
                for (int k = 0; k < 3; ++k) {
                    double s = 0.0;
                    for (int j = 0; j < 48; ++j) s += invM[i * 48 + j] * U[j][k];
                    W[i][k] = s;
                }
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    double s = 0.0;
                    for (int i = 0; i < 48; ++i) s += V[a][i] * W[i][b];
                    S[a][b] = (double)D[a][b] - s;
                }
        };
        recompute_S();

        for (int it = 0; it < 3; ++it) {
            // Optimize each row a of V and D[a,:] exactly via cofactors of row a of S!
            for (int a = 0; a < 3; ++a) {
                int a1 = (a + 1) % 3, a2 = (a + 2) % 3;
                double cof[3];
                cof[0] = S[a1][1] * S[a2][2] - S[a1][2] * S[a2][1];
                cof[1] = S[a1][2] * S[a2][0] - S[a1][0] * S[a2][2];
                cof[2] = S[a1][0] * S[a2][1] - S[a1][1] * S[a2][0];
                for (int b = 0; b < 3; ++b) D[a][b] = (cof[b] >= 0.0) ? 1 : -1;
                for (int i = 0; i < 48; ++i) {
                    double g = -(W[i][0] * cof[0] + W[i][1] * cof[1] + W[i][2] * cof[2]);
                    V[a][i] = (g >= 0.0) ? 1 : -1;
                }
                for (int b = 0; b < 3; ++b) {
                    double s = 0.0;
                    for (int i = 0; i < 48; ++i) s += V[a][i] * W[i][b];
                    S[a][b] = (double)D[a][b] - s;
                }
            }
            // Optimize each col b of U and D[:,b] via cofactors of col b of S!
            double Z[3][48]; // V * invM
            for (int a = 0; a < 3; ++a)
                for (int j = 0; j < 48; ++j) {
                    double s = 0.0;
                    for (int i = 0; i < 48; ++i) s += V[a][i] * invM[i * 48 + j];
                    Z[a][j] = s;
                }
            for (int b = 0; b < 3; ++b) {
                int b1 = (b + 1) % 3, b2 = (b + 2) % 3;
                double cof[3];
                cof[0] = S[1][b1] * S[2][b2] - S[1][b2] * S[2][b1];
                cof[1] = S[2][b1] * S[0][b2] - S[2][b2] * S[0][b1];
                cof[2] = S[0][b1] * S[1][b2] - S[0][b2] * S[1][b1];
                for (int a = 0; a < 3; ++a) D[a][b] = (cof[a] >= 0.0) ? 1 : -1;
                for (int j = 0; j < 48; ++j) {
                    double g = -(Z[0][j] * cof[0] + Z[1][j] * cof[1] + Z[2][j] * cof[2]);
                    U[j][b] = (g >= 0.0) ? 1 : -1;
                }
                for (int a = 0; a < 3; ++a) {
                    double s = 0.0;
                    for (int j = 0; j < 48; ++j) s += Z[a][j] * U[j][b];
                    S[a][b] = (double)D[a][b] - s;
                }
            }
            recompute_S();
        }
        double d3 = fabs(det3(S));
        if (d3 < 1e-12) return -1e9;
        return (ld + log(d3)) * INV_LN10;
    };

    double global_best = -1e9;
    int8_t best_bits[48], best_U[48][3], best_V[3][48], best_D[3][3];
    long long total_evals = 0;

    #pragma omp parallel reduction(+:total_evals)
    {
        int tid = omp_get_thread_num();
        mt19937_64 rng(30261211ULL + tid * 88883ULL + name.size() * 555ULL);
        int8_t cur[48], U[48][3], V[3][48], D[3][3];
        for (int i = 0; i < 48; ++i) cur[i] = (rng() & 1) ? 1 : -1;
        double cur_sc = eval_core48(cur, U, V, D, rng());
        double loc_best = cur_sc;
        int8_t loc_bits[48], loc_U[48][3], loc_V[3][48], loc_D[3][3];
        memcpy(loc_bits, cur, 48); memcpy(loc_U, U, sizeof(U)); memcpy(loc_V, V, sizeof(V)); memcpy(loc_D, D, sizeof(D));

        auto t0 = chrono::steady_clock::now();
        double T_hi = 0.15, T_lo = 0.001;
        int step = 0;
        while (true) {
            if ((step & 31) == 0) {
                double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                if (el >= secs) break;
            }
            double frac = chrono::duration<double>(chrono::steady_clock::now() - t0).count() / secs;
            double cyc = fmod(frac * 3.0, 1.0);
            double T = T_hi * pow(T_lo / T_hi, cyc);

            int p1 = rng() % 48;
            cur[p1] = -cur[p1];
            double nsc = eval_core48(cur, U, V, D, 1234567ULL + (step & 7));
            total_evals++;
            if (nsc >= cur_sc || uniform_real_distribution<double>(0.0, 1.0)(rng) < exp((nsc - cur_sc) / T)) {
                cur_sc = nsc;
                if (nsc > loc_best) {
                    loc_best = nsc;
                    memcpy(loc_bits, cur, 48); memcpy(loc_U, U, sizeof(U)); memcpy(loc_V, V, sizeof(V)); memcpy(loc_D, D, sizeof(D));
                }
            } else {
                cur[p1] = -cur[p1];
            }
            step++;
        }
        #pragma omp critical
        {
            if (loc_best > global_best) {
                global_best = loc_best;
                memcpy(best_bits, loc_bits, 48);
                memcpy(best_U, loc_U, sizeof(loc_U)); memcpy(best_V, loc_V, sizeof(loc_V)); memcpy(best_D, loc_D, sizeof(loc_D));
            }
        }
    }

    int8_t A[N51][N51];
    for (int i = 0; i < 48; ++i)
        for (int j = 0; j < 48; ++j) A[i][j] = best_bits[reg[i][j]];
    for (int i = 0; i < 48; ++i)
        for (int k = 0; k < 3; ++k) { A[i][48 + k] = best_U[i][k]; A[48 + k][i] = best_V[k][i]; }
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) A[48 + a][48 + b] = best_D[a][b];
    double lu_sc = log10_det51_int8(A);
    assert(fabs(lu_sc - global_best) < 1e-10);
    double pol_sc = polish_51_zonotope(A);
    assert(fabs(log10_det51_int8(A) - pol_sc) < 1e-10);

    cout << fixed << setprecision(12)
         << "  [B2 " << setw(18) << left << name << right << "] core+free3=" << global_best
         << " -> 51x51_zono_pol=" << pol_sc
         << " (evals=" << total_evals << ", LU_err=" << scientific << setprecision(1) << fabs(lu_sc - global_best) << ")" << endl;
}

// ============================================================
// B3: Directly Optimized Punctured 52-1 (2x26 2-circ & 4x13 GS) + 2-Row Zonotope Polish
// ============================================================
void run_punctured_2x26(double secs) {
    // M_52 = [A, B; -B^T, A^T] (2-circulant, 26x26 blocks, 52 bits)
    // Eigenvalues of M_52 at freq k (0..25): |a_k|^2 + |b_k|^2 (2x2 block det = |a_k|^2 + |b_k|^2)
    // And (M_52^{-1})_{51,51} = (1/26) sum_{k=0}^{25} a_k / (|a_k|^2 + |b_k|^2) (real!)
    // Wait: let's verify exact (M_52^{-1})_{51,51} = (1/26) sum_k Re(a_k) / (|a_k|^2 + |b_k|^2) against 51x51 LU!
    using cd = complex<double>;
    cd W26[26][26];
    for (int k = 0; k < 26; ++k)
        for (int j = 0; j < 26; ++j)
            W26[k][j] = polar(1.0, -2.0 * PI * k * j / 26.0);

    auto eval_2x26 = [&](const int8_t a[26], const int8_t b[26]) -> double {
        double ld = 0.0;
        double inv51 = 0.0;
        for (int k = 0; k < 26; ++k) {
            cd ak(0, 0), bk(0, 0);
            for (int j = 0; j < 26; ++j) {
                ak += (double)a[j] * W26[k][j];
                bk += (double)b[j] * W26[k][j];
            }
            double d = norm(ak) + norm(bk);
            if (d < 1e-12) return -1e9;
            ld += log(d);
            // In block [ak, bk; -conj(bk), conj(ak)], inverse bottom-right entry is ak / d!
            inv51 += ak.real() / d;
        }
        inv51 /= 26.0;
        if (fabs(inv51) < 1e-12) return -1e9;
        return (ld + log(fabs(inv51))) * INV_LN10;
    };

    double global_best = -1e9;
    int8_t best_a[26], best_b[26];
    long long total_evals = 0;

    #pragma omp parallel reduction(+:total_evals)
    {
        int tid = omp_get_thread_num();
        mt19937_64 rng(40261211ULL + tid * 77773ULL);
        int8_t a[26], b[26], la[26], lb[26];
        for (int i = 0; i < 26; ++i) { a[i] = (rng() & 1) ? 1 : -1; b[i] = (rng() & 1) ? 1 : -1; }
        double cur = eval_2x26(a, b), loc = cur;
        memcpy(la, a, 26); memcpy(lb, b, 26);
        auto t0 = chrono::steady_clock::now();
        int step = 0;
        while (true) {
            if ((step & 255) == 0) {
                if (chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= secs) break;
            }
            double frac = chrono::duration<double>(chrono::steady_clock::now() - t0).count() / secs;
            double cyc = fmod(frac * 5.0, 1.0);
            double T = 0.08 * pow(0.0002 / 0.08, cyc);
            int p = rng() % 52;
            if (p < 26) a[p] = -a[p]; else b[p - 26] = -b[p - 26];
            double nsc = eval_2x26(a, b);
            total_evals++;
            if (nsc >= cur || uniform_real_distribution<double>(0.0, 1.0)(rng) < exp((nsc - cur) / T)) {
                cur = nsc;
                if (nsc > loc) { loc = nsc; memcpy(la, a, 26); memcpy(lb, b, 26); }
            } else {
                if (p < 26) a[p] = -a[p]; else b[p - 26] = -b[p - 26];
            }
            step++;
        }
        #pragma omp critical
        {
            if (loc > global_best) { global_best = loc; memcpy(best_a, la, 26); memcpy(best_b, lb, 26); }
        }
    }

    // Build punctured 51x51 (drop row 51 and col 51) and verify exact LU
    int8_t M52[52][52];
    for (int r = 0; r < 26; ++r)
        for (int c = 0; c < 26; ++c) {
            int j = (c - r + 26) % 26;
            int jt = (r - c + 26) % 26;
            M52[r][c] = best_a[j];
            M52[r][26 + c] = best_b[j];
            M52[26 + r][c] = -best_b[jt];
            M52[26 + r][26 + c] = best_a[jt];
        }
    int8_t A[N51][N51];
    for (int r = 0; r < 51; ++r)
        for (int c = 0; c < 51; ++c) A[r][c] = M52[r][c];
    double lu_sc = log10_det51_int8(A);
    assert(fabs(lu_sc - global_best) < 1e-10);
    double pol_sc = polish_51_zonotope(A);
    assert(fabs(log10_det51_int8(A) - pol_sc) < 1e-10);

    cout << fixed << setprecision(12)
         << "  [B3 Punctured 2x26-1  ] raw_52m1=" << global_best
         << " -> 51x51_zono_pol=" << pol_sc
         << " (evals=" << total_evals << ", LU_err=" << scientific << setprecision(1) << fabs(lu_sc - global_best) << ")" << endl;
}

void run_punctured_4x13_gs(double secs) {
    // 4x13 Goethals-Seidel (52 bits: a, b, c, d of length 13)
    // M_52 = [ A   BR   CR   DR
    //         -BR   A  -D^TR C^TR
    //         -CR  D^TR  A  -B^TR
    //         -DR -C^TR B^TR  A  ]
    // M_52 M_52^T = I_4 (x) (A A^T + B B^T + C C^T + D D^T)
    // So |det M_52| = prod_{k=0}^{12} (|a_k|^2 + |b_k|^2 + |c_k|^2 + |d_k|^2)^2
    // And M_52^{-1} = M_52^T * (I_4 (x) (A A^T + B B^T + C C^T + D D^T)^{-1})
    // So (M_52^{-1})_{51,51} = (A^T * (sum_j C_j C_j^T)^{-1})_{12,12} = (1/13) sum_{k=0}^{12} Re(a_k) / (|a_k|^2 + |b_k|^2 + |c_k|^2 + |d_k|^2)!
    using cd = complex<double>;
    cd W13[13][13];
    for (int k = 0; k < 13; ++k)
        for (int j = 0; j < 13; ++j)
            W13[k][j] = polar(1.0, -2.0 * PI * k * j / 13.0);

    auto eval_4x13 = [&](const int8_t v[52]) -> double {
        double ld = 0.0, inv51 = 0.0;
        for (int k = 0; k < 13; ++k) {
            cd s0(0,0), s1(0,0), s2(0,0), s3(0,0);
            for (int j = 0; j < 13; ++j) {
                s0 += (double)v[j] * W13[k][j];
                s1 += (double)v[13 + j] * W13[k][j];
                s2 += (double)v[26 + j] * W13[k][j];
                s3 += (double)v[39 + j] * W13[k][j];
            }
            double d = norm(s0) + norm(s1) + norm(s2) + norm(s3);
            if (d < 1e-12) return -1e9;
            ld += 2.0 * log(d);
            inv51 += s0.real() / d;
        }
        inv51 /= 13.0;
        if (fabs(inv51) < 1e-12) return -1e9;
        return (ld + log(fabs(inv51))) * INV_LN10;
    };

    double global_best = -1e9;
    int8_t best_v[52];
    long long total_evals = 0;

    #pragma omp parallel reduction(+:total_evals)
    {
        int tid = omp_get_thread_num();
        mt19937_64 rng(50261211ULL + tid * 66661ULL);
        int8_t v[52], lv[52];
        for (int i = 0; i < 52; ++i) v[i] = (rng() & 1) ? 1 : -1;
        double cur = eval_4x13(v), loc = cur;
        memcpy(lv, v, 52);
        auto t0 = chrono::steady_clock::now();
        int step = 0;
        while (true) {
            if ((step & 255) == 0) {
                if (chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= secs) break;
            }
            double frac = chrono::duration<double>(chrono::steady_clock::now() - t0).count() / secs;
            double cyc = fmod(frac * 5.0, 1.0);
            double T = 0.08 * pow(0.0002 / 0.08, cyc);
            int p = rng() % 52;
            v[p] = -v[p];
            double nsc = eval_4x13(v);
            total_evals++;
            if (nsc >= cur || uniform_real_distribution<double>(0.0, 1.0)(rng) < exp((nsc - cur) / T)) {
                cur = nsc;
                if (nsc > loc) { loc = nsc; memcpy(lv, v, 52); }
            } else {
                v[p] = -v[p];
            }
            step++;
        }
        #pragma omp critical
        {
            if (loc > global_best) { global_best = loc; memcpy(best_v, lv, 52); }
        }
    }

    // Build 4x13 GS matrix M52
    int8_t M52[52][52];
    auto C = [&](int blk, int r, int c) -> int8_t { return best_v[blk * 13 + (c - r + 13) % 13]; };
    auto CR = [&](int blk, int r, int c) -> int8_t { return best_v[blk * 13 + (12 - c - r + 26) % 13]; };
    auto CtR = [&](int blk, int r, int c) -> int8_t { return best_v[blk * 13 + (r - (12 - c) + 26) % 13]; };
    for (int r = 0; r < 13; ++r)
        for (int c = 0; c < 13; ++c) {
            M52[r][c] = C(0, r, c);       M52[r][13+c] = CR(1, r, c);      M52[r][26+c] = CR(2, r, c);      M52[r][39+c] = CR(3, r, c);
            M52[13+r][c] = -CR(1, r, c);  M52[13+r][13+c] = C(0, r, c);    M52[13+r][26+c] = -CtR(3, r, c); M52[13+r][39+c] = CtR(2, r, c);
            M52[26+r][c] = -CR(2, r, c);  M52[26+r][13+c] = CtR(3, r, c);  M52[26+r][26+c] = C(0, r, c);    M52[26+r][39+c] = -CtR(1, r, c);
            M52[39+r][c] = -CR(3, r, c);  M52[39+r][13+c] = -CtR(2, r, c); M52[39+r][26+c] = CtR(1, r, c);  M52[39+r][39+c] = C(0, r, c);
        }
    int8_t A[N51][N51];
    for (int r = 0; r < 51; ++r)
        for (int c = 0; c < 51; ++c) A[r][c] = M52[r][c];
    double lu_sc = log10_det51_int8(A);
    assert(fabs(lu_sc - global_best) < 1e-10);
    double pol_sc = polish_51_zonotope(A);
    assert(fabs(log10_det51_int8(A) - pol_sc) < 1e-10);

    cout << fixed << setprecision(12)
         << "  [B3 Punctured 4x13-1  ] raw_52m1=" << global_best
         << " -> 51x51_zono_pol=" << pol_sc
         << " (evals=" << total_evals << ", LU_err=" << scientific << setprecision(1) << fabs(lu_sc - global_best) << ")" << endl;
}

int main() {
    auto t0 = chrono::steady_clock::now();
    cout << "=== Exp B: Non-Abelian 50+free1, 48+free3, and Punctured 52-1 + 2-Row Zonotope Polish ===" << endl;
    run_order50_free1("D_50 + free1", mul_D2m(25), 5.0);
    run_order50_free1("(Z5xZ5):Z2 + free1", mul_Z5Z5_rtimes_Z2(), 5.0);
    run_order50_free1("Z5xD10 + free1", mul_Z5_x_D10(), 5.0);
    run_order48_free3("D_48 + free3", mul_D2m(24), 6.0);
    run_order48_free3("(S4xZ2) + free3", mul_S4_x_Z2(), 6.0);
    run_punctured_2x26(4.0);
    run_punctured_4x13_gs(4.0);
    cout << fixed << setprecision(2) << "Total Elapsed: "
         << chrono::duration<double>(chrono::steady_clock::now() - t0).count() << " s" << endl;
    return 0;
}
