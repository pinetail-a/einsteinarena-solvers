#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <thread>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <cstring>

using namespace std;

const int N = 51;

// Fast 51x51 Gaussian elimination with partial pivoting -> log10(|det(A)|)
double log10_det51(const double* A_in) {
    double M[N][N];
    memcpy(M, A_in, sizeof(M));
    double logdet = 0.0;
    for (int i = 0; i < N; ++i) {
        int piv = i;
        double mx = fabs(M[i][i]);
        for (int r = i + 1; r < N; ++r) {
            double v = fabs(M[r][i]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-12) return -1e9;
        if (piv != i) {
            for (int c = i; c < N; ++c) swap(M[i][c], M[piv][c]);
        }
        logdet += log(mx);
        double inv_p = 1.0 / M[i][i];
        for (int r = i + 1; r < N; ++r) {
            double f = M[r][i] * inv_p;
            if (f != 0.0) {
                for (int c = i + 1; c < N; ++c) M[r][c] -= f * M[i][c];
            }
        }
    }
    return logdet / log(10.0);
}

// Unrestricted 1-bit Sherman-Morrison steepest ascent polish on a 51x51 +/-1 matrix
double polish_sm51(int A[N][N], int max_passes = 200) {
    // Compute A^{-1} via Gauss-Jordan
    double M[N][2 * N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            M[i][j] = (double)A[i][j];
            M[i][N + j] = (i == j) ? 1.0 : 0.0;
        }
    double logdet = 0.0;
    for (int i = 0; i < N; ++i) {
        int piv = i;
        double mx = fabs(M[i][i]);
        for (int r = i + 1; r < N; ++r) {
            if (fabs(M[r][i]) > mx) { mx = fabs(M[r][i]); piv = r; }
        }
        if (mx < 1e-12) return -1e9;
        if (piv != i)
            for (int c = 0; c < 2 * N; ++c) swap(M[i][c], M[piv][c]);
        logdet += log(mx);
        double inv_p = 1.0 / M[i][i];
        for (int c = 0; c < 2 * N; ++c) M[i][c] *= inv_p;
        for (int r = 0; r < N; ++r) {
            if (r == i) continue;
            double f = M[r][i];
            if (f != 0.0)
                for (int c = 0; c < 2 * N; ++c) M[r][c] -= f * M[i][c];
        }
    }
    double invA[N][N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            invA[i][j] = M[i][N + j];

    for (int pass = 0; pass < max_passes; ++pass) {
        int best_r = -1, best_c = -1;
        double best_fac = 1.0 + 1e-9;
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                double delta = -2.0 * A[r][c];
                double fac = fabs(1.0 + delta * invA[c][r]);
                if (fac > best_fac) {
                    best_fac = fac;
                    best_r = r;
                    best_c = c;
                }
            }
        }
        if (best_r == -1) break;
        double delta = -2.0 * A[best_r][best_c];
        double denom = 1.0 + delta * invA[best_c][best_r];
        double col_u[N], row_v[N];
        for (int i = 0; i < N; ++i) col_u[i] = invA[i][best_r];
        for (int j = 0; j < N; ++j) row_v[j] = invA[best_c][j];
        double coeff = delta / denom;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                invA[i][j] -= coeff * col_u[i] * row_v[j];
        A[best_r][best_c] = -A[best_r][best_c];
        logdet += log(fabs(denom));
    }
    // Recompute fresh log10_det51 to eliminate any numerical drift
    double Af[N * N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            Af[i * N + j] = (double)A[i][j];
    return log10_det51(Af);
}

// Group multiplication tables
vector<vector<int>> mul_S4() {
    vector<vector<int>> perms;
    vector<int> p = {0, 1, 2, 3};
    do { perms.push_back(p); } while (next_permutation(p.begin(), p.end()));
    int m = perms.size();
    vector<vector<int>> tab(m, vector<int>(m));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            vector<int> comp(4);
            for (int k = 0; k < 4; ++k) comp[k] = perms[i][perms[j][k]];
            tab[i][j] = lower_bound(perms.begin(), perms.end(), comp) - perms.begin();
        }
    return tab;
}

vector<vector<int>> mul_Dn(int n) {
    int m = 2 * n;
    vector<vector<int>> tab(m, vector<int>(m));
    for (int a1 = 0; a1 < 2; ++a1)
        for (int b1 = 0; b1 < n; ++b1)
            for (int a2 = 0; a2 < 2; ++a2)
                for (int b2 = 0; b2 < n; ++b2) {
                    int a3 = a1 ^ a2;
                    int b3 = ((((a2 ? -1 : 1) * b1) + b2) % n + n) % n;
                    tab[n * a1 + b1][n * a2 + b2] = n * a3 + b3;
                }
    return tab;
}

vector<vector<int>> mul_A4() {
    vector<vector<int>> perms;
    vector<int> p = {0, 1, 2, 3};
    do {
        int inv = 0;
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j)
                if (p[i] > p[j]) inv++;
        if (inv % 2 == 0) perms.push_back(p);
    } while (next_permutation(p.begin(), p.end()));
    int m = perms.size();
    vector<vector<int>> tab(m, vector<int>(m));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            vector<int> comp(4);
            for (int k = 0; k < 4; ++k) comp[k] = perms[i][perms[j][k]];
            tab[i][j] = lower_bound(perms.begin(), perms.end(), comp) - perms.begin();
        }
    return tab;
}

// Run G-equivariant PT-SA for k_orbs x |G| + n_fix = 51
void run_group_search(const string& name, const vector<vector<int>>& tab, int k_orbs, double secs) {
    int m = tab.size();
    int n_fix = N - k_orbs * m;
    // Inv table: g^{-1}
    vector<int> inv(m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            if (tab[i][j] == 0) { inv[i] = j; break; }
    // Precompute g_i^{-1} * g_j
    vector<vector<int>> diff_idx(m, vector<int>(m));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            diff_idx[i][j] = tab[inv[i]][j];

    // Parameters:
    //   k_orbs * k_orbs * m  (group-equivariant blocks: A[a*m+i][b*m+j] = P_block[a][b][inv(i)*j])
    //   k_orbs * n_fix       (right border: constant on each row-orbit!)
    //   n_fix * k_orbs       (bottom border: constant on each col-orbit!)
    //   n_fix * n_fix        (corner)
    int n_blk = k_orbs * k_orbs * m;
    int n_rb  = k_orbs * n_fix;
    int n_bb  = n_fix * k_orbs;
    int n_cor = n_fix * n_fix;
    int n_params = n_blk + n_rb + n_bb + n_cor;

    auto build_mat = [&](const vector<int>& par, double* A_out) {
        int idx = 0;
        for (int a = 0; a < k_orbs; ++a)
            for (int b = 0; b < k_orbs; ++b) {
                for (int i = 0; i < m; ++i)
                    for (int j = 0; j < m; ++j)
                        A_out[(a * m + i) * N + (b * m + j)] = (double)par[idx + diff_idx[i][j]];
                idx += m;
            }
        int base = k_orbs * m;
        for (int a = 0; a < k_orbs; ++a)
            for (int f = 0; f < n_fix; ++f) {
                double v = (double)par[idx++];
                for (int i = 0; i < m; ++i) A_out[(a * m + i) * N + (base + f)] = v;
            }
        for (int f = 0; f < n_fix; ++f)
            for (int b = 0; b < k_orbs; ++b) {
                double v = (double)par[idx++];
                for (int j = 0; j < m; ++j) A_out[(base + f) * N + (b * m + j)] = v;
            }
        for (int f1 = 0; f1 < n_fix; ++f1)
            for (int f2 = 0; f2 < n_fix; ++f2)
                A_out[(base + f1) * N + (base + f2)] = (double)par[idx++];
    };

    double best_group = -1e9;
    vector<int> best_par(n_params, 1);
    auto t0 = chrono::steady_clock::now();

    const int R = 8;
    vector<vector<int>> reps(R, vector<int>(n_params));
    vector<double> scores(R), betas(R);
    double T_min = 0.002, T_max = 0.15;
    mt19937_64 rng(20261211ULL + m * 97 + k_orbs * 13);
    uniform_real_distribution<double> u01(0.0, 1.0);
    double Af[N * N];

    for (int r = 0; r < R; ++r) {
        double T = T_min * pow(T_max / T_min, (double)r / (R - 1));
        betas[r] = 1.0 / T;
        for (int k = 0; k < n_params; ++k) reps[r][k] = (rng() & 1) ? 1 : -1;
        build_mat(reps[r], Af);
        scores[r] = log10_det51(Af);
        if (scores[r] > best_group) { best_group = scores[r]; best_par = reps[r]; }
    }

    long long evals = 0;
    while (chrono::duration<double>(chrono::steady_clock::now() - t0).count() < secs) {
        for (int r = 0; r < R; ++r) {
            for (int step = 0; step < 60; ++step) {
                int k = rng() % n_params;
                reps[r][k] = -reps[r][k];
                build_mat(reps[r], Af);
                double ns = log10_det51(Af);
                evals++;
                double d = ns - scores[r];
                if (d >= 0 || u01(rng) < exp(betas[r] * d)) {
                    scores[r] = ns;
                    if (ns > best_group) { best_group = ns; best_par = reps[r]; }
                } else {
                    reps[r][k] = -reps[r][k];
                }
            }
        }
        for (int r = 0; r < R - 1; ++r) {
            double d_acc = (betas[r] - betas[r + 1]) * (scores[r] - scores[r + 1]);
            if (d_acc >= 0 || u01(rng) < exp(d_acc)) {
                swap(betas[r], betas[r + 1]);
            }
        }
    }

    // Symmetry-breaking unrestricted Sherman-Morrison polish!
    build_mat(best_par, Af);
    int A_pol[N][N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            A_pol[i][j] = (Af[i * N + j] > 0) ? 1 : -1;
    double pol_sc = polish_sm51(A_pol, 300);

    cout << left << setw(16) << name << " (" << n_params << " bits, " << evals << " evals): "
         << "group_best = " << fixed << setprecision(6) << best_group
         << "  -> SM_polish = " << pol_sc << endl;
    if (pol_sc > 43.34108292115729) {
        cout << "  *** NEW WORLD RECORD CANDIDATE!! ***" << endl;
        ofstream out("/tmp/new_record_" + name + ".txt");
        out << setprecision(15) << pol_sc << "\n";
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                out << A_pol[i][j] << (j + 1 == N ? '\n' : ' ');
    }
}

int main() {
    cout << "=== Track 2: Non-Abelian Group-Equivariant Direct log10|det| PT-SA + Unrestricted SM Polish ===" << endl;
    run_group_search("2xS4+3",   mul_S4(),   2, 7.0);
    run_group_search("2xD24+3",  mul_Dn(12), 2, 7.0);
    run_group_search("3xD16+3",  mul_Dn(8),  3, 7.0);
    run_group_search("4xA4+3",   mul_A4(),   4, 7.0);
    run_group_search("4xD12+3",  mul_Dn(6),  4, 7.0);

    // Also run 20 fresh random unrestricted 51x51 Sherman-Morrison steepest-ascent starts!
    mt19937_64 rng(777777ULL);
    double best_rand = -1e9;
    int A[N][N];
    for (int t = 0; t < 20; ++t) {
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                A[i][j] = (rng() & 1) ? 1 : -1;
        double sc = polish_sm51(A, 400);
        if (sc > best_rand) best_rand = sc;
    }
    cout << "Fresh random 51x51 SM steepest ascent (20 starts): best = " << fixed << setprecision(6) << best_rand << endl;
    return 0;
}
