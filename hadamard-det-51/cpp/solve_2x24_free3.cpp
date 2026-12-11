#include <bits/stdc++.h>
using namespace std;

// Non-Hadamard 2x24 circulant core M_48 = [[A, B], [-B^T, A^T]] (48 bits)
// + OPTIMAL FREE 48x3 border (U, V, D) maximizing log10|det(M_48)| + log10|det(D - V^T M_48^{-1} U)|.
// Uses exact 24-point DFT inverse of M_48 + O(1) rank-1 3x3 Schur complement optimization!

using cd = complex<double>;
const int M = 24;
const int N48 = 48;
const double PI = acos(-1.0);
const double INV_LN10 = 1.0 / log(10.0);

cd W24[M][M];
void init_dft() {
    for (int k = 0; k < M; ++k)
        for (int j = 0; j < M; ++j) {
            double ang = -2.0 * PI * k * j / M;
            W24[k][j] = cd(cos(ang), sin(ang));
        }
}

// Compute exact log|det(M_48)| and M_48^{-1} (48x48) from 24-bit sequences a, b
// M_48 = [[circ(a), circ(b)], [-circ(b)^T, circ(a)^T]]
// M_48 M_48^T = I_2 x circ(s), s_k = |a_k|^2 + |b_k|^2
// M_48^{-1} = M_48^T (I_2 x circ(s)^{-1}) = [[circ(p), -circ(q)], [circ(q)^T, circ(p)^T]]
// where p_hat[k] = conj(a_hat[k]) / s_k, q_hat[k] = conj(b_hat[k]) / s_k!
bool invert_m48(const int8_t a[M], const int8_t b[M], double& ln_det48, double Minv[N48][N48], double& min_sk) {
    cd ah[M], bh[M], ph[M], qh[M];
    ln_det48 = 0.0;
    min_sk = 1e18;
    for (int k = 0; k < M; ++k) {
        cd sa(0.0, 0.0), sb(0.0, 0.0);
        for (int j = 0; j < M; ++j) {
            sa += (double)a[j] * W24[k][j];
            sb += (double)b[j] * W24[k][j];
        }
        double sk = norm(sa) + norm(sb);
        if (sk < 1e-9) return false;
        if (sk < min_sk) min_sk = sk;
        ln_det48 += log(sk); // det(M_48) = prod_k s_k!
        ph[k] = conj(sa) / sk;
        qh[k] = conj(sb) / sk;
    }
    double p[M], q[M];
    for (int j = 0; j < M; ++j) {
        double sp = 0.0, sq = 0.0;
        for (int k = 0; k < M; ++k) {
            // inverse DFT: (1/M) sum_k x_hat[k] * conj(W24[k][j])
            sp += real(ph[k] * conj(W24[k][j]));
            sq += real(qh[k] * conj(W24[k][j]));
        }
        p[j] = sp / M;
        q[j] = sq / M;
    }
    // Circulant convention: circ(x)[r][c] = x[(c - r + M) % M]
    // circ(x)^T[r][c] = x[(r - c + M) % M]
    // M_48^{-1} = [[circ(p), -circ(q)], [circ(q)^T, circ(p)^T]]?
    // Wait: let's check! (M_48 * M_48^{-1})_{00} = circ(a)*circ(p) + circ(b)*circ(q)^T
    // In Fourier space: a_hat * p_hat + b_hat * conj(q_hat)!
    // Wait: conj(b_hat) * b_hat = |b_hat|^2, so we want q_hat = b_hat / sk (not conj) for circ(q)^T!
    // Check: M_48^T = [[circ(a)^T, -circ(b)], [circ(b)^T, circ(a)]]
    // Multiply on right by diag(circ(s)^{-1}, circ(s)^{-1}):
    // Top-left: circ(a)^T * circ(s)^{-1} -> Fourier = conj(a_hat)/s_k = p_hat!
    // Top-right: -circ(b) * circ(s)^{-1} -> Fourier = -b_hat/s_k = -conj(q_hat)!
    // Bottom-left: circ(b)^T * circ(s)^{-1} -> Fourier = conj(b_hat)/s_k = q_hat!
    // Bottom-right: circ(a) * circ(s)^{-1} -> Fourier = a_hat/s_k = conj(p_hat)!
    // Note: real sequence with Fourier conj(x_hat) is x[-j mod M], i.e. circ(x)^T!
    // So:
    //   TL = circ(p), TR = -circ(q)^T, BL = circ(q), BR = circ(p)^T!
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < M; ++c) {
            int d1 = (c - r + M) % M;
            int d2 = (r - c + M) % M;
            Minv[r][c] = p[d1];
            Minv[r][M + c] = -q[d2];
            Minv[M + r][c] = q[d1];
            Minv[M + r][M + c] = p[d2];
        }
    }
    return true;
}

inline double det3(const double S[3][3]) {
    return S[0][0] * (S[1][1]*S[2][2] - S[1][2]*S[2][1])
         - S[0][1] * (S[1][0]*S[2][2] - S[1][2]*S[2][0])
         + S[0][2] * (S[1][0]*S[2][1] - S[1][1]*S[2][0]);
}

// Fast greedy + randomized local search on free U(48x3), V(48x3), D(3x3) for fixed Minv
double optimize_border(const double Minv[N48][N48], int8_t U[N48][3], int8_t V[N48][3], int8_t D[3][3],
                       mt19937_64& rng, int restarts = 3) {
    double best_abs = 0.0;
    int8_t bestU[N48][3], bestV[N48][3], bestD[3][3];
    for (int rep = 0; rep < restarts; ++rep) {
        for (int i = 0; i < N48; ++i)
            for (int k = 0; k < 3; ++k) {
                U[i][k] = (rng() & 1) ? 1 : -1;
                V[i][k] = (rng() & 1) ? 1 : -1;
            }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                D[a][b] = (rng() & 1) ? 1 : -1;

        // Precompute MU[i][k] = (Minv * U)[i][k] and VtM[k][j] = (V^T * Minv)[k][j]
        double MU[N48][3], VtM[3][N48], S[3][3];
        for (int i = 0; i < N48; ++i)
            for (int k = 0; k < 3; ++k) {
                double s = 0.0;
                for (int j = 0; j < N48; ++j) s += Minv[i][j] * U[j][k];
                MU[i][k] = s;
            }
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < N48; ++j) {
                double s = 0.0;
                for (int i = 0; i < N48; ++i) s += V[i][k] * Minv[i][j];
                VtM[k][j] = s;
            }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                double s = D[a][b];
                for (int i = 0; i < N48; ++i) s -= V[i][a] * MU[i][b];
                S[a][b] = s;
            }

        double cur_abs = fabs(det3(S));
        // Alternating greedy coordinate ascent on V, U, D
        for (int iter = 0; iter < 8; ++iter) {
            bool improved = false;
            // Flip D[a][b]
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    double old = S[a][b];
                    S[a][b] -= 2.0 * D[a][b];
                    double na = fabs(det3(S));
                    if (na > cur_abs + 1e-12) {
                        D[a][b] = -D[a][b];
                        cur_abs = na;
                        improved = true;
                    } else S[a][b] = old;
                }
            }
            // Flip V[i][a]: changes row a of S by +2*V[i][a]*MU[i][:]
            for (int i = 0; i < N48; ++i) {
                for (int a = 0; a < 3; ++a) {
                    double sgn = 2.0 * V[i][a];
                    double old0 = S[a][0], old1 = S[a][1], old2 = S[a][2];
                    S[a][0] += sgn * MU[i][0];
                    S[a][1] += sgn * MU[i][1];
                    S[a][2] += sgn * MU[i][2];
                    double na = fabs(det3(S));
                    if (na > cur_abs + 1e-12) {
                        V[i][a] = -V[i][a];
                        cur_abs = na;
                        improved = true;
                        for (int j = 0; j < N48; ++j) VtM[a][j] -= sgn * Minv[i][j];
                    } else {
                        S[a][0] = old0; S[a][1] = old1; S[a][2] = old2;
                    }
                }
            }
            // Flip U[j][b]: changes col b of S by +2*U[j][b]*VtM[:][j]
            for (int j = 0; j < N48; ++j) {
                for (int b = 0; b < 3; ++b) {
                    double sgn = 2.0 * U[j][b];
                    double old0 = S[0][b], old1 = S[1][b], old2 = S[2][b];
                    S[0][b] += sgn * VtM[0][j];
                    S[1][b] += sgn * VtM[1][j];
                    S[2][b] += sgn * VtM[2][j];
                    double na = fabs(det3(S));
                    if (na > cur_abs + 1e-12) {
                        U[j][b] = -U[j][b];
                        cur_abs = na;
                        improved = true;
                        for (int i = 0; i < N48; ++i) MU[i][b] -= sgn * Minv[i][j];
                    } else {
                        S[0][b] = old0; S[1][b] = old1; S[2][b] = old2;
                    }
                }
            }
            if (!improved) break;
        }
        if (cur_abs > best_abs) {
            best_abs = cur_abs;
            memcpy(bestU, U, sizeof(bestU));
            memcpy(bestV, V, sizeof(bestV));
            memcpy(bestD, D, sizeof(bestD));
        }
    }
    memcpy(U, bestU, sizeof(bestU));
    memcpy(V, bestV, sizeof(bestV));
    memcpy(D, bestD, sizeof(bestD));
    return best_abs;
}

int main() {
    init_dft();
    mt19937_64 rng(99991);
    uniform_real_distribution<double> uni(0.0, 1.0);

    // Sanity check invert_m48!
    int8_t a[M], b[M];
    for (int i = 0; i < M; ++i) { a[i] = (rng()&1)?1:-1; b[i] = (rng()&1)?1:-1; }
    double ld48, Minv[N48][N48], min_sk;
    assert(invert_m48(a, b, ld48, Minv, min_sk));
    // Verify M48 * Minv == I
    double max_err = 0.0;
    for (int r = 0; r < N48; ++r) {
        for (int c = 0; c < N48; ++c) {
            double s = 0.0;
            for (int k = 0; k < N48; ++k) {
                int8_t m_rk;
                if (r < M && k < M) m_rk = a[(k - r + M) % M];
                else if (r < M && k >= M) m_rk = b[(k - M - r + M) % M];
                else if (r >= M && k < M) m_rk = -b[(r - M - k + M) % M];
                else m_rk = a[(r - M - (k - M) + M) % M];
                s += m_rk * Minv[k][c];
            }
            max_err = max(max_err, fabs(s - (r == c ? 1.0 : 0.0)));
        }
    }
    cout << "invert_m48 max_err = " << max_err << endl;
    assert(max_err < 1e-10);

    // Multi-start SA over 48-bit (a, b) maximizing exact 2x24+free3 score!
    auto t0 = chrono::steady_clock::now();
    double best_sc = 0.0;
    int evals = 0;
    int8_t U[N48][3], V[N48][3], D[3][3];

    for (int restart = 0; restart < 4000; ++restart) {
        if (chrono::duration<double>(chrono::steady_clock::now() - t0).count() > 14.0) break;
        for (int i = 0; i < M; ++i) { a[i] = (rng()&1)?1:-1; b[i] = (rng()&1)?1:-1; }
        if (!invert_m48(a, b, ld48, Minv, min_sk)) continue;
        double d3 = optimize_border(Minv, U, V, D, rng, 2);
        double cur_sc = (ld48 + log(max(1e-12, d3))) * INV_LN10;

        int steps = 300;
        double T0 = 0.08, T1 = 0.001;
        for (int s = 0; s < steps; ++s) {
            double T = T0 * pow(T1 / T0, (double)s / steps);
            int idx = rng() % 48;
            if (idx < M) a[idx] = -a[idx]; else b[idx - M] = -b[idx - M];
            double nld48, nMinv[N48][N48], nmin_sk;
            bool ok = invert_m48(a, b, nld48, nMinv, nmin_sk);
            double nsc = -1e9;
            if (ok) {
                ++evals;
                double nd3 = optimize_border(nMinv, U, V, D, rng, 1);
                nsc = (nld48 + log(max(1e-12, nd3))) * INV_LN10;
            }
            if (ok && (nsc >= cur_sc || uni(rng) < exp((nsc - cur_sc) / T))) {
                cur_sc = nsc;
                if (cur_sc > best_sc) {
                    // Polish border with 12 restarts!
                    double bd3 = optimize_border(nMinv, U, V, D, rng, 12);
                    double bsc = (nld48 + log(max(1e-12, bd3))) * INV_LN10;
                    if (bsc > best_sc) {
                        best_sc = bsc;
                        cout << fixed << setprecision(9)
                             << "[t=" << setprecision(1) << chrono::duration<double>(chrono::steady_clock::now() - t0).count()
                             << "s evals=" << evals << "] NEW BEST = " << setprecision(9) << best_sc
                             << " (ldet48=" << (nld48*INV_LN10) << ", d3=" << setprecision(2) << bd3
                             << ", min_sk=" << nmin_sk << ")" << endl;
                    }
                }
            } else {
                if (idx < M) a[idx] = -a[idx]; else b[idx - M] = -b[idx - M];
            }
        }
    }
    cout << fixed << setprecision(9) << "FINAL 2x24+free3 best = " << best_sc << " (evals=" << evals << ")" << endl;
    return 0;
}
