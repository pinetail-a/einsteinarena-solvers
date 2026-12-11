#include <iostream>
#include <vector>
#include <cmath>
#include <complex>
#include <random>
#include <fstream>
#include <iomanip>
#include <algorithm>

using namespace std;
using cd = complex<double>;

// Ultra-fast exact DFT Sherman-Morrison SA maximizing log10|det(X)|
// over Z_P-block-circulant 51x51 matrices of shape B*P + R = 51:
//   X = [ C_{a,b} (PxP circulant)   U_{a,c} (P x 1 const) ]
//       [ V_{r,b} (1 x P const)     D_{r,c} (1 x 1)       ]
//
// In DFT basis:
//   Mode m = 0: (B+R)x(B+R) real matrix M0:
//     M0[a, b]     = sum_k C[a][b][k]
//     M0[a, B+c]   = sqrt(P) * U[a][c]
//     M0[B+r, b]   = sqrt(P) * V[r][b]
//     M0[B+r, B+c] = D[r][c]
//   Mode m = 1..floor((P-1)/2): BxB complex matrix Mm (weight 2 in log|det|):
//     Mm[a, b]     = sum_k C[a][b][k] * exp(-2*pi*i*m*k / P)
//   Mode m = P/2 (if P even): BxB real matrix Mhalf (weight 1 in log|det|):
//     Mhalf[a, b]  = sum_k C[a][b][k] * (-1)^k
//
// Every single bit flip in C, U, V, or D is a SINGLE-ENTRY update to each mode!
//   det_ratio_m = 1 + delta * Inv_m[col, row]  -> O(1) evaluation!

struct Solver {
    int B, P, R;
    int n_cmplx; // number of complex modes m = 1..n_cmplx
    bool has_half;
    int D0; // B + R
    double sqrtP;

    vector<int> C; // B*B*P
    vector<int> U; // B*R
    vector<int> V; // R*B
    vector<int> D; // R*R

    vector<vector<cd>> omega; // [m][k] for m=1..n_cmplx, k=0..P-1

    // Inverses and log|det|
    vector<double> inv0; // D0*D0
    double ldet0;
    vector<double> invH; // B*B (if has_half)
    double ldetH;
    vector<vector<cd>> invC; // [m-1][B*B]
    vector<double> ldetC;

    double total_log10;

    int& c_at(int a, int b, int k) { return C[(a * B + b) * P + k]; }
    int& u_at(int a, int c) { return U[a * R + c]; }
    int& v_at(int r, int b) { return V[r * B + b]; }
    int& d_at(int r, int c) { return D[r * R + c]; }

    Solver(int B_, int P_, int R_) : B(B_), P(P_), R(R_) {
        D0 = B + R;
        sqrtP = sqrt((double)P);
        has_half = (P % 2 == 0);
        n_cmplx = (P - 1) / 2;
        C.assign(B * B * P, 1);
        U.assign(B * R, 1);
        V.assign(R * B, 1);
        D.assign(R * R, 1);
        omega.assign(n_cmplx, vector<cd>(P));
        const double PI = acos(-1.0);
        for (int m = 1; m <= n_cmplx; m++) {
            for (int k = 0; k < P; k++) {
                double ang = -2.0 * PI * m * k / P;
                omega[m - 1][k] = cd(cos(ang), sin(ang));
            }
        }
        inv0.resize(D0 * D0);
        if (has_half) invH.resize(B * B);
        invC.assign(n_cmplx, vector<cd>(B * B));
        ldetC.assign(n_cmplx, 0.0);
    }

    bool invert_real(int n, vector<double> A, vector<double>& inv, double& ldet) {
        inv.assign(n * n, 0.0);
        for (int i = 0; i < n; i++) inv[i * n + i] = 1.0;
        ldet = 0.0;
        for (int col = 0; col < n; col++) {
            int piv = col;
            double mx = fabs(A[col * n + col]);
            for (int r = col + 1; r < n; r++) {
                double v = fabs(A[r * n + col]);
                if (v > mx) { mx = v; piv = r; }
            }
            if (mx < 1e-11) return false;
            if (piv != col) {
                for (int j = 0; j < n; j++) {
                    swap(A[col * n + j], A[piv * n + j]);
                    swap(inv[col * n + j], inv[piv * n + j]);
                }
            }
            double d = A[col * n + col];
            ldet += log(fabs(d));
            double id = 1.0 / d;
            for (int j = 0; j < n; j++) {
                A[col * n + j] *= id;
                inv[col * n + j] *= id;
            }
            for (int r = 0; r < n; r++) {
                if (r == col) continue;
                double f = A[r * n + col];
                if (f == 0.0) continue;
                for (int j = 0; j < n; j++) {
                    A[r * n + j] -= f * A[col * n + j];
                    inv[r * n + j] -= f * inv[col * n + j];
                }
            }
        }
        return true;
    }

    bool invert_cmplx(int n, vector<cd> A, vector<cd>& inv, double& ldet) {
        inv.assign(n * n, cd(0.0, 0.0));
        for (int i = 0; i < n; i++) inv[i * n + i] = cd(1.0, 0.0);
        ldet = 0.0;
        for (int col = 0; col < n; col++) {
            int piv = col;
            double mx = abs(A[col * n + col]);
            for (int r = col + 1; r < n; r++) {
                double v = abs(A[r * n + col]);
                if (v > mx) { mx = v; piv = r; }
            }
            if (mx < 1e-11) return false;
            if (piv != col) {
                for (int j = 0; j < n; j++) {
                    swap(A[col * n + j], A[piv * n + j]);
                    swap(inv[col * n + j], inv[piv * n + j]);
                }
            }
            cd d = A[col * n + col];
            ldet += log(abs(d));
            cd id = cd(1.0, 0.0) / d;
            for (int j = 0; j < n; j++) {
                A[col * n + j] *= id;
                inv[col * n + j] *= id;
            }
            for (int r = 0; r < n; r++) {
                if (r == col) continue;
                cd f = A[r * n + col];
                if (abs(f) == 0.0) continue;
                for (int j = 0; j < n; j++) {
                    A[r * n + j] -= f * A[col * n + j];
                    inv[r * n + j] -= f * inv[col * n + j];
                }
            }
        }
        return true;
    }

    bool recompute() {
        vector<double> M0(D0 * D0, 0.0);
        for (int a = 0; a < B; a++) {
            for (int b = 0; b < B; b++) {
                double s = 0.0;
                for (int k = 0; k < P; k++) s += c_at(a, b, k);
                M0[a * D0 + b] = s;
            }
            for (int c = 0; c < R; c++) M0[a * D0 + (B + c)] = sqrtP * u_at(a, c);
        }
        for (int r = 0; r < R; r++) {
            for (int b = 0; b < B; b++) M0[(B + r) * D0 + b] = sqrtP * v_at(r, b);
            for (int c = 0; c < R; c++) M0[(B + r) * D0 + (B + c)] = d_at(r, c);
        }
        if (!invert_real(D0, M0, inv0, ldet0)) return false;

        double tot = ldet0;
        if (has_half) {
            vector<double> MH(B * B, 0.0);
            for (int a = 0; a < B; a++)
                for (int b = 0; b < B; b++) {
                    double s = 0.0;
                    for (int k = 0; k < P; k++) s += (k & 1 ? -1.0 : 1.0) * c_at(a, b, k);
                    MH[a * B + b] = s;
                }
            if (!invert_real(B, MH, invH, ldetH)) return false;
            tot += ldetH;
        }
        for (int m = 0; m < n_cmplx; m++) {
            vector<cd> MC(B * B, cd(0.0, 0.0));
            for (int a = 0; a < B; a++)
                for (int b = 0; b < B; b++) {
                    cd s(0.0, 0.0);
                    for (int k = 0; k < P; k++) s += (double)c_at(a, b, k) * omega[m][k];
                    MC[a * B + b] = s;
                }
            if (!invert_cmplx(B, MC, invC[m], ldetC[m])) return false;
            tot += 2.0 * ldetC[m];
        }
        total_log10 = tot / log(10.0);
        return true;
    }

    inline void sm_update_real(int n, vector<double>& inv, int r, int c, double delta, double denom) {
        double scale = delta / denom;
        static double col_r[32], row_c[32];
        for (int i = 0; i < n; i++) col_r[i] = inv[i * n + r];
        for (int j = 0; j < n; j++) row_c[j] = inv[c * n + j];
        for (int i = 0; i < n; i++) {
            double f = scale * col_r[i];
            double* row_i = &inv[i * n];
            for (int j = 0; j < n; j++) row_i[j] -= f * row_c[j];
        }
    }

    inline void sm_update_cmplx(int n, vector<cd>& inv, int r, int c, cd delta, cd denom) {
        cd scale = delta / denom;
        static cd col_r[32], row_c[32];
        for (int i = 0; i < n; i++) col_r[i] = inv[i * n + r];
        for (int j = 0; j < n; j++) row_c[j] = inv[c * n + j];
        for (int i = 0; i < n; i++) {
            cd f = scale * col_r[i];
            cd* row_i = &inv[i * n];
            for (int j = 0; j < n; j++) row_i[j] -= f * row_c[j];
        }
    }

    void save_json(const string& path) {
        ofstream f(path);
        f << "{\"matrix\": [";
        for (int r = 0; r < 51; r++) {
            if (r > 0) f << ",";
            f << "[";
            for (int c = 0; c < 51; c++) {
                if (c > 0) f << ",";
                int v;
                if (r < B * P && c < B * P) {
                    int a = r / P, i = r % P, b = c / P, j = c % P;
                    v = c_at(a, b, (j - i + P) % P);
                } else if (r < B * P) {
                    v = u_at(r / P, c - B * P);
                } else if (c < B * P) {
                    v = v_at(r - B * P, c / P);
                } else {
                    v = d_at(r - B * P, c - B * P);
                }
                f << v;
            }
            f << "]";
        }
        f << "]}\n";
    }
};

int main(int argc, char** argv) {
    int B = (argc > 1) ? atoi(argv[1]) : 3;
    int P = (argc > 2) ? atoi(argv[2]) : 17;
    int R = 51 - B * P;
    int seed = (argc > 3) ? atoi(argv[3]) : 1;
    int restarts = (argc > 4) ? atoi(argv[4]) : 20;
    int steps = (argc > 5) ? atoi(argv[5]) : 400000;
    string out_path = (argc > 6) ? argv[6] : "/tmp/zp_best.json";

    mt19937_64 rng(seed * 1000003ULL + B * 97ULL + P * 1009ULL);
    uniform_real_distribution<double> U_dist(0.0, 1.0);

    Solver sol(B, P, R);
    double global_best = -1.0;
    vector<int> bestC, bestU, bestV, bestD;

    int nC = B * B * P;
    int nU = B * R;
    int nV = R * B;
    int nD = R * R;
    int total_vars = nC + nU + nV + nD;
    const double INV_LN10 = 1.0 / log(10.0);

    for (int rest = 0; rest < restarts; rest++) {
        // Initialize random invertible matrix
        do {
            for (int& x : sol.C) x = (rng() & 1) ? 1 : -1;
            for (int& x : sol.U) x = (rng() & 1) ? 1 : -1;
            for (int& x : sol.V) x = (rng() & 1) ? 1 : -1;
            for (int& x : sol.D) x = (rng() & 1) ? 1 : -1;
        } while (!sol.recompute());

        double best_here = sol.total_log10;
        double T0 = 0.15, T1 = 0.0003;
        int accepted = 0;

        for (int step = 0; step < steps; step++) {
            double T = T0 * pow(T1 / T0, (double)step / steps);
            int idx = rng() % total_vars;

            if (idx < nC) {
                int k = idx % P;
                int tmp = idx / P;
                int b = tmp % B;
                int a = tmp / B;
                int val = sol.c_at(a, b, k);
                double d0 = -2.0 * val;

                double den0 = 1.0 + d0 * sol.inv0[b * sol.D0 + a];
                if (fabs(den0) < 1e-9) continue;
                double dlog = log(fabs(den0));

                double dH = 0.0, denH = 1.0;
                if (sol.has_half) {
                    dH = (k & 1) ? (2.0 * val) : (-2.0 * val);
                    denH = 1.0 + dH * sol.invH[b * B + a];
                    if (fabs(denH) < 1e-9) continue;
                    dlog += log(fabs(denH));
                }

                static cd denC[32];
                bool bad = false;
                for (int m = 0; m < sol.n_cmplx; m++) {
                    cd dm = d0 * sol.omega[m][k];
                    cd den = cd(1.0, 0.0) + dm * sol.invC[m][b * B + a];
                    double ad = abs(den);
                    if (ad < 1e-9) { bad = true; break; }
                    denC[m] = den;
                    dlog += 2.0 * log(ad);
                }
                if (bad) continue;

                double dlog10 = dlog * INV_LN10;
                if (dlog10 >= 0.0 || U_dist(rng) < exp(dlog10 / T)) {
                    sol.c_at(a, b, k) = -val;
                    sol.sm_update_real(sol.D0, sol.inv0, a, b, d0, den0);
                    sol.ldet0 += log(fabs(den0));
                    if (sol.has_half) {
                        sol.sm_update_real(B, sol.invH, a, b, dH, denH);
                        sol.ldetH += log(fabs(denH));
                    }
                    for (int m = 0; m < sol.n_cmplx; m++) {
                        cd dm = d0 * sol.omega[m][k];
                        sol.sm_update_cmplx(B, sol.invC[m], a, b, dm, denC[m]);
                        sol.ldetC[m] += log(abs(denC[m]));
                    }
                    sol.total_log10 += dlog10;
                    accepted++;
                }
            } else {
                // Border flip (U, V, or D) -> ONLY affects mode 0!
                int r0, c0, val;
                double delta;
                int sub = idx - nC;
                if (sub < nU) {
                    int a = sub / R, c = sub % R;
                    r0 = a; c0 = B + c; val = sol.u_at(a, c);
                    delta = -2.0 * val * sol.sqrtP;
                } else if (sub < nU + nV) {
                    int s2 = sub - nU;
                    int r = s2 / B, b = s2 % B;
                    r0 = B + r; c0 = b; val = sol.v_at(r, b);
                    delta = -2.0 * val * sol.sqrtP;
                } else {
                    int s3 = sub - nU - nV;
                    int r = s3 / R, c = s3 % R;
                    r0 = B + r; c0 = B + c; val = sol.d_at(r, c);
                    delta = -2.0 * val;
                }
                double den0 = 1.0 + delta * sol.inv0[c0 * sol.D0 + r0];
                if (fabs(den0) < 1e-9) continue;
                double dlog10 = log(fabs(den0)) * INV_LN10;
                if (dlog10 >= 0.0 || U_dist(rng) < exp(dlog10 / T)) {
                    if (sub < nU) sol.u_at(sub / R, sub % R) = -val;
                    else if (sub < nU + nV) sol.v_at((sub - nU) / B, (sub - nU) % B) = -val;
                    else sol.d_at((sub - nU - nV) / R, (sub - nU - nV) % R) = -val;
                    sol.sm_update_real(sol.D0, sol.inv0, r0, c0, delta, den0);
                    sol.ldet0 += log(fabs(den0));
                    sol.total_log10 += dlog10;
                    accepted++;
                }
            }

            if ((step & 16383) == 16383) {
                sol.recompute(); // prevent floating-point drift
            }
            if (sol.total_log10 > best_here + 1e-12) {
                best_here = sol.total_log10;
                if (best_here > global_best + 1e-11) {
                    // Verify with fresh recompute
                    double chk = sol.total_log10;
                    if (sol.recompute() && sol.total_log10 > global_best + 1e-11) {
                        global_best = sol.total_log10;
                        bestC = sol.C; bestU = sol.U; bestV = sol.V; bestD = sol.D;
                        if (global_best > 43.25) {
                            sol.save_json(out_path);
                        }
                    }
                }
            }
        }
    }
    cout << "B=" << B << " P=" << P << " R=" << R << " seed=" << seed
         << " BEST=" << fixed << setprecision(12) << global_best << endl;
    return 0;
}
