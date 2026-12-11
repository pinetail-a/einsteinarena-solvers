#include <iostream>
#include <vector>
#include <cmath>
#include <complex>
#include <random>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cstring>

using namespace std;
using cd = complex<double>;

// Punctured 52x52 -> 51x51 block-circulant solver (B*P = 52: 4x13 or 2x26)!
// M_52 is a B x B array of P x P circulant blocks (all entries in {-1, +1}).
// In the P-point DFT basis:
//   Mode m = 0: B x B real matrix M0
//   Mode m = 1..floor((P-1)/2): B x B complex matrix Mm (weight 2 in log|det|)
//   Mode m = P/2 (if P even): B x B real matrix Mhalf (weight 1)
//
// By Cramer's rule, deleting row (b*P) and column (c*P) from M_52 yields a 51x51
// submatrix M_51^{(b,c)} with EXACT determinant:
//   |det(M_51^{(b,c)})| = |det(M_52)| * |(M_52^{-1})_{c*P, b*P}|
// Since M_52^{-1} is ALSO B x B block-circulant, its (c*P, b*P) entry (shift 0) is:
//   (M_52^{-1})_{c*P, b*P} = (1/P) * ( M0^{-1}[c,b] + 2*sum_{m=1}^{n_cmplx} Re(Mm^{-1}[c,b]) + (has_half ? Mhalf^{-1}[c,b] : 0) )
// Even better: deleting row (b*P) and column (c*P + s) for ANY shift s in 0..P-1 gives:
//   (M_52^{-1})_{c*P+s, b*P} = (1/P) * ( M0^{-1}[c,b] + 2*sum_m Re(Mm^{-1}[c,b] * omega^{m*s}) + (has_half ? (-1)^s Mhalf^{-1}[c,b] : 0) )!
// So we can take max_{b, c, s} |(M_52^{-1})_{c*P+s, b*P}| (the MAXIMUM 51x51 minor over ALL 52x52 row/col deletions!!)!
// Because B <= 4, inverting seven 4x4 matrices takes < 2 microseconds, and Sherman-Morrison
// rank-1 updates make each single-bit flip O(B^2 * n_modes) ~ 0.3 microseconds!

static const double PI = acos(-1.0);
static const double INV_LN10 = 1.0 / log(10.0);

struct Solver52 {
    int B, P;
    bool has_half;
    int n_cmplx;
    vector<vector<cd>> W; // W[m][k] = exp(-2*pi*i*m*k/P)
    vector<int> C;        // size B*B*P, entries +-1

    // Mode matrices & inverses (stored row-major B*B)
    vector<double> M0, inv0;
    double ldet0;
    vector<double> Mh, invh;
    double ldeth;
    vector<vector<cd>> Mm, invm;
    vector<double> ldetm;

    double best_minor_log10;
    int best_b, best_c, best_s;

    Solver52(int B_, int P_) : B(B_), P(P_) {
        has_half = (P % 2 == 0);
        n_cmplx = (P - 1) / 2;
        W.assign(n_cmplx + 1, vector<cd>(P));
        for (int m = 0; m <= n_cmplx; m++)
            for (int k = 0; k < P; k++) {
                double ang = -2.0 * PI * m * k / P;
                W[m][k] = cd(cos(ang), sin(ang));
            }
        C.assign(B * B * P, 1);
        M0.assign(B * B, 0.0); inv0.assign(B * B, 0.0);
        if (has_half) { Mh.assign(B * B, 0.0); invh.assign(B * B, 0.0); }
        Mm.assign(n_cmplx, vector<cd>(B * B, 0.0));
        invm.assign(n_cmplx, vector<cd>(B * B, 0.0));
        ldetm.assign(n_cmplx, 0.0);
        best_minor_log10 = -1e9;
        best_b = best_c = best_s = 0;
    }

    static bool invert_real(int n, const vector<double>& A, vector<double>& inv, double& ldet) {
        vector<double> a = A;
        inv.assign(n * n, 0.0);
        for (int i = 0; i < n; i++) inv[i * n + i] = 1.0;
        ldet = 0.0;
        for (int i = 0; i < n; i++) {
            int piv = i;
            double mx = fabs(a[i * n + i]);
            for (int r = i + 1; r < n; r++) {
                double v = fabs(a[r * n + i]);
                if (v > mx) { mx = v; piv = r; }
            }
            if (mx < 1e-11) return false;
            if (piv != i) {
                for (int c = 0; c < n; c++) {
                    swap(a[i * n + c], a[piv * n + c]);
                    swap(inv[i * n + c], inv[piv * n + c]);
                }
            }
            double d = a[i * n + i];
            ldet += log(fabs(d));
            double id = 1.0 / d;
            for (int c = 0; c < n; c++) { a[i * n + c] *= id; inv[i * n + c] *= id; }
            for (int r = 0; r < n; r++) if (r != i) {
                double f = a[r * n + i];
                if (fabs(f) > 0.0) {
                    for (int c = 0; c < n; c++) {
                        a[r * n + c] -= f * a[i * n + c];
                        inv[r * n + c] -= f * inv[i * n + c];
                    }
                }
            }
        }
        return true;
    }

    static bool invert_cmplx(int n, const vector<cd>& A, vector<cd>& inv, double& ldet) {
        vector<cd> a = A;
        inv.assign(n * n, cd(0.0, 0.0));
        for (int i = 0; i < n; i++) inv[i * n + i] = cd(1.0, 0.0);
        ldet = 0.0;
        for (int i = 0; i < n; i++) {
            int piv = i;
            double mx = abs(a[i * n + i]);
            for (int r = i + 1; r < n; r++) {
                double v = abs(a[r * n + i]);
                if (v > mx) { mx = v; piv = r; }
            }
            if (mx < 1e-11) return false;
            if (piv != i) {
                for (int c = 0; c < n; c++) {
                    swap(a[i * n + c], a[piv * n + c]);
                    swap(inv[i * n + c], inv[piv * n + c]);
                }
            }
            cd d = a[i * n + i];
            ldet += log(abs(d));
            cd id = cd(1.0, 0.0) / d;
            for (int c = 0; c < n; c++) { a[i * n + c] *= id; inv[i * n + c] *= id; }
            for (int r = 0; r < n; r++) if (r != i) {
                cd f = a[r * n + i];
                if (abs(f) > 0.0) {
                    for (int c = 0; c < n; c++) {
                        a[r * n + c] -= f * a[i * n + c];
                        inv[r * n + c] -= f * inv[i * n + c];
                    }
                }
            }
        }
        return true;
    }

    double eval_best_minor() {
        double ldet52 = ldet0 + (has_half ? ldeth : 0.0);
        for (int m = 0; m < n_cmplx; m++) ldet52 += 2.0 * ldetm[m];

        double max_entry = 0.0;
        int bb = 0, bc = 0, bs = 0;
        // Inverse of circulant block (c, b) at shift s:
        //   (1/P) * (inv0[c,b] + 2*sum_{m=1}^{n_cmplx} Re(invm[m-1][c,b] * conj(W[m][s])) + (has_half ? ((-1)^s)*invh[c,b] : 0))
        // Note: W[m][k] = exp(-2*pi*i*m*k/P), so inverse DFT uses exp(+2*pi*i*m*s/P) = conj(W[m][s]).
        for (int c = 0; c < B; c++) {
            for (int b = 0; b < B; b++) {
                int idx = c * B + b;
                double v0 = inv0[idx];
                double vh = has_half ? invh[idx] : 0.0;
                for (int s = 0; s < P; s++) {
                    double acc = v0 + (has_half ? ((s & 1) ? -vh : vh) : 0.0);
                    for (int m = 0; m < n_cmplx; m++) {
                        cd z = invm[m][idx];
                        cd w = W[m + 1][s]; // conj(w) = (w.real(), -w.imag())
                        acc += 2.0 * (z.real() * w.real() + z.imag() * w.imag());
                    }
                    double av = fabs(acc);
                    if (av > max_entry) {
                        max_entry = av;
                        bb = b; bc = c; bs = s;
                    }
                }
            }
        }
        if (max_entry < 1e-12) return -1e9;
        best_b = bb; best_c = bc; best_s = bs;
        best_minor_log10 = (ldet52 + log(max_entry / P)) * INV_LN10;
        return best_minor_log10;
    }

    bool recompute() {
        fill(M0.begin(), M0.end(), 0.0);
        if (has_half) fill(Mh.begin(), Mh.end(), 0.0);
        for (int m = 0; m < n_cmplx; m++) fill(Mm[m].begin(), Mm[m].end(), cd(0.0, 0.0));
        for (int a = 0; a < B; a++) {
            for (int b = 0; b < B; b++) {
                int idx = a * B + b;
                for (int k = 0; k < P; k++) {
                    double val = C[(a * B + b) * P + k];
                    M0[idx] += val;
                    if (has_half) Mh[idx] += (k & 1) ? -val : val;
                    for (int m = 0; m < n_cmplx; m++)
                        Mm[m][idx] += val * W[m + 1][k];
                }
            }
        }
        if (!invert_real(B, M0, inv0, ldet0)) return false;
        if (has_half && !invert_real(B, Mh, invh, ldeth)) return false;
        for (int m = 0; m < n_cmplx; m++)
            if (!invert_cmplx(B, Mm[m], invm[m], ldetm[m])) return false;
        eval_best_minor();
        return true;
    }

    // Try flipping C[(a*B + b)*P + k]: returns new best_minor_log10 (or -1e9 if singular)
    // Computes trial inverses via Sherman-Morrison into scratch buffers (super fast for B<=4!).
    double try_flip(int a, int b, int k,
                    vector<double>& t_inv0, double& t_ldet0,
                    vector<double>& t_invh, double& t_ldeth,
                    vector<vector<cd>>& t_invm, vector<double>& t_ldetm) const {
        double delta = -2.0 * C[(a * B + b) * P + k];
        // Mode 0
        double den0 = 1.0 + delta * inv0[b * B + a];
        if (fabs(den0) < 1e-10) return -1e9;
        t_ldet0 = ldet0 + log(fabs(den0));
        double scale0 = delta / den0;
        for (int i = 0; i < B; i++) {
            double u = inv0[i * B + a] * scale0;
            for (int j = 0; j < B; j++)
                t_inv0[i * B + j] = inv0[i * B + j] - u * inv0[b * B + j];
        }
        // Mode half
        if (has_half) {
            double dh = (k & 1) ? -delta : delta;
            double denh = 1.0 + dh * invh[b * B + a];
            if (fabs(denh) < 1e-10) return -1e9;
            t_ldeth = ldeth + log(fabs(denh));
            double scaleh = dh / denh;
            for (int i = 0; i < B; i++) {
                double u = invh[i * B + a] * scaleh;
                for (int j = 0; j < B; j++)
                    t_invh[i * B + j] = invh[i * B + j] - u * invh[b * B + j];
            }
        }
        // Complex modes
        double ldet52 = t_ldet0 + (has_half ? t_ldeth : 0.0);
        for (int m = 0; m < n_cmplx; m++) {
            cd dm = delta * W[m + 1][k];
            cd denm = cd(1.0, 0.0) + dm * invm[m][b * B + a];
            double ad = abs(denm);
            if (ad < 1e-10) return -1e9;
            t_ldetm[m] = ldetm[m] + log(ad);
            ldet52 += 2.0 * t_ldetm[m];
            cd scalem = dm / denm;
            for (int i = 0; i < B; i++) {
                cd u = invm[m][i * B + a] * scalem;
                for (int j = 0; j < B; j++)
                    t_invm[m][i * B + j] = invm[m][i * B + j] - u * invm[m][b * B + j];
            }
        }
        // Evaluate max minor entry
        double max_entry = 0.0;
        for (int c = 0; c < B; c++) {
            for (int r = 0; r < B; r++) {
                int idx = c * B + r;
                double v0 = t_inv0[idx];
                double vh = has_half ? t_invh[idx] : 0.0;
                for (int s = 0; s < P; s++) {
                    double acc = v0 + (has_half ? ((s & 1) ? -vh : vh) : 0.0);
                    for (int m = 0; m < n_cmplx; m++) {
                        cd z = t_invm[m][idx];
                        cd w = W[m + 1][s];
                        acc += 2.0 * (z.real() * w.real() + z.imag() * w.imag());
                    }
                    double av = fabs(acc);
                    if (av > max_entry) max_entry = av;
                }
            }
        }
        if (max_entry < 1e-12) return -1e9;
        return (ldet52 + log(max_entry / P)) * INV_LN10;
    }

    // Build full 51x51 matrix for current best_b, best_c, best_s
    vector<vector<int>> build_51x51() const {
        int del_row = best_b * P;
        int del_col = best_c * P + best_s;
        vector<vector<int>> A(51, vector<int>(51));
        int rr = 0;
        for (int a = 0; a < B; a++) {
            for (int i = 0; i < P; i++) {
                int r52 = a * P + i;
                if (r52 == del_row) continue;
                int cc = 0;
                for (int b = 0; b < B; b++) {
                    for (int j = 0; j < P; j++) {
                        int c52 = b * P + j;
                        if (c52 == del_col) continue;
                        A[rr][cc] = C[(a * B + b) * P + ((j - i + P) % P)];
                        cc++;
                    }
                }
                rr++;
            }
        }
        return A;
    }
};

// Full 51x51 unrestricted Sherman-Morrison steepest ascent polish
double polish_51x51(vector<vector<int>>& A) {
    const int N = 51;
    vector<double> inv(N * N, 0.0), a(N * N, 0.0);
    for (int i = 0; i < N; i++) {
        inv[i * N + i] = 1.0;
        for (int j = 0; j < N; j++) a[i * N + j] = (double)A[i][j];
    }
    double ldet = 0.0;
    for (int i = 0; i < N; i++) {
        int piv = i;
        double mx = fabs(a[i * N + i]);
        for (int r = i + 1; r < N; r++) {
            double v = fabs(a[r * N + i]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-12) return -1e9;
        if (piv != i) {
            for (int c = 0; c < N; c++) {
                swap(a[i * N + c], a[piv * N + c]);
                swap(inv[i * N + c], inv[piv * N + c]);
            }
        }
        double d = a[i * N + i];
        ldet += log(fabs(d));
        double id = 1.0 / d;
        for (int c = 0; c < N; c++) { a[i * N + c] *= id; inv[i * N + c] *= id; }
        for (int r = 0; r < N; r++) if (r != i) {
            double f = a[r * N + i];
            if (fabs(f) > 0.0) {
                for (int c = 0; c < N; c++) {
                    a[r * N + c] -= f * a[i * N + c];
                    inv[r * N + c] -= f * inv[i * N + c];
                }
            }
        }
    }
    while (true) {
        double best_gain = 1e-9;
        int br = -1, bc = -1;
        double bden = 1.0;
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                double delta = -2.0 * A[r][c];
                double den = 1.0 + delta * inv[c * N + r];
                double ad = fabs(den);
                if (ad > 1.0 + best_gain) {
                    best_gain = ad - 1.0;
                    br = r; bc = c; bden = den;
                }
            }
        }
        if (br < 0) break;
        double delta = -2.0 * A[br][bc];
        A[br][bc] = -A[br][bc];
        ldet += log(fabs(bden));
        double sc = delta / bden;
        vector<double> col(N), row(N);
        for (int i = 0; i < N; i++) { col[i] = inv[i * N + br] * sc; row[i] = inv[bc * N + i]; }
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                inv[i * N + j] -= col[i] * row[j];
    }
    return ldet * INV_LN10;
}

int main(int argc, char** argv) {
    int B = (argc > 1) ? atoi(argv[1]) : 4;
    int P = (argc > 2) ? atoi(argv[2]) : 13;
    int restarts = (argc > 3) ? atoi(argv[3]) : 40;
    int steps = (argc > 4) ? atoi(argv[4]) : 80000;
    int seed = (argc > 5) ? atoi(argv[5]) : 42;
    string out_path = (argc > 6) ? argv[6] : "/tmp/punctured_best.json";

    mt19937_64 rng(seed);
    uniform_real_distribution<double> u01(0.0, 1.0);
    int n_vars = B * B * P;

    Solver52 sol(B, P);
    vector<double> t_inv0(B * B), t_invh(B * B);
    vector<vector<cd>> t_invm(sol.n_cmplx, vector<cd>(B * B));
    vector<double> t_ldetm(sol.n_cmplx);
    double t_ldet0 = 0, t_ldeth = 0;

    double global_best = -1e9;
    vector<int> best_C;
    double global_polished = -1e9;
    vector<vector<int>> best_A51;

    for (int r = 0; r < restarts; r++) {
        // Random nonsingular init
        do {
            for (int i = 0; i < n_vars; i++) sol.C[i] = (rng() & 1) ? 1 : -1;
        } while (!sol.recompute());

        double T_start = 0.08, T_end = 0.0003;
        for (int s = 0; s < steps; s++) {
            double frac = (double)s / steps;
            double T = T_start * pow(T_end / T_start, frac);
            int idx = rng() % n_vars;
            int a = idx / (B * P);
            int rem = idx % (B * P);
            int b = rem / P;
            int k = rem % P;
            double cand = sol.try_flip(a, b, k, t_inv0, t_ldet0, t_invh, t_ldeth, t_invm, t_ldetm);
            if (cand <= -1e8) continue;
            double diff = cand - sol.best_minor_log10;
            if (diff >= 0.0 || u01(rng) < exp(diff / T)) {
                sol.C[idx] = -sol.C[idx];
                sol.inv0.swap(t_inv0); sol.ldet0 = t_ldet0;
                if (sol.has_half) { sol.invh.swap(t_invh); sol.ldeth = t_ldeth; }
                sol.invm.swap(t_invm); sol.ldetm.swap(t_ldetm);
                sol.best_minor_log10 = cand;
            }
            if ((s & 4095) == 4095) sol.recompute();
            if (sol.best_minor_log10 > global_best + 1e-11) {
                sol.recompute();
                if (sol.best_minor_log10 > global_best + 1e-11) {
                    global_best = sol.best_minor_log10;
                    best_C = sol.C;
                }
            }
        }
        // Greedy 1-flip polish in structured space
        sol.recompute();
        while (true) {
            bool imp = false;
            for (int idx = 0; idx < n_vars; idx++) {
                int a = idx / (B * P), rem = idx % (B * P), b = rem / P, k = rem % P;
                double cand = sol.try_flip(a, b, k, t_inv0, t_ldet0, t_invh, t_ldeth, t_invm, t_ldetm);
                if (cand > sol.best_minor_log10 + 1e-10) {
                    sol.C[idx] = -sol.C[idx];
                    sol.inv0.swap(t_inv0); sol.ldet0 = t_ldet0;
                    if (sol.has_half) { sol.invh.swap(t_invh); sol.ldeth = t_ldeth; }
                    sol.invm.swap(t_invm); sol.ldetm.swap(t_ldetm);
                    sol.best_minor_log10 = cand;
                    imp = true;
                }
            }
            if (!imp) break;
        }
        sol.recompute();
        if (sol.best_minor_log10 > global_best) {
            global_best = sol.best_minor_log10;
            best_C = sol.C;
        }
        // Polish top candidates in full 51x51 space
        if (sol.best_minor_log10 > 42.90) {
            auto A51 = sol.build_51x51();
            double pscore = polish_51x51(A51);
            if (pscore > global_polished) {
                global_polished = pscore;
                best_A51 = A51;
                if (global_polished > 43.25) {
                    ofstream ofs(out_path);
                    ofs << "{\"score\": " << fixed << setprecision(12) << global_polished << ", \"matrix\": [";
                    for (int i = 0; i < 51; i++) {
                        if (i) ofs << ",";
                        ofs << "[";
                        for (int j = 0; j < 51; j++) { if (j) ofs << ","; ofs << best_A51[i][j]; }
                        ofs << "]";
                    }
                    ofs << "]}\n";
                }
            }
        }
    }
    cout << "Punctured " << B << "x" << P << "-1 (seed=" << seed << "): struct_BEST="
         << fixed << setprecision(12) << global_best
         << " | 51x51_polished_BEST=" << global_polished << endl;
    return 0;
}
