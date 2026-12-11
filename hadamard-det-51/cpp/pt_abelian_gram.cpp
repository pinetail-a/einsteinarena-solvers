#include <bits/stdc++.h>
using namespace std;

// Gram-Guided Parallel Tempering + Multi-Move Sherman-Morrison solver
// Objective: J(A) = ln|det(A)| - lambda * E_gram(A)
// where E_gram(A) = (1 / (51*50)) * sum_{i != j} max(0, |sigma_i sigma_j G_ij - 1| - 2)^2
// is ZERO iff G = A A^T is parity-equivalent to a {-1, +3} matrix!

using cd = complex<double>;

struct GroupSpec {
    string name;
    int P, m, f;
    vector<int> dims;
    vector<vector<int>> add, sub;
    struct CharRep {
        bool is_real;
        int weight;
        vector<double> rchi;
        vector<cd> cchi;
    };
    vector<CharRep> chars;

    void init(const string& nm, const vector<int>& d, int m_, int f_) {
        name = nm; dims = d; m = m_; f = f_;
        P = 1;
        for (int x : dims) P *= x;
        assert(m * P + f == 51);
        int K = (int)dims.size();
        auto decode = [&](int idx) {
            vector<int> v(K);
            for (int i = K - 1; i >= 0; --i) { v[i] = idx % dims[i]; idx /= dims[i]; }
            return v;
        };
        auto encode = [&](const vector<int>& v) {
            int idx = 0;
            for (int i = 0; i < K; ++i) idx = idx * dims[i] + ((v[i] % dims[i] + dims[i]) % dims[i]);
            return idx;
        };
        add.assign(P, vector<int>(P));
        sub.assign(P, vector<int>(P));
        for (int a = 0; a < P; ++a) {
            auto va = decode(a);
            for (int b = 0; b < P; ++b) {
                auto vb = decode(b);
                vector<int> vs(K), vd(K);
                for (int i = 0; i < K; ++i) {
                    vs[i] = (va[i] + vb[i]) % dims[i];
                    vd[i] = (va[i] - vb[i] + dims[i]) % dims[i];
                }
                add[a][b] = encode(vs);
                sub[a][b] = encode(vd);
            }
        }
        vector<bool> used(P, false);
        const double PI = acos(-1.0);
        for (int k = 0; k < P; ++k) {
            if (used[k]) continue;
            auto vk = decode(k);
            vector<int> vneg(K);
            for (int i = 0; i < K; ++i) vneg[i] = (dims[i] - vk[i]) % dims[i];
            int kn = encode(vneg);
            used[k] = true; used[kn] = true;
            CharRep cr;
            cr.is_real = (k == kn);
            cr.weight = cr.is_real ? 1 : 2;
            cr.rchi.resize(P); cr.cchi.resize(P);
            for (int g = 0; g < P; ++g) {
                auto vg = decode(g);
                double ang = 0.0;
                for (int i = 0; i < K; ++i) ang += 2.0 * PI * (vk[i] * vg[i]) / dims[i];
                cr.cchi[g] = cd(cos(ang), -sin(ang));
                cr.rchi[g] = cos(ang);
            }
            chars.push_back(cr);
        }
    }
};

bool invert_real(int n, const vector<double>& A, vector<double>& inv, double& logdet) {
    vector<double> M = A, I(n * n, 0.0);
    for (int i = 0; i < n; ++i) I[i * n + i] = 1.0;
    logdet = 0.0;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double mx = fabs(M[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = fabs(M[r * n + col]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-11) return false;
        if (piv != col) {
            for (int c = 0; c < n; ++c) {
                swap(M[col * n + c], M[piv * n + c]);
                swap(I[col * n + c], I[piv * n + c]);
            }
        }
        double diag = M[col * n + col];
        logdet += log(fabs(diag));
        double invd = 1.0 / diag;
        for (int c = 0; c < n; ++c) { M[col * n + c] *= invd; I[col * n + c] *= invd; }
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = M[r * n + col];
            if (f == 0.0) continue;
            for (int c = 0; c < n; ++c) { M[r * n + c] -= f * M[col * n + c]; I[r * n + c] -= f * I[col * n + c]; }
        }
    }
    inv = move(I);
    return true;
}

bool invert_complex(int n, const vector<cd>& A, vector<cd>& inv, double& logdet) {
    vector<cd> M = A, I(n * n, cd(0.0, 0.0));
    for (int i = 0; i < n; ++i) I[i * n + i] = cd(1.0, 0.0);
    logdet = 0.0;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double mx = abs(M[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = abs(M[r * n + col]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-11) return false;
        if (piv != col) {
            for (int c = 0; c < n; ++c) {
                swap(M[col * n + c], M[piv * n + c]);
                swap(I[col * n + c], I[piv * n + c]);
            }
        }
        cd diag = M[col * n + col];
        logdet += log(abs(diag));
        cd invd = cd(1.0, 0.0) / diag;
        for (int c = 0; c < n; ++c) { M[col * n + c] *= invd; I[col * n + c] *= invd; }
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            cd f = M[r * n + col];
            if (f == cd(0.0, 0.0)) continue;
            for (int c = 0; c < n; ++c) { M[r * n + c] -= f * M[col * n + c]; I[r * n + c] -= f * I[col * n + c]; }
        }
    }
    inv = move(I);
    return true;
}

inline int gram_pen(int g, int sig_prod) {
    int tg = g * sig_prod;
    int d = abs(tg - 1) - 2;
    return (d > 0) ? (d * d) : 0;
}

struct Replica {
    const GroupSpec* G;
    int m, f, P, n0, nchars;
    double sqrtP, lambda;
    vector<int8_t> B, U, V, D;

    // Row-Gram compressed representation:
    // G_oo[(r1*m + r2)*P + d] = dot(row(r1, 0), row(r2, d))
    // G_of[r*f + i] = dot(row(r, 0), fixed_row(i))
    // G_ff[i*f + j] = dot(fixed_row(i), fixed_row(j))
    // Row parity signs: sig_o[r] in {+1,-1}, sig_f[i] in {+1,-1}
    vector<int> G_oo, G_of, G_ff;
    vector<int> sig_o, sig_f;
    int64_t raw_pen = 0; // sum_{i != j} gram_pen(G_ij, sig_i*sig_j)

    // Fourier matrices & inverses
    vector<double> M0, inv0;
    double ld0;
    vector<vector<double>> Mr, invr;
    vector<vector<cd>> Mc, invc;
    vector<double> ldk;
    double total_ln = 0.0;
    double obj = 0.0;
    int accepts_since_refresh = 0;

    void init(const GroupSpec* g_, double lam_, mt19937_64& rng) {
        G = g_; m = G->m; f = G->f; P = G->P; n0 = m + f;
        nchars = (int)G->chars.size();
        sqrtP = sqrt((double)P);
        lambda = lam_;
        B.resize(m * m * P); U.resize(m * f); V.resize(f * m); D.resize(f * f);
        G_oo.resize(m * m * P); G_of.resize(m * f); G_ff.resize(f * f);
        sig_o.resize(m); sig_f.resize(f);
        Mr.resize(nchars); invr.resize(nchars);
        Mc.resize(nchars); invc.resize(nchars);
        ldk.resize(nchars);
        while (true) {
            for (auto& x : B) x = (rng() & 1) ? 1 : -1;
            for (auto& x : U) x = (rng() & 1) ? 1 : -1;
            for (auto& x : V) x = (rng() & 1) ? 1 : -1;
            for (auto& x : D) x = (rng() & 1) ? 1 : -1;
            if (recompute()) break;
        }
    }

    void recompute_gram() {
        // Compute row parity signs: sig = (-1)^(# of -1s in row)
        for (int r = 0; r < m; ++r) {
            int neg = 0;
            for (int c = 0; c < m; ++c) {
                const int8_t* bp = &B[(r * m + c) * P];
                for (int g = 0; g < P; ++g) if (bp[g] < 0) ++neg;
            }
            for (int j = 0; j < f; ++j) if (U[r * f + j] < 0) ++neg;
            sig_o[r] = (neg & 1) ? -1 : 1;
        }
        for (int i = 0; i < f; ++i) {
            int neg = 0;
            for (int c = 0; c < m; ++c) if (V[i * m + c] < 0) neg += P;
            for (int j = 0; j < f; ++j) if (D[i * f + j] < 0) ++neg;
            sig_f[i] = (neg & 1) ? -1 : 1;
        }
        // Compute G_oo
        for (int r1 = 0; r1 < m; ++r1) {
            for (int r2 = 0; r2 < m; ++r2) {
                int udot = 0;
                for (int j = 0; j < f; ++j) udot += U[r1 * f + j] * U[r2 * f + j];
                for (int d = 0; d < P; ++d) {
                    int s = udot;
                    for (int c = 0; c < m; ++c) {
                        const int8_t* b1 = &B[(r1 * m + c) * P];
                        const int8_t* b2 = &B[(r2 * m + c) * P];
                        for (int y = 0; y < P; ++y) s += b1[y] * b2[G->sub[y][d]];
                    }
                    G_oo[(r1 * m + r2) * P + d] = s;
                }
            }
        }
        // G_of
        for (int r = 0; r < m; ++r) {
            for (int i = 0; i < f; ++i) {
                int s = 0;
                for (int c = 0; c < m; ++c) {
                    int bs = 0;
                    const int8_t* bp = &B[(r * m + c) * P];
                    for (int g = 0; g < P; ++g) bs += bp[g];
                    s += bs * V[i * m + c];
                }
                for (int j = 0; j < f; ++j) s += U[r * f + j] * D[i * f + j];
                G_of[r * f + i] = s;
            }
        }
        // G_ff
        for (int i = 0; i < f; ++i) {
            for (int j = 0; j < f; ++j) {
                int s = 0;
                for (int c = 0; c < m; ++c) s += P * V[i * m + c] * V[j * m + c];
                for (int k = 0; k < f; ++k) s += D[i * f + k] * D[j * f + k];
                G_ff[i * f + j] = s;
            }
        }
        raw_pen = 0;
        for (int r1 = 0; r1 < m; ++r1) {
            for (int r2 = 0; r2 < m; ++r2) {
                int sp = sig_o[r1] * sig_o[r2];
                for (int d = 0; d < P; ++d) {
                    if (r1 == r2 && d == 0) continue;
                    raw_pen += (int64_t)P * gram_pen(G_oo[(r1 * m + r2) * P + d], sp);
                }
            }
        }
        for (int r = 0; r < m; ++r)
            for (int i = 0; i < f; ++i)
                raw_pen += 2LL * P * gram_pen(G_of[r * f + i], sig_o[r] * sig_f[i]);
        for (int i = 0; i < f; ++i)
            for (int j = 0; j < f; ++j)
                if (i != j) raw_pen += gram_pen(G_ff[i * f + j], sig_f[i] * sig_f[j]);
    }

    bool recompute() {
        M0.assign(n0 * n0, 0.0);
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < m; ++c) {
                int s = 0;
                const int8_t* bp = &B[(r * m + c) * P];
                for (int g = 0; g < P; ++g) s += bp[g];
                M0[r * n0 + c] = (double)s;
            }
            for (int j = 0; j < f; ++j) M0[r * n0 + (m + j)] = sqrtP * U[r * f + j];
        }
        for (int i = 0; i < f; ++i) {
            for (int c = 0; c < m; ++c) M0[(m + i) * n0 + c] = sqrtP * V[i * m + c];
            for (int j = 0; j < f; ++j) M0[(m + i) * n0 + (m + j)] = (double)D[i * f + j];
        }
        if (!invert_real(n0, M0, inv0, ld0)) return false;
        total_ln = ld0;
        for (int k = 1; k < nchars; ++k) {
            const auto& cr = G->chars[k];
            if (cr.is_real) {
                Mr[k].assign(m * m, 0.0);
                for (int r = 0; r < m; ++r)
                    for (int c = 0; c < m; ++c) {
                        double s = 0.0;
                        const int8_t* bp = &B[(r * m + c) * P];
                        for (int g = 0; g < P; ++g) s += bp[g] * cr.rchi[g];
                        Mr[k][r * m + c] = s;
                    }
                if (!invert_real(m, Mr[k], invr[k], ldk[k])) return false;
            } else {
                Mc[k].assign(m * m, cd(0.0, 0.0));
                for (int r = 0; r < m; ++r)
                    for (int c = 0; c < m; ++c) {
                        cd s(0.0, 0.0);
                        const int8_t* bp = &B[(r * m + c) * P];
                        for (int g = 0; g < P; ++g) s += (double)bp[g] * cr.cchi[g];
                        Mc[k][r * m + c] = s;
                    }
                if (!invert_complex(m, Mc[k], invc[k], ldk[k])) return false;
            }
            total_ln += cr.weight * ldk[k];
        }
        recompute_gram();
        obj = total_ln - lambda * ((double)raw_pen / 2550.0);
        accepts_since_refresh = 0;
        return true;
    }

    inline void sm_real(int n, vector<double>& M, vector<double>& inv, int r, int c, double delta, double denom) {
        M[r * n + c] += delta;
        double coef = delta / denom;
        double col_r[32], row_c[32];
        for (int i = 0; i < n; ++i) col_r[i] = inv[i * n + r];
        for (int j = 0; j < n; ++j) row_c[j] = inv[c * n + j];
        for (int i = 0; i < n; ++i) {
            double ci = coef * col_r[i];
            double* dst = &inv[i * n];
            for (int j = 0; j < n; ++j) dst[j] -= ci * row_c[j];
        }
    }

    inline void sm_complex(int n, vector<cd>& M, vector<cd>& inv, int r, int c, cd delta, cd denom) {
        M[r * n + c] += delta;
        cd coef = delta / denom;
        cd col_r[32], row_c[32];
        for (int i = 0; i < n; ++i) col_r[i] = inv[i * n + r];
        for (int j = 0; j < n; ++j) row_c[j] = inv[c * n + j];
        for (int i = 0; i < n; ++i) {
            cd ci = coef * col_r[i];
            cd* dst = &inv[i * n];
            for (int j = 0; j < n; ++j) dst[j] -= ci * row_c[j];
        }
    }

    // Compute delta raw_pen if row r of orbit B changes at (c, g) by sgn = -2*old_val
    // (or two bits g1, g2). Generic helper for changing orbit row r in block c!
    // Even simpler: compute new_pen_row - old_pen_row for orbit row r ONLY! (O(m*P + f)!)
    int64_t eval_orbit_row_pen_delta(int r, int c, const int8_t* new_bp, int new_sig_r) const {
        const int8_t* old_bp = &B[(r * m + c) * P];
        int old_sig_r = sig_o[r];
        int64_t delta_pen = 0;
        // 1. Self orbit (r, r), d != 0: sig_o[r]^2 = +1 always!
        for (int d = 1; d < P; ++d) {
            int old_g = G_oo[(r * m + r) * P + d];
            int dg = 0;
            for (int y = 0; y < P; ++y) {
                int yd = G->sub[y][d];
                dg += new_bp[y] * new_bp[yd] - old_bp[y] * old_bp[yd];
            }
            delta_pen += (int64_t)P * (gram_pen(old_g + dg, 1) - gram_pen(old_g, 1));
        }
        // 2. Other orbits r2 != r (counted twice: (r, r2) and (r2, r) have same multiset!)
        for (int r2 = 0; r2 < m; ++r2) {
            if (r2 == r) continue;
            const int8_t* b2 = &B[(r2 * m + c) * P];
            int old_sp = old_sig_r * sig_o[r2];
            int new_sp = new_sig_r * sig_o[r2];
            for (int d = 0; d < P; ++d) {
                int old_g = G_oo[(r * m + r2) * P + d];
                int dg = 0;
                for (int y = 0; y < P; ++y)
                    dg += (new_bp[y] - old_bp[y]) * b2[G->sub[y][d]];
                delta_pen += 2LL * P * (gram_pen(old_g + dg, new_sp) - gram_pen(old_g, old_sp));
            }
        }
        // 3. Fixed rows i = 0..f-1
        int dbs = 0;
        for (int g = 0; g < P; ++g) dbs += (new_bp[g] - old_bp[g]);
        for (int i = 0; i < f; ++i) {
            int old_g = G_of[r * f + i];
            int new_g = old_g + dbs * V[i * m + c];
            delta_pen += 2LL * P * (gram_pen(new_g, new_sig_r * sig_f[i]) - gram_pen(old_g, old_sig_r * sig_f[i]));
        }
        return delta_pen;
    }

    void apply_orbit_row_gram(int r, int c, const int8_t* old_bp, const int8_t* new_bp, int new_sig_r) {
        sig_o[r] = new_sig_r;
        for (int d = 1; d < P; ++d) {
            int dg = 0;
            for (int y = 0; y < P; ++y) {
                int yd = G->sub[y][d];
                dg += new_bp[y] * new_bp[yd] - old_bp[y] * old_bp[yd];
            }
            G_oo[(r * m + r) * P + d] += dg;
        }
        for (int r2 = 0; r2 < m; ++r2) {
            if (r2 == r) continue;
            const int8_t* b2 = &B[(r2 * m + c) * P];
            for (int d = 0; d < P; ++d) {
                int dg = 0;
                for (int y = 0; y < P; ++y)
                    dg += (new_bp[y] - old_bp[y]) * b2[G->sub[y][d]];
                G_oo[(r * m + r2) * P + d] += dg;
                int neg_d = G->sub[0][d];
                G_oo[(r2 * m + r) * P + neg_d] += dg;
            }
        }
        int dbs = 0;
        for (int g = 0; g < P; ++g) dbs += (new_bp[g] - old_bp[g]);
        for (int i = 0; i < f; ++i) G_of[r * f + i] += dbs * V[i * m + c];
    }

    bool step(double T, mt19937_64& rng, uniform_real_distribution<double>& uni) {
        int mv = rng() % 100;
        if (f == 0 && mv >= 78 && mv < 88) mv = 0;

        if (mv >= 78 && mv < 88) {
            // Border flip (U, V, D): only touches M0!
            int tot_b = 2 * m * f + f * f;
            int idx = rng() % tot_b;
            int r, c;
            double delta;
            int8_t* ptr;
            if (idx < m * f) {
                r = idx / f; c = m + (idx % f);
                ptr = &U[idx]; delta = -2.0 * (*ptr) * sqrtP;
            } else if (idx < 2 * m * f) {
                int id2 = idx - m * f;
                r = m + (id2 / m); c = id2 % m;
                ptr = &V[id2]; delta = -2.0 * (*ptr) * sqrtP;
            } else {
                int id2 = idx - 2 * m * f;
                r = m + (id2 / f); c = m + (id2 % f);
                ptr = &D[id2]; delta = -2.0 * (*ptr);
            }
            double denom = 1.0 + delta * inv0[c * n0 + r];
            if (fabs(denom) < 1e-10) return false;
            double dln = log(fabs(denom));
            // Temporarily flip and recompute gram penalty (rare: 10% of moves)
            int64_t old_pen = raw_pen;
            *ptr = -(*ptr);
            recompute_gram();
            double dobj = dln - lambda * ((double)(raw_pen - old_pen) / 2550.0);
            if (dobj >= 0.0 || uni(rng) < exp(dobj / T)) {
                sm_real(n0, M0, inv0, r, c, delta, denom);
                ld0 += dln; total_ln += dln; obj += dobj;
                if (++accepts_since_refresh >= 2500) recompute();
                return true;
            } else {
                *ptr = -(*ptr);
                recompute_gram();
                return false;
            }
        }

        int r = rng() % m;
        int c = rng() % m;
        int8_t* bp = &B[(r * m + c) * P];
        int8_t new_bp[16];
        for (int g = 0; g < P; ++g) new_bp[g] = bp[g];

        double d0 = 0.0, denom0 = 1.0, dln = 0.0;
        double dr[16], denomr[16];
        cd dc[16], denomc[16];
        int new_sig_r = sig_o[r];
        bool touches_m0 = false;

        if (mv < 52) {
            int g = rng() % P;
            new_bp[g] = -bp[g];
            new_sig_r = -sig_o[r];
            touches_m0 = true;
            double sgn = -2.0 * bp[g];
            d0 = sgn;
            denom0 = 1.0 + d0 * inv0[c * n0 + r];
            if (fabs(denom0) < 1e-10) return false;
            dln = log(fabs(denom0));
            for (int k = 1; k < nchars; ++k) {
                const auto& cr = G->chars[k];
                if (cr.is_real) {
                    dr[k] = sgn * cr.rchi[g];
                    denomr[k] = 1.0 + dr[k] * invr[k][c * m + r];
                    if (fabs(denomr[k]) < 1e-10) return false;
                    dln += cr.weight * log(fabs(denomr[k]));
                } else {
                    dc[k] = sgn * cr.cchi[g];
                    denomc[k] = cd(1.0, 0.0) + dc[k] * invc[k][c * m + r];
                    double ad = abs(denomc[k]);
                    if (ad < 1e-10) return false;
                    dln += cr.weight * log(ad);
                }
            }
        } else if (mv < 78) {
            int g1 = rng() % P, g2 = rng() % P;
            if (g1 == g2 || bp[g1] == bp[g2]) return false;
            new_bp[g1] = -bp[g1]; new_bp[g2] = -bp[g2];
            double s1 = -2.0 * bp[g1];
            for (int k = 1; k < nchars; ++k) {
                const auto& cr = G->chars[k];
                if (cr.is_real) {
                    dr[k] = s1 * (cr.rchi[g1] - cr.rchi[g2]);
                    denomr[k] = 1.0 + dr[k] * invr[k][c * m + r];
                    if (fabs(denomr[k]) < 1e-10) return false;
                    dln += cr.weight * log(fabs(denomr[k]));
                } else {
                    dc[k] = s1 * (cr.cchi[g1] - cr.cchi[g2]);
                    denomc[k] = cd(1.0, 0.0) + dc[k] * invc[k][c * m + r];
                    double ad = abs(denomc[k]);
                    if (ad < 1e-10) return false;
                    dln += cr.weight * log(ad);
                }
            }
        } else if (mv < 94) {
            int h = 1 + (rng() % (P - 1));
            for (int g = 0; g < P; ++g) new_bp[g] = bp[G->sub[g][h]];
            for (int k = 1; k < nchars; ++k) {
                const auto& cr = G->chars[k];
                if (cr.is_real) {
                    dr[k] = (cr.rchi[h] - 1.0) * Mr[k][r * m + c];
                    denomr[k] = 1.0 + dr[k] * invr[k][c * m + r];
                    if (fabs(denomr[k]) < 1e-10) return false;
                    dln += cr.weight * log(fabs(denomr[k]));
                } else {
                    dc[k] = (cr.cchi[h] - cd(1.0, 0.0)) * Mc[k][r * m + c];
                    denomc[k] = cd(1.0, 0.0) + dc[k] * invc[k][c * m + r];
                    double ad = abs(denomc[k]);
                    if (ad < 1e-10) return false;
                    dln += cr.weight * log(ad);
                }
            }
        } else {
            for (int g = 0; g < P; ++g) new_bp[g] = -bp[g];
            if (P & 1) new_sig_r = -sig_o[r];
            touches_m0 = true;
            d0 = -2.0 * M0[r * n0 + c];
            denom0 = 1.0 + d0 * inv0[c * n0 + r];
            if (fabs(denom0) < 1e-10) return false;
            dln = log(fabs(denom0));
            for (int k = 1; k < nchars; ++k) {
                const auto& cr = G->chars[k];
                if (cr.is_real) {
                    dr[k] = -2.0 * Mr[k][r * m + c];
                    denomr[k] = 1.0 + dr[k] * invr[k][c * m + r];
                    if (fabs(denomr[k]) < 1e-10) return false;
                    dln += cr.weight * log(fabs(denomr[k]));
                } else {
                    dc[k] = -2.0 * Mc[k][r * m + c];
                    denomc[k] = cd(1.0, 0.0) + dc[k] * invc[k][c * m + r];
                    double ad = abs(denomc[k]);
                    if (ad < 1e-10) return false;
                    dln += cr.weight * log(ad);
                }
            }
        }

        int64_t dpen = (lambda > 0.0) ? eval_orbit_row_pen_delta(r, c, new_bp, new_sig_r) : 0;
        double dobj = dln - lambda * ((double)dpen / 2550.0);
        if (dobj >= 0.0 || uni(rng) < exp(dobj / T)) {
            int8_t old_bp[16];
            for (int g = 0; g < P; ++g) old_bp[g] = bp[g];
            if (lambda > 0.0) {
                apply_orbit_row_gram(r, c, old_bp, new_bp, new_sig_r);
                raw_pen += dpen;
            }
            for (int g = 0; g < P; ++g) bp[g] = new_bp[g];
            if (touches_m0 && d0 != 0.0) {
                sm_real(n0, M0, inv0, r, c, d0, denom0);
                ld0 += log(fabs(denom0));
            }
            for (int k = 1; k < nchars; ++k) {
                const auto& cr = G->chars[k];
                if (cr.is_real) {
                    if (dr[k] != 0.0) {
                        sm_real(m, Mr[k], invr[k], r, c, dr[k], denomr[k]);
                        ldk[k] += log(fabs(denomr[k]));
                    }
                } else {
                    if (abs(dc[k]) > 0.0) {
                        sm_complex(m, Mc[k], invc[k], r, c, dc[k], denomc[k]);
                        ldk[k] += log(abs(denomc[k]));
                    }
                }
            }
            total_ln += dln;
            obj += dobj;
            if (++accepts_since_refresh >= 2500) recompute();
            return true;
        }
        return false;
    }

    void save_json(const string& path) const {
        vector<vector<int>> A(51, vector<int>(51, 0));
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < m; ++c) {
                const int8_t* bp = &B[(r * m + c) * P];
                for (int x = 0; x < P; ++x)
                    for (int y = 0; y < P; ++y)
                        A[r * P + x][c * P + y] = bp[G->sub[y][x]];
            }
            for (int j = 0; j < f; ++j)
                for (int x = 0; x < P; ++x)
                    A[r * P + x][m * P + j] = U[r * f + j];
        }
        for (int i = 0; i < f; ++i) {
            for (int c = 0; c < m; ++c)
                for (int y = 0; y < P; ++y)
                    A[m * P + i][c * P + y] = V[i * m + c];
            for (int j = 0; j < f; ++j)
                A[m * P + i][m * P + j] = D[i * f + j];
        }
        ofstream out(path);
        out << "{\"matrix\":[\n";
        for (int i = 0; i < 51; ++i) {
            out << "[";
            for (int j = 0; j < 51; ++j) out << A[i][j] << (j + 1 < 51 ? "," : "");
            out << "]" << (i + 1 < 51 ? ",\n" : "\n");
        }
        out << "]}\n";
    }
};

int main(int argc, char** argv) {
    if (argc < 6) {
        cerr << "Usage: " << argv[0] << " <group> <seconds> <lambda> <seed> <out_json> [R] [Tmax]\n";
        return 1;
    }
    string gname = argv[1];
    double max_sec = atof(argv[2]);
    double lambda = atof(argv[3]);
    uint64_t seed = stoull(argv[4]);
    string out_json = argv[5];
    int R = (argc >= 7) ? atoi(argv[6]) : 16;
    double Tmax = (argc >= 8) ? atof(argv[7]) : 1.5;

    GroupSpec G;
    if (gname == "Z7") G.init("Z7", {7}, 7, 2);
    else if (gname == "Z5") G.init("Z5", {5}, 10, 1);
    else if (gname == "Z2x2x2") G.init("Z2x2x2", {2, 2, 2}, 6, 3);
    else if (gname == "Z4x2") G.init("Z4x2", {4, 2}, 6, 3);
    else if (gname == "Z8") G.init("Z8", {8}, 6, 3);
    else if (gname == "Z6") G.init("Z6", {6}, 8, 3);
    else if (gname == "Z2x2") G.init("Z2x2", {2, 2}, 12, 3);
    else if (gname == "Z4") G.init("Z4", {4}, 12, 3);
    else if (gname == "Z3_16") G.init("Z3_16", {3}, 16, 3);
    else if (gname == "Z3_17") G.init("Z3_17", {3}, 17, 0);
    else { cerr << "Unknown group\n"; return 1; }

    mt19937_64 rng(seed);
    uniform_real_distribution<double> uni(0.0, 1.0);

    vector<double> temps(R);
    double Tmin = 0.002;
    for (int i = 0; i < R; ++i)
        temps[i] = Tmin * pow(Tmax / Tmin, (double)i / max(1, R - 1));

    vector<Replica> reps(R);
    for (int i = 0; i < R; ++i) reps[i].init(&G, lambda, rng);

    const double INV_LN10 = 1.0 / log(10.0);
    double best_ln = -1e18;
    int64_t best_pen = 1e18;
    Replica best_rep = reps[0];

    auto t0 = chrono::steady_clock::now();
    uint64_t total_steps = 0, total_swaps = 0, accepted_swaps = 0;
    int sweep_len = 200;

    while (true) {
        for (int i = 0; i < R; ++i) {
            for (int s = 0; s < sweep_len; ++s) {
                reps[i].step(temps[i], rng, uni);
                ++total_steps;
            }
            if (reps[i].total_ln > best_ln) {
                if (reps[i].recompute() && reps[i].total_ln > best_ln) {
                    best_ln = reps[i].total_ln;
                    best_rep = reps[i];
                    double sc = best_ln * INV_LN10;
                    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                    cout << fixed << setprecision(9)
                         << "[" << gname << " lam=" << setprecision(1) << lambda << " t=" << elapsed << "s] "
                         << "NEW BEST = " << setprecision(9) << sc
                         << " (raw_pen=" << reps[i].raw_pen << ", rep=" << i << ")" << endl;
                    if (sc > 43.25) best_rep.save_json(out_json);
                }
            }
            if (reps[i].raw_pen < best_pen) best_pen = reps[i].raw_pen;
        }
        int parity = (total_swaps / max(1, R / 2)) & 1;
        for (int i = parity; i + 1 < R; i += 2) {
            ++total_swaps;
            double dE = reps[i + 1].obj - reps[i].obj;
            double dBeta = (1.0 / temps[i]) - (1.0 / temps[i + 1]);
            double log_acc = dBeta * dE;
            if (log_acc >= 0.0 || uni(rng) < exp(log_acc)) {
                swap(reps[i], reps[i + 1]);
                ++accepted_swaps;
            }
        }
        if (chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= max_sec) break;
    }

    best_rep.recompute();
    best_rep.save_json(out_json);
    cout << fixed << setprecision(9)
         << "FINAL [" << gname << " lam=" << setprecision(1) << lambda << "] best=" << setprecision(9) << (best_rep.total_ln * INV_LN10)
         << " best_raw_pen=" << best_rep.raw_pen << " min_pen_seen=" << best_pen
         << " steps=" << total_steps
         << " swap_acc=" << setprecision(1) << (100.0 * accepted_swaps / max<uint64_t>(1, total_swaps)) << "%" << endl;
    return 0;
}
