#include <bits/stdc++.h>
using namespace std;

// Fast Parallel Tempering + Multi-Move O(1)-proposal Sherman-Morrison solver
// for 51x51 {+1,-1} matrices invariant under ANY finite abelian group G of order P
// acting as m orbits of size P + f fixed rows/cols (m*P + f = 51).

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

struct Replica {
    const GroupSpec* G;
    int m, f, P, n0, nchars;
    double sqrtP;
    vector<int8_t> B, U, V, D;
    vector<double> M0, inv0;
    double ld0;
    vector<vector<double>> Mr, invr;
    vector<vector<cd>> Mc, invc;
    vector<double> ldk;
    double total_ln;
    int accepts_since_refresh = 0;

    void init(const GroupSpec* g_, mt19937_64& rng) {
        G = g_; m = G->m; f = G->f; P = G->P; n0 = m + f;
        nchars = (int)G->chars.size();
        sqrtP = sqrt((double)P);
        B.resize(m * m * P); U.resize(m * f); V.resize(f * m); D.resize(f * f);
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

    bool step(double T, mt19937_64& rng, uniform_real_distribution<double>& uni) {
        int mv = rng() % 100;
        if (f == 0 && mv >= 72 && mv < 86) mv = 0;

        if (mv >= 72 && mv < 86) {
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
            if (dln >= 0.0 || uni(rng) < exp(dln / T)) {
                *ptr = -(*ptr);
                sm_real(n0, M0, inv0, r, c, delta, denom);
                ld0 += dln; total_ln += dln;
                if (++accepts_since_refresh >= 2500) recompute();
                return true;
            }
            return false;
        }

        int r = rng() % m;
        int c = rng() % m;
        int8_t* bp = &B[(r * m + c) * P];

        double d0 = 0.0, denom0 = 1.0, dln = 0.0;
        double dr[32], denomr[32];
        cd dc[32], denomc[32];

        if (mv < 48) {
            int g = rng() % P;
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
            if (dln >= 0.0 || uni(rng) < exp(dln / T)) {
                bp[g] = -bp[g];
                sm_real(n0, M0, inv0, r, c, d0, denom0);
                ld0 += log(fabs(denom0));
                for (int k = 1; k < nchars; ++k) {
                    const auto& cr = G->chars[k];
                    if (cr.is_real) { sm_real(m, Mr[k], invr[k], r, c, dr[k], denomr[k]); ldk[k] += log(fabs(denomr[k])); }
                    else { sm_complex(m, Mc[k], invc[k], r, c, dc[k], denomc[k]); ldk[k] += log(abs(denomc[k])); }
                }
                total_ln += dln;
                if (++accepts_since_refresh >= 2500) recompute();
                return true;
            }
            return false;
        } else if (mv < 72) {
            int g1 = rng() % P, g2 = rng() % P;
            if (g1 == g2 || bp[g1] == bp[g2]) return false;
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
            if (dln >= 0.0 || uni(rng) < exp(dln / T)) {
                bp[g1] = -bp[g1]; bp[g2] = -bp[g2];
                for (int k = 1; k < nchars; ++k) {
                    const auto& cr = G->chars[k];
                    if (cr.is_real) { if (dr[k] != 0.0) { sm_real(m, Mr[k], invr[k], r, c, dr[k], denomr[k]); ldk[k] += log(fabs(denomr[k])); } }
                    else { if (abs(dc[k]) > 0.0) { sm_complex(m, Mc[k], invc[k], r, c, dc[k], denomc[k]); ldk[k] += log(abs(denomc[k])); } }
                }
                total_ln += dln;
                if (++accepts_since_refresh >= 2500) recompute();
                return true;
            }
            return false;
        } else if (mv < 94) {
            int h = 1 + (rng() % (P - 1));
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
            if (dln >= 0.0 || uni(rng) < exp(dln / T)) {
                int8_t tmp[32];
                for (int g = 0; g < P; ++g) tmp[g] = bp[G->sub[g][h]];
                for (int g = 0; g < P; ++g) bp[g] = tmp[g];
                for (int k = 1; k < nchars; ++k) {
                    const auto& cr = G->chars[k];
                    if (cr.is_real) { if (dr[k] != 0.0) { sm_real(m, Mr[k], invr[k], r, c, dr[k], denomr[k]); ldk[k] += log(fabs(denomr[k])); } }
                    else { if (abs(dc[k]) > 0.0) { sm_complex(m, Mc[k], invc[k], r, c, dc[k], denomc[k]); ldk[k] += log(abs(denomc[k])); } }
                }
                total_ln += dln;
                if (++accepts_since_refresh >= 2500) recompute();
                return true;
            }
            return false;
        } else {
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
            if (dln >= 0.0 || uni(rng) < exp(dln / T)) {
                for (int g = 0; g < P; ++g) bp[g] = -bp[g];
                sm_real(n0, M0, inv0, r, c, d0, denom0);
                ld0 += log(fabs(denom0));
                for (int k = 1; k < nchars; ++k) {
                    const auto& cr = G->chars[k];
                    if (cr.is_real) { sm_real(m, Mr[k], invr[k], r, c, dr[k], denomr[k]); ldk[k] += log(fabs(denomr[k])); }
                    else { sm_complex(m, Mc[k], invc[k], r, c, dc[k], denomc[k]); ldk[k] += log(abs(denomc[k])); }
                }
                total_ln += dln;
                if (++accepts_since_refresh >= 2500) recompute();
                return true;
            }
            return false;
        }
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
    if (argc < 5) {
        cerr << "Usage: " << argv[0] << " <group> <seconds> <seed> <out_json> [R] [Tmax]\n";
        return 1;
    }
    string gname = argv[1];
    double max_sec = atof(argv[2]);
    uint64_t seed = stoull(argv[3]);
    string out_json = argv[4];
    int R = (argc >= 6) ? atoi(argv[5]) : 16;
    double Tmax = (argc >= 7) ? atof(argv[6]) : 0.8;

    GroupSpec G;
    // 2x24+3 (117 bits!)
    if (gname == "Z24") G.init("Z24", {24}, 2, 3);
    else if (gname == "Z12x2") G.init("Z12x2", {12, 2}, 2, 3);
    else if (gname == "Z6x2x2") G.init("Z6x2x2", {6, 2, 2}, 2, 3);
    // 3x16+3 (171 bits!)
    else if (gname == "Z16") G.init("Z16", {16}, 3, 3);
    else if (gname == "Z8x2") G.init("Z8x2", {8, 2}, 3, 3);
    else if (gname == "Z4x4") G.init("Z4x4", {4, 4}, 3, 3);
    else if (gname == "Z4x2x2") G.init("Z4x2x2", {4, 2, 2}, 3, 3);
    else if (gname == "Z2x2x2x2") G.init("Z2x2x2x2", {2, 2, 2, 2}, 3, 3);
    // 3x15+6 (207 bits!)
    else if (gname == "Z15") G.init("Z15", {15}, 3, 6);
    // 4x12+3 (225 bits!)
    else if (gname == "Z12") G.init("Z12", {12}, 4, 3);
    else if (gname == "Z6x2") G.init("Z6x2", {6, 2}, 4, 3);
    // 5x10+1 (261 bits!)
    else if (gname == "Z10") G.init("Z10", {10}, 5, 1);
    // 6x8+3 (333 bits)
    else if (gname == "Z2x2x2") G.init("Z2x2x2", {2, 2, 2}, 6, 3);
    else if (gname == "Z4x2") G.init("Z4x2", {4, 2}, 6, 3);
    else if (gname == "Z8") G.init("Z8", {8}, 6, 3);
    // 7x7+2 (375 bits)
    else if (gname == "Z7") G.init("Z7", {7}, 7, 2);
    // 8x6+3 (441 bits)
    else if (gname == "Z6") G.init("Z6", {6}, 8, 3);
    // 10x5+1 (521 bits)
    else if (gname == "Z5") G.init("Z5", {5}, 10, 1);
    else { cerr << "Unknown group: " << gname << "\n"; return 1; }

    mt19937_64 rng(seed);
    uniform_real_distribution<double> uni(0.0, 1.0);

    vector<double> temps(R);
    double Tmin = 0.0005;
    for (int i = 0; i < R; ++i)
        temps[i] = Tmin * pow(Tmax / Tmin, (double)i / max(1, R - 1));

    vector<Replica> reps(R);
    for (int i = 0; i < R; ++i) reps[i].init(&G, rng);

    const double INV_LN10 = 1.0 / log(10.0);
    double best_ln = -1e18;
    Replica best_rep = reps[0];

    auto t0 = chrono::steady_clock::now();
    uint64_t total_steps = 0, total_swaps = 0, accepted_swaps = 0;
    int sweep_len = 250;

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
                    if (sc > 43.30) {
                        double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                        cout << fixed << setprecision(9)
                             << "[" << gname << " t=" << setprecision(1) << elapsed << "s] NEW BEST = "
                             << setprecision(9) << sc << " (rep " << i << ")" << endl;
                        best_rep.save_json(out_json);
                    }
                }
            }
        }
        int parity = (total_swaps / max(1, R / 2)) & 1;
        for (int i = parity; i + 1 < R; i += 2) {
            ++total_swaps;
            double dE = reps[i + 1].total_ln - reps[i].total_ln;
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
         << "FINAL [" << gname << "] best=" << (best_rep.total_ln * INV_LN10)
         << " steps=" << total_steps
         << " swap_acc=" << setprecision(1) << (100.0 * accepted_swaps / max<uint64_t>(1, total_swaps)) << "%" << endl;
    return 0;
}
