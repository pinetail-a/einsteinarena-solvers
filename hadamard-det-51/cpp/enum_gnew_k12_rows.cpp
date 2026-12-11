#include <bits/stdc++.h>
using namespace std;

// Exact Meet-in-the-Middle enumeration of all x in {+1, -1}^51
// satisfying A_15 * x == target (default: all -1).
// Left half: cols 0..23 (2^24 states), Right half: cols 24..50 (2^27 states).

struct Entry {
    uint64_t key;
    uint32_t mask;
};

int main(int argc, char** argv) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <a15_path> <out_path> [t0..t14]\n";
        return 1;
    }
    string a15_path = argv[1];
    string out_path = argv[2];

    int target[15];
    if (argc >= 18) {
        for (int i = 0; i < 15; i++) target[i] = atoi(argv[3 + i]);
    } else {
        for (int i = 0; i < 15; i++) target[i] = -1;
    }

    int A[15][51];
    ifstream ifs(a15_path);
    if (!ifs) {
        cerr << "Failed to open " << a15_path << "\n";
        return 1;
    }
    for (int i = 0; i < 15; i++) {
        for (int c = 0; c < 51; c++) {
            if (!(ifs >> A[i][c])) {
                cerr << "Failed reading A[" << i << "][" << c << "]\n";
                return 1;
            }
            if (A[i][c] != 1 && A[i][c] != -1) {
                cerr << "Invalid entry A[" << i << "][" << c << "]=" << A[i][c] << "\n";
                return 1;
            }
        }
    }

    auto t_start = chrono::steady_clock::now();

    // Random 64-bit hash weights R[0..14]
    mt19937_64 rng(0x9E3779B97F4A7C15ULL);
    uint64_t R[15];
    for (int i = 0; i < 15; i++) {
        R[i] = rng();
        if (R[i] == 0) R[i] = 1;
    }

    uint64_t K[51];
    for (int c = 0; c < 51; c++) {
        uint64_t s = 0;
        for (int i = 0; i < 15; i++) {
            s += (uint64_t)(int64_t)A[i][c] * R[i];
        }
        K[c] = s;
    }

    uint64_t target_key = 0;
    for (int i = 0; i < 15; i++) {
        target_key += (uint64_t)(int64_t)target[i] * R[i];
    }

    const int NL = 24;
    const int NR = 27;
    const uint32_t ML = 1u << NL;
    const uint32_t MR = 1u << NR;

    uint64_t twoK[51];
    for (int c = 0; c < 51; c++) twoK[c] = K[c] << 1;

    uint64_t base_L = 0;
    for (int c = 0; c < NL; c++) base_L -= K[c];
    uint64_t base_R = 0;
    for (int c = NL; c < 51; c++) base_R -= K[c];

    // Enumerate left half (2^24) in Gray code order
    vector<Entry> L(ML);
    uint32_t g_prev = 0;
    uint64_t cur_key = base_L;
    L[0] = {cur_key, 0};
    for (uint32_t idx = 1; idx < ML; idx++) {
        uint32_t g = idx ^ (idx >> 1);
        int bit = __builtin_ctz(idx);
        if (g & (1u << bit)) cur_key += twoK[bit];
        else cur_key -= twoK[bit];
        L[idx] = {cur_key, g};
        g_prev = g;
    }
    (void)g_prev;

    sort(L.begin(), L.end(), [](const Entry& a, const Entry& b) {
        return a.key < b.key;
    });

    // 16-bit prefix bucket index for O(1) slice lookup
    vector<uint32_t> head(65537, 0);
    for (uint32_t i = 0; i < ML; i++) {
        head[(L[i].key >> 48) + 1]++;
    }
    for (int b = 1; b <= 65536; b++) {
        head[b] += head[b - 1];
    }

    ofstream ofs(out_path);
    if (!ofs) {
        cerr << "Failed to open output " << out_path << "\n";
        return 1;
    }

    const uint64_t MAX_SOLUTIONS = 50000000ULL;
    uint64_t n_sols = 0;
    bool aborted = false;

    auto verify_and_emit = [&](uint32_t lmask, uint32_t rmask) {
        int x[51];
        for (int c = 0; c < NL; c++) x[c] = ((lmask >> c) & 1u) ? 1 : -1;
        for (int c = 0; c < NR; c++) x[NL + c] = ((rmask >> c) & 1u) ? 1 : -1;
        for (int i = 0; i < 15; i++) {
            int dot = 0;
            for (int c = 0; c < 51; c++) dot += A[i][c] * x[c];
            if (dot != target[i]) return;
        }
        if (n_sols >= MAX_SOLUTIONS) {
            aborted = true;
            return;
        }
        for (int c = 0; c < 51; c++) {
            ofs << (c ? " " : "") << x[c];
        }
        ofs << "\n";
        n_sols++;
    };

    auto check_right = [&](uint64_t rkey, uint32_t rmask) {
        uint64_t need = target_key - rkey;
        uint32_t hi = (uint32_t)(need >> 48);
        uint32_t lo = head[hi], hi_end = head[hi + 1];
        if (lo == hi_end) return;
        // Binary search in [lo, hi_end)
        uint32_t l = lo, r = hi_end;
        while (l < r) {
            uint32_t mid = l + ((r - l) >> 1);
            if (L[mid].key < need) l = mid + 1;
            else r = mid;
        }
        while (l < hi_end && L[l].key == need) {
            verify_and_emit(L[l].mask, rmask);
            if (aborted) return;
            l++;
        }
    };

    cur_key = base_R;
    check_right(cur_key, 0);
    for (uint32_t idx = 1; idx < MR && !aborted; idx++) {
        uint32_t g = idx ^ (idx >> 1);
        int bit = __builtin_ctz(idx);
        if (g & (1u << bit)) cur_key += twoK[NL + bit];
        else cur_key -= twoK[NL + bit];
        check_right(cur_key, g);
    }

    auto t_end = chrono::steady_clock::now();
    double elapsed = chrono::duration<double>(t_end - t_start).count();
    if (aborted) {
        cout << "WARNING: aborted at >" << MAX_SOLUTIONS << " solutions! (" << elapsed << "s)" << endl;
        return 2;
    }
    cout << "Enumerated " << n_sols << " exact solutions in " << fixed << setprecision(2) << elapsed << "s -> " << out_path << endl;
    return 0;
}
