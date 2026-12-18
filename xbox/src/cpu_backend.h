#pragma once
#include <cmath>
#include <cstring>
#include <vector>

#include "backend.h"

namespace xbt {

// Round-to-nearest-even fp32 -> fp16 -> fp32 (what the GPU sees in fp16 mode).
inline float round_fp16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = x & 0x80000000u;
    int32_t  exp  = int32_t((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    uint16_t h;
    if (((x >> 23) & 0xFF) == 0xFF) {
        h = uint16_t((sign >> 16) | 0x7C00u | (mant ? 0x200u : 0u));
    } else if (exp >= 31) {
        h = uint16_t((sign >> 16) | 0x7C00u);
    } else if (exp <= 0) {
        if (exp < -10) { h = uint16_t(sign >> 16); }
        else {
            mant |= 0x800000u;
            uint32_t shift = uint32_t(14 - exp);
            uint32_t hm = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
            if (rem > half || (rem == half && (hm & 1))) hm++;
            h = uint16_t((sign >> 16) | hm);
        }
    } else {
        uint32_t hm = mant >> 13, rem = mant & 0x1FFFu;
        uint32_t he = uint32_t(exp);
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) { hm++; if (hm == 0x400u) { hm = 0; he++; } }
        h = he >= 31 ? uint16_t((sign >> 16) | 0x7C00u) : uint16_t((sign >> 16) | (he << 10) | hm);
    }
    // back to fp32
    uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, out;
    if (e == 0) {
        if (m == 0) out = s;
        else { e = 127 - 15 + 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3FFu; out = s | (e << 23) | (m << 13); }
    } else if (e == 31) out = s | 0x7F800000u | (m << 13);
    else out = s | ((e - 15 + 127) << 23) | (m << 13);
    float r; std::memcpy(&r, &out, 4); return r;
}

class CpuBackend final : public Backend {
    std::vector<std::vector<float>> bufs_;
    float* p(Buf b) { return bufs_[size_t(b)].data(); }
public:
    const char* name() const override { return "cpu-reference"; }
    Buf alloc(size_t n, bool) override { bufs_.emplace_back(n, 0.0f); return Buf(bufs_.size() - 1); }
    float* map(Buf b) override { return p(b); }
    bool begin_record(uint64_t) override { return false; }   // execute immediately
    void end_record() override {}
    void submit(uint64_t, int) override {}
    void wait(int) override {}

    void copy(Buf d, size_t doff, Buf s, size_t soff, size_t n) override {
        std::memmove(p(d) + doff, p(s) + soff, n * sizeof(float));
    }
    void matmul(Buf A, Buf B, Buf C, Buf bias, uint32_t M, uint32_t N, uint32_t K,
                bool tA, bool tB, uint32_t act, bool fp16) override {
        const float *a = p(A), *b = p(B);
        float* c = p(C);
        std::vector<float> row(N);
        for (uint32_t i = 0; i < M; ++i) {
            std::fill(row.begin(), row.end(), 0.0f);
            for (uint32_t k = 0; k < K; ++k) {
                float av = tA ? a[size_t(k) * M + i] : a[size_t(i) * K + k];
                if (fp16) av = round_fp16(av);
                if (av == 0.0f) continue;
                for (uint32_t j = 0; j < N; ++j) {
                    float bv = tB ? b[size_t(j) * K + k] : b[size_t(k) * N + j];
                    if (fp16) bv = round_fp16(bv);
                    row[j] += av * bv;
                }
            }
            for (uint32_t j = 0; j < N; ++j) {
                float v = row[j] + (bias != kNone ? p(bias)[j] : 0.0f);
                if (act == ACT_RELU && v < 0) v = 0;
                c[size_t(i) * N + j] = v;
            }
        }
    }
    void relu_backward(Buf d, Buf a, size_t n) override {
        float *dd = p(d), *aa = p(a);
        for (size_t i = 0; i < n; ++i) if (!(aa[i] > 0)) dd[i] = 0;
    }
    void bias_grad(Buf dZ, Buf db, uint32_t rows, uint32_t cols) override {
        float *z = p(dZ), *o = p(db);
        for (uint32_t j = 0; j < cols; ++j) { float s = 0; for (uint32_t i = 0; i < rows; ++i) s += z[size_t(i) * cols + j]; o[j] = s; }
    }
    void softmax_ce(Buf logits, Buf labels, Buf dlogits, Buf out, uint32_t rows, uint32_t cols) override {
        const float* L = p(logits);
        const int32_t* y = reinterpret_cast<const int32_t*>(p(labels));
        float *D = p(dlogits), *O = p(out);
        for (uint32_t i = 0; i < rows; ++i) {
            const float* l = L + size_t(i) * cols;
            float mx = l[0]; uint32_t am = 0;
            for (uint32_t j = 1; j < cols; ++j) if (l[j] > mx) { mx = l[j]; am = j; }
            float s = 0; for (uint32_t j = 0; j < cols; ++j) s += std::exp(l[j] - mx);
            int32_t yi = y[i];
            for (uint32_t j = 0; j < cols; ++j) {
                float pj = std::exp(l[j] - mx) / s;
                D[size_t(i) * cols + j] = (pj - (int32_t(j) == yi ? 1.0f : 0.0f)) / float(rows);
            }
            O[i] = -std::log(std::exp(l[yi] - mx) / s + 1e-12f);
            O[rows + i] = (int32_t(am) == yi) ? 1.0f : 0.0f;
        }
    }
    void adam(Buf P, Buf G, Buf Mb, Buf V, size_t n, Buf S) override {
        float *pp = p(P), *g = p(G), *m = p(Mb), *v = p(V), *s = p(S);
        float lr = s[0], b1 = s[1], b2 = s[2], eps = s[3], wd = s[4], ic1 = s[5], ic2 = s[6];
        for (size_t i = 0; i < n; ++i) {
            m[i] = b1 * m[i] + (1 - b1) * g[i];
            v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
            if (wd != 0) pp[i] -= lr * wd * pp[i];
            pp[i] -= lr * (m[i] * ic1) / (std::sqrt(v[i] * ic2) + eps);
        }
    }
};

}  // namespace xbt
