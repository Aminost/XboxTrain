// The training engine: owns the model on the GPU and records one training step.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend.h"

namespace xbt {

struct LayerSpec { uint32_t in, out, act; };
struct OptSpec { float lr, beta1, beta2, eps, weight_decay; };
struct ModelSpec {
    std::vector<LayerSpec> layers;
    uint32_t loss = 0, precision = 0, max_batch = 1024;
    OptSpec opt{};
};

class Trainer {
public:
    static constexpr int kSlots = 2;   // double buffering: GPU trains slot A while slot B fills

    Trainer(Backend& be, const ModelSpec& spec, const float* params, size_t n_params)
        : be_(be), s_(spec) {
        if (s_.layers.empty()) throw std::runtime_error("model has no layers");
        if (s_.loss != 0) throw std::runtime_error("only softmax_ce loss is supported");
        for (size_t l = 1; l < s_.layers.size(); ++l)
            if (s_.layers[l].in != s_.layers[l - 1].out) throw std::runtime_error("layer sizes do not chain");
        const uint32_t B = s_.max_batch;
        size_t expected = 0, widest = 0;
        for (auto& L : s_.layers) { expected += size_t(L.in) * L.out + L.out; widest = std::max<size_t>(widest, std::max(L.in, L.out)); }
        if (expected != n_params)
            throw std::runtime_error("expected " + std::to_string(expected) + " params, got " + std::to_string(n_params));

        for (auto& L : s_.layers) {
            Layer g;
            size_t nw = size_t(L.in) * L.out;
            g.W = be_.alloc(nw, false);  g.gW = be_.alloc(nw, false);
            g.mW = be_.alloc(nw, false); g.vW = be_.alloc(nw, false);
            g.b = be_.alloc(L.out, false);  g.gb = be_.alloc(L.out, false);
            g.mb = be_.alloc(L.out, false); g.vb = be_.alloc(L.out, false);
            g.act = be_.alloc(size_t(B) * L.out, false);
            g_.push_back(g);
        }
        d_[0] = be_.alloc(size_t(B) * widest, false);
        d_[1] = be_.alloc(size_t(B) * widest, false);
        for (int k = 0; k < kSlots; ++k) {
            Slot& sl = slot_[k];
            sl.x = be_.alloc(size_t(B) * s_.layers[0].in, true);
            sl.y = be_.alloc(B, true);
            sl.out = be_.alloc(size_t(2) * B, true);
            sl.info = be_.alloc(8, true);
        }
        staging_ = be_.alloc(n_params, true);
        n_params_ = n_params;

        // upload initial weights: staging -> W, b (one-off command list)
        std::memcpy(be_.map(staging_), params, n_params * sizeof(float));
        be_.begin_record(0);
        size_t off = 0;
        for (size_t l = 0; l < g_.size(); ++l) {
            size_t nw = size_t(s_.layers[l].in) * s_.layers[l].out;
            be_.copy(g_[l].W, 0, staging_, off, nw); off += nw;
            be_.copy(g_[l].b, 0, staging_, off, s_.layers[l].out); off += s_.layers[l].out;
        }
        be_.end_record();
        be_.submit(0, -1);
        be_.wait(-1);
    }

    // Queue one step. Returns the slot to pass to result().
    int submit(const float* x, const int32_t* y, uint32_t batch, bool train) {
        if (batch == 0 || batch > s_.max_batch)
            throw std::runtime_error("batch size " + std::to_string(batch) + " outside 1.." + std::to_string(s_.max_batch));
        int k = next_slot_; next_slot_ = (next_slot_ + 1) % kSlots;
        Slot& sl = slot_[k];
        be_.wait(k);                                   // slot free again?
        std::memcpy(be_.map(sl.x), x, size_t(batch) * s_.layers[0].in * sizeof(float));
        std::memcpy(be_.map(sl.y), y, size_t(batch) * sizeof(int32_t));
        if (train) ++t_;
        float* info = be_.map(sl.info);
        info[0] = s_.opt.lr; info[1] = s_.opt.beta1; info[2] = s_.opt.beta2;
        info[3] = s_.opt.eps; info[4] = s_.opt.weight_decay;
        info[5] = float(1.0 / (1.0 - std::pow(double(s_.opt.beta1), double(t_ ? t_ : 1))));
        info[6] = float(1.0 / (1.0 - std::pow(double(s_.opt.beta2), double(t_ ? t_ : 1))));

        uint64_t key = (uint64_t(k + 1) << 40) | (uint64_t(train) << 32) | batch;
        if (!be_.begin_record(key)) {
            record_step(sl, batch, train);
            be_.end_record();
        }
        be_.submit(key, k);
        sl.batch = batch;
        return k;
    }

    void result(int k, float& loss, float& acc) {
        be_.wait(k);
        const Slot& sl = slot_[k];
        const float* o = be_.map(sl.out);
        double ls = 0, as = 0;
        for (uint32_t i = 0; i < sl.batch; ++i) { ls += o[i]; as += o[sl.batch + i]; }
        loss = float(ls / sl.batch); acc = float(as / sl.batch);
    }

    std::vector<float> get_params() {
        be_.begin_record(0);
        size_t off = 0;
        for (size_t l = 0; l < g_.size(); ++l) {
            size_t nw = size_t(s_.layers[l].in) * s_.layers[l].out;
            be_.copy(staging_, off, g_[l].W, 0, nw); off += nw;
            be_.copy(staging_, off, g_[l].b, 0, s_.layers[l].out); off += s_.layers[l].out;
        }
        be_.end_record();
        be_.submit(0, -1);
        be_.wait(-1);
        const float* p = be_.map(staging_);
        return std::vector<float>(p, p + n_params_);
    }

    uint32_t step_count() const { return t_; }
    size_t num_params() const { return n_params_; }

private:
    struct Layer { Buf W, b, gW, gb, mW, vW, mb, vb, act; };
    struct Slot { Buf x, y, out, info; uint32_t batch = 0; };

    void record_step(const Slot& sl, uint32_t B, bool train) {
        const bool f16 = s_.precision == 1;
        const size_t L = s_.layers.size();
        // forward: act[l] = f(in @ W + b)
        for (size_t l = 0; l < L; ++l) {
            const auto& sp = s_.layers[l];
            Buf in = l == 0 ? sl.x : g_[l - 1].act;
            be_.matmul(in, g_[l].W, g_[l].act, g_[l].b, B, sp.out, sp.in, false, false, sp.act, f16);
        }
        // loss + dlogits
        int cur = 0;
        be_.softmax_ce(g_[L - 1].act, sl.y, d_[cur], sl.out, B, s_.layers[L - 1].out);
        if (!train) return;
        // backward: the same matmul, transposed
        for (size_t l = L; l-- > 0;) {
            const auto& sp = s_.layers[l];
            if (sp.act == ACT_RELU) be_.relu_backward(d_[cur], g_[l].act, size_t(B) * sp.out);
            Buf in = l == 0 ? sl.x : g_[l - 1].act;
            be_.matmul(in, d_[cur], g_[l].gW, kNone, sp.in, sp.out, B, true, false, ACT_NONE, f16);  // dW = in^T dZ
            be_.bias_grad(d_[cur], g_[l].gb, B, sp.out);                                          // db = sum dZ
            if (l > 0) {
                be_.matmul(d_[cur], g_[l].W, d_[1 - cur], kNone, B, sp.in, sp.out, false, true, ACT_NONE, f16);  // dX = dZ W^T
                cur = 1 - cur;
            }
        }
        // optimizer: one fused pass per tensor
        for (size_t l = 0; l < L; ++l) {
            const auto& sp = s_.layers[l];
            be_.adam(g_[l].W, g_[l].gW, g_[l].mW, g_[l].vW, size_t(sp.in) * sp.out, sl.info);
            be_.adam(g_[l].b, g_[l].gb, g_[l].mb, g_[l].vb, sp.out, sl.info);
        }
    }

    Backend& be_;
    ModelSpec s_;
    std::vector<Layer> g_;
    Buf d_[2]{};
    Slot slot_[kSlots];
    Buf staging_ = kNone;
    size_t n_params_ = 0;
    uint32_t t_ = 0;
    int next_slot_ = 0;
};

}  // namespace xbt
