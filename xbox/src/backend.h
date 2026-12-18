// GPU abstraction. Two implementations:
//   CpuBackend   - portable reference, runs anywhere (tests, development)
//   D3D12Backend - the real thing: DirectX 12 compute shaders on the Xbox GPU
//
// Recording model (this is where the speed comes from):
//   A training step is a fixed chain of ~5 dispatches per layer. The first time
//   a (slot, batch size, mode) combination is seen, the Trainer records the chain
//   into a command list. Every later step with the same key just re-submits that
//   list: zero CPU work per dispatch. Step-varying numbers (Adam bias correction)
//   live in a small GPU-visible buffer, not in the command list.
#pragma once
#include <cstddef>
#include <cstdint>

namespace xbt {

using Buf = int;          // buffer handle; -1 = none
constexpr Buf kNone = -1;

enum Act : uint32_t { ACT_NONE = 0, ACT_RELU = 1 };

class Backend {
public:
    virtual ~Backend() = default;
    virtual const char* name() const = 0;

    // io=true: CPU-visible memory (batches in, losses out). On the Xbox all
    // memory is unified, so io buffers are read directly by shaders: no copies.
    virtual Buf    alloc(size_t n_floats, bool io) = 0;
    virtual float* map(Buf b) = 0;   // io buffers only

    // Recording. begin_record returns true if `key` is already recorded
    // (caller then skips the ops). key 0 = one-off list, never cached.
    virtual bool begin_record(uint64_t key) = 0;
    virtual void end_record() = 0;
    virtual void submit(uint64_t key, int slot) = 0;  // slot -1 = one-off
    virtual void wait(int slot) = 0;                  // slot -1 = wait for everything

    // Ops (recorded, or executed immediately on the CPU backend)
    virtual void copy(Buf dst, size_t dst_off, Buf src, size_t src_off, size_t n) = 0;
    // C[M,N] = op(A)[M,K] @ op(B)[K,N] (+ bias[N]) then activation.
    // op(A) = A^T when tA (A stored [K,M]); op(B) = B^T when tB (B stored [N,K]).
    virtual void matmul(Buf A, Buf B, Buf C, Buf bias, uint32_t M, uint32_t N, uint32_t K,
                        bool tA, bool tB, uint32_t act, bool fp16) = 0;
    virtual void relu_backward(Buf d, Buf a, size_t n) = 0;                 // d *= (a > 0)
    virtual void bias_grad(Buf dZ, Buf db, uint32_t rows, uint32_t cols) = 0; // db = column sums
    // per row i: out[i] = -log softmax(logits)[y], out[rows+i] = argmax==y, dlogits = (p - onehot)/rows
    virtual void softmax_ce(Buf logits, Buf labels, Buf dlogits, Buf out, uint32_t rows, uint32_t cols) = 0;
    // stepinfo: [lr, beta1, beta2, eps, weight_decay, 1/(1-b1^t), 1/(1-b2^t)]
    virtual void adam(Buf p, Buf g, Buf m, Buf v, size_t n, Buf stepinfo) = 0;
};

}  // namespace xbt
