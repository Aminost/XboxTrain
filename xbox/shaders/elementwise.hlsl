// Small kernels. One file, several entry points (compiled with -E <name>).
#include "common.hlsli"

// U0 = dst, U1 = src;  c0 = n, c1 = dst offset, c2 = src offset
[numthreads(GROUP, 1, 1)]
void copy_cs(uint3 id : SV_DispatchThreadID)
{
    for (uint i = id.x; i < c0; i += c7) U0[c1 + i] = U1[c2 + i];
}

// U0 = d (in/out), U1 = activation output;  c0 = n.  ReLU'(z) = (relu(z) > 0)
[numthreads(GROUP, 1, 1)]
void relu_bwd_cs(uint3 id : SV_DispatchThreadID)
{
    for (uint i = id.x; i < c0; i += c7) if (!(U1[i] > 0)) U0[i] = 0;
}

// U0 = dZ [rows, cols], U1 = db [cols];  c0 = rows, c1 = cols.  One thread per column.
[numthreads(GROUP, 1, 1)]
void bias_grad_cs(uint3 id : SV_DispatchThreadID)
{
    for (uint j = id.x; j < c1; j += c7)
    {
        float s = 0;
        for (uint i = 0; i < c0; ++i) s += U0[i * c1 + j];
        U1[j] = s;
    }
}

// U0 = logits [rows, cols], U1 = labels (int bits), U2 = dlogits, U3 = out [2*rows]
// c0 = rows, c1 = cols. One thread per row.
[numthreads(GROUP, 1, 1)]
void softmax_ce_cs(uint3 id : SV_DispatchThreadID)
{
    const uint rows = c0, cols = c1;
    for (uint i = id.x; i < rows; i += c7)
    {
        uint base = i * cols;
        float mx = U0[base]; uint am = 0;
        for (uint j = 1; j < cols; ++j) { float v = U0[base + j]; if (v > mx) { mx = v; am = j; } }
        float s = 0;
        for (uint j = 0; j < cols; ++j) s += exp(U0[base + j] - mx);
        int y = asint(U1[i]);
        float inv = 1.0 / s;
        for (uint j = 0; j < cols; ++j)
        {
            float p = exp(U0[base + j] - mx) * inv;
            U2[base + j] = (p - ((int)j == y ? 1.0 : 0.0)) / (float)rows;
        }
        U3[i] = -log(exp(U0[base + y] - mx) * inv + 1e-12);
        U3[rows + i] = ((int)am == y) ? 1.0 : 0.0;
    }
}

// Fused AdamW: one pass over the tensor.
// U0 = param, U1 = grad, U2 = m, U3 = v, U4 = stepinfo [lr, b1, b2, eps, wd, 1/(1-b1^t), 1/(1-b2^t)]
// c0 = n
[numthreads(GROUP, 1, 1)]
void adam_cs(uint3 id : SV_DispatchThreadID)
{
    const float lr = U4[0], b1 = U4[1], b2 = U4[2], eps = U4[3], wd = U4[4], ic1 = U4[5], ic2 = U4[6];
    for (uint i = id.x; i < c0; i += c7)
    {
        float g = U1[i];
        float m = b1 * U2[i] + (1 - b1) * g;
        float v = b2 * U3[i] + (1 - b2) * g * g;
        U2[i] = m; U3[i] = v;
        float p = U0[i];
        if (wd != 0) p -= lr * wd * p;
        U0[i] = p - lr * (m * ic1) / (sqrt(v * ic2) + eps);
    }
}
