// C[M,N] = op(A)[M,K] @ op(B)[K,N]  (+ bias)  (+ ReLU)        <- 90% of all training time
// U0 = A, U1 = B, U2 = C, U3 = bias
// c0 = M, c1 = N, c2 = K
// c3 flags: bit0 transpose A, bit1 transpose B, bits2-3 activation (1 = ReLU),
//           bit4 has bias, bit5 round inputs to fp16
//
// Each 16x16 thread group computes a 64x64 tile of C: every thread owns a 4x4
// block of outputs held in registers, so each value loaded into fast groupshared
// memory is reused 64 times. Built twice:
//   matmul.cso    tiles in fp32
//   matmul_h.cso  tiles in fp16 (-D XBT_HALF, SM 6.2): half the shared memory and
//                 load bandwidth; RDNA2 runs packed fp16 math at 2x rate.
//                 Accumulation always stays fp32 so training is stable.
#include "common.hlsli"

#define TILE 64
#define TK   16
#define TPB  16           // threads per side
#define RPT  4            // results per thread per side (TILE / TPB)

#ifdef XBT_HALF
typedef float16_t tile_t;
#else
typedef float tile_t;
#endif

groupshared tile_t As[TK][TILE];   // [k][m]
groupshared tile_t Bs[TK][TILE];   // [k][n]

float loadA(uint m, uint k, uint M, uint K, bool tA)
{
    if (m >= M || k >= K) return 0;
    return tA ? U0[k * M + m] : U0[m * K + k];
}
float loadB(uint k, uint n, uint K, uint N, bool tB)
{
    if (k >= K || n >= N) return 0;
    return tB ? U1[n * K + k] : U1[k * N + n];
}
float r16(float v, bool f16) { return f16 ? f16tof32(f32tof16(v)) : v; }

[numthreads(TPB, TPB, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint M = c0, N = c1, K = c2, flags = c3;
    const bool tA = (flags & 1) != 0, tB = (flags & 2) != 0;
    const uint act = (flags >> 2) & 3;
    const bool hasBias = (flags & 16) != 0, f16 = (flags & 32) != 0;

    const uint m0 = gid.y * TILE, n0 = gid.x * TILE;
    const uint lin = tid.y * TPB + tid.x;           // 0..255

    float acc[RPT][RPT];
    [unroll] for (uint i = 0; i < RPT; ++i)
        [unroll] for (uint j = 0; j < RPT; ++j) acc[i][j] = 0;

    for (uint k0 = 0; k0 < K; k0 += TK)
    {
        // 256 threads load 16x64 = 1024 values of A and of B: 4 each
        [unroll] for (uint r = 0; r < 4; ++r)
        {
            uint idx = lin + r * 256;               // 0..1023
            uint kk = idx / TILE, mm = idx % TILE;
            As[kk][mm] = (tile_t)r16(loadA(m0 + mm, k0 + kk, M, K, tA), f16);
            Bs[kk][mm] = (tile_t)r16(loadB(k0 + kk, n0 + mm, K, N, tB), f16);
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint k = 0; k < TK; ++k)
        {
            float a[RPT], b[RPT];
            [unroll] for (uint i = 0; i < RPT; ++i) a[i] = (float)As[k][tid.y + i * TPB];
            [unroll] for (uint j = 0; j < RPT; ++j) b[j] = (float)Bs[k][tid.x + j * TPB];
            [unroll] for (uint i = 0; i < RPT; ++i)
                [unroll] for (uint j = 0; j < RPT; ++j) acc[i][j] = mad(a[i], b[j], acc[i][j]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // fused epilogue: bias + activation, written once
    [unroll] for (uint i = 0; i < RPT; ++i)
    {
        uint m = m0 + tid.y + i * TPB;
        if (m >= M) continue;
        [unroll] for (uint j = 0; j < RPT; ++j)
        {
            uint n = n0 + tid.x + j * TPB;
            if (n >= N) continue;
            float v = acc[i][j];
            if (hasBias) v += U3[n];
            if (act == 1) v = max(v, 0.0);
            U2[m * N + n] = v;
        }
    }
}
