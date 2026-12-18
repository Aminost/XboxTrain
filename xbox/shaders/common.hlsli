// Shared binding layout for every XboxTrain kernel.
// Root signature: 8 root constants (b0) + 5 root UAVs (u0..u4).
cbuffer Consts : register(b0)
{
    uint c0, c1, c2, c3, c4, c5, c6, c7;
};
RWStructuredBuffer<float> U0 : register(u0);
RWStructuredBuffer<float> U1 : register(u1);
RWStructuredBuffer<float> U2 : register(u2);
RWStructuredBuffer<float> U3 : register(u3);
RWStructuredBuffer<float> U4 : register(u4);

#define GROUP 256
// elementwise kernels use a grid-stride loop: c7 = total threads in the dispatch
