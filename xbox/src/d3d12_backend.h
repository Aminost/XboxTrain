// DirectX 12 compute backend: runs the training step on the Xbox GPU.
// Same code also runs on any Windows PC with a D3D12 GPU (useful for testing).
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "backend.h"

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

namespace xbt {

using Microsoft::WRL::ComPtr;

inline void hr_check(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s failed (hr=0x%08lx)", what, static_cast<unsigned long>(hr));
        throw std::runtime_error(buf);
    }
}

class D3D12Backend final : public Backend {
public:
    explicit D3D12Backend(const std::string& shader_dir) {
        hr_check(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)), "D3D12CreateDevice");
        D3D12_FEATURE_DATA_ARCHITECTURE arch{};
        dev_->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof arch);
        uma_ = arch.UMA != 0;   // true on Xbox: CPU and GPU share the same memory

        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        hr_check(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)), "CreateCommandQueue");
        hr_check(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)), "CreateFence");
        event_ = CreateEventEx(nullptr, nullptr, 0, EVENT_ALL_ACCESS);

        make_root_signature();
        pso_matmul_   = make_pso(shader_dir + "/matmul.cso");
        pso_matmul_h_ = try_pso(shader_dir + "/matmul_h.cso");  // needs SM 6.2 + native fp16
        pso_copy_     = make_pso(shader_dir + "/copy.cso");
        pso_relu_bwd_ = make_pso(shader_dir + "/relu_bwd.cso");
        pso_bias_     = make_pso(shader_dir + "/bias_grad.cso");
        pso_softmax_  = make_pso(shader_dir + "/softmax_ce.cso");
        pso_adam_     = make_pso(shader_dir + "/adam.cso");
        dummy_ = alloc(64, false);
    }
    ~D3D12Backend() override {
        try { wait(-1); } catch (...) {}
        if (event_) CloseHandle(event_);
    }

    const char* name() const override { return uma_ ? "d3d12-uma (xbox-style unified memory)" : "d3d12"; }

    Buf alloc(size_t n, bool io) override {
        Buffer b;
        b.bytes = std::max<size_t>(n, 1) * sizeof(float);
        D3D12_HEAP_PROPERTIES hp{};
        if (io) {
            // CPU-visible memory the shaders read/write directly (no copy step).
            // On the Xbox this is plain unified memory, as fast as any other.
            hp.Type = D3D12_HEAP_TYPE_CUSTOM;
            hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
            hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        } else {
            hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        }
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = b.bytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        hr_check(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON,
                                               nullptr, IID_PPV_ARGS(&b.res)), "CreateCommittedResource");
        if (io) {
            void* p = nullptr;
            hr_check(b.res->Map(0, nullptr, &p), "Map");
            b.cpu = static_cast<float*>(p);
            std::memset(p, 0, b.bytes);
        }   // DEFAULT-heap committed buffers are zero-initialised by D3D12 (Adam m, v start at 0)
        b.va = b.res->GetGPUVirtualAddress();
        bufs_.push_back(b);
        return Buf(bufs_.size() - 1);
    }
    float* map(Buf b) override {
        if (!bufs_[size_t(b)].cpu) throw std::runtime_error("map() on a GPU-only buffer");
        return bufs_[size_t(b)].cpu;
    }

    bool begin_record(uint64_t key) override {
        if (key != 0) {
            auto it = lists_.find(key);
            if (it != lists_.end()) return true;    // replay, nothing to record
        }
        Recording r;
        hr_check(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&r.alloc)), "CreateCommandAllocator");
        hr_check(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, r.alloc.Get(), nullptr, IID_PPV_ARGS(&r.list)),
                 "CreateCommandList");
        r.list->SetComputeRootSignature(root_.Get());
        cur_ = std::move(r);
        cur_key_ = key;
        recording_ = true;
        return false;
    }
    void end_record() override {
        hr_check(cur_.list->Close(), "Close");
        recording_ = false;
        if (cur_key_ == 0) oneoff_.push_back(std::move(cur_));
        else lists_[cur_key_] = std::move(cur_);
    }
    void submit(uint64_t key, int slot) override {
        ID3D12CommandList* l = key == 0 ? oneoff_.back().list.Get() : lists_.at(key).list.Get();
        queue_->ExecuteCommandLists(1, &l);
        ++fence_value_;
        hr_check(queue_->Signal(fence_.Get(), fence_value_), "Signal");
        if (slot >= 0) {
            if (size_t(slot) >= slot_fence_.size()) slot_fence_.resize(size_t(slot) + 1, 0);
            slot_fence_[size_t(slot)] = fence_value_;
        }
    }
    void wait(int slot) override {
        uint64_t target = slot < 0 ? fence_value_ : (size_t(slot) < slot_fence_.size() ? slot_fence_[size_t(slot)] : 0);
        if (fence_->GetCompletedValue() < target) {
            hr_check(fence_->SetEventOnCompletion(target, event_), "SetEventOnCompletion");
            WaitForSingleObject(event_, INFINITE);
        }
        if (slot < 0) oneoff_.clear();
    }

    // ---- ops: each one is a single dispatch, followed by a UAV barrier ----
    void copy(Buf d, size_t doff, Buf s, size_t soff, size_t n) override {
        uint32_t c[8] = {uint32_t(n), uint32_t(doff), uint32_t(soff)};
        elementwise(pso_copy_.Get(), c, n, {d, s});
    }
    void matmul(Buf A, Buf B, Buf C, Buf bias, uint32_t M, uint32_t N, uint32_t K,
                bool tA, bool tB, uint32_t act, bool fp16) override {
        uint32_t flags = (tA ? 1u : 0u) | (tB ? 2u : 0u) | (act << 2) | (bias != kNone ? 16u : 0u);
        ID3D12PipelineState* pso = pso_matmul_.Get();
        if (fp16) { if (pso_matmul_h_) pso = pso_matmul_h_.Get(); else flags |= 32u; }  // fallback: fp32 tiles, fp16 rounding
        uint32_t c[8] = {M, N, K, flags};
        dispatch(pso, c, {A, B, C, bias}, (N + 63) / 64, (M + 63) / 64);
    }
    void relu_backward(Buf d, Buf a, size_t n) override {
        uint32_t c[8] = {uint32_t(n)};
        elementwise(pso_relu_bwd_.Get(), c, n, {d, a});
    }
    void bias_grad(Buf dZ, Buf db, uint32_t rows, uint32_t cols) override {
        uint32_t c[8] = {rows, cols};
        elementwise(pso_bias_.Get(), c, cols, {dZ, db});
    }
    void softmax_ce(Buf logits, Buf labels, Buf dlogits, Buf out, uint32_t rows, uint32_t cols) override {
        uint32_t c[8] = {rows, cols};
        elementwise(pso_softmax_.Get(), c, rows, {logits, labels, dlogits, out});
    }
    void adam(Buf p, Buf g, Buf m, Buf v, size_t n, Buf info) override {
        uint32_t c[8] = {uint32_t(n)};
        elementwise(pso_adam_.Get(), c, n, {p, g, m, v, info});
    }

private:
    struct Buffer { ComPtr<ID3D12Resource> res; D3D12_GPU_VIRTUAL_ADDRESS va = 0; size_t bytes = 0; float* cpu = nullptr; };
    struct Recording { ComPtr<ID3D12CommandAllocator> alloc; ComPtr<ID3D12GraphicsCommandList> list; };

    void make_root_signature() {
        D3D12_ROOT_PARAMETER p[6]{};
        p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p[0].Constants.ShaderRegister = 0; p[0].Constants.Num32BitValues = 8;
        p[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        for (int i = 0; i < 5; ++i) {
            p[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            p[1 + i].Descriptor.ShaderRegister = UINT(i);
            p[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }
        D3D12_ROOT_SIGNATURE_DESC d{};
        d.NumParameters = 6; d.pParameters = p;
        ComPtr<ID3DBlob> blob, err;
        hr_check(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err), "SerializeRootSignature");
        hr_check(dev_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root_)),
                 "CreateRootSignature");
    }
    static std::vector<char> read_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return {};
        return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }
    ComPtr<ID3D12PipelineState> try_pso(const std::string& path) {
        auto code = read_file(path);
        if (code.empty()) return nullptr;
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = root_.Get();
        d.CS = {code.data(), code.size()};
        ComPtr<ID3D12PipelineState> pso;
        if (FAILED(dev_->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
        return pso;
    }
    ComPtr<ID3D12PipelineState> make_pso(const std::string& path) {
        auto pso = try_pso(path);
        if (!pso) throw std::runtime_error("cannot load shader " + path + " (did the build compile the .cso files?)");
        return pso;
    }

    void dispatch(ID3D12PipelineState* pso, const uint32_t c[8], std::initializer_list<Buf> uavs, UINT gx, UINT gy) {
        if (!recording_) throw std::runtime_error("op outside begin_record/end_record");
        auto* l = cur_.list.Get();
        l->SetPipelineState(pso);
        l->SetComputeRoot32BitConstants(0, 8, c, 0);
        int i = 0;
        for (Buf b : uavs) { l->SetComputeRootUnorderedAccessView(UINT(1 + i), bufs_[size_t(b == kNone ? dummy_ : b)].va); ++i; }
        for (; i < 5; ++i) l->SetComputeRootUnorderedAccessView(UINT(1 + i), bufs_[size_t(dummy_)].va);
        l->Dispatch(std::max<UINT>(gx, 1), std::max<UINT>(gy, 1), 1);
        D3D12_RESOURCE_BARRIER bar{};
        bar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;   // next kernel sees this one's writes
        l->ResourceBarrier(1, &bar);
    }
    void elementwise(ID3D12PipelineState* pso, uint32_t c[8], size_t n, std::initializer_list<Buf> uavs) {
        UINT groups = UINT(std::min<size_t>((n + 255) / 256, 4096));   // grid-stride loop covers the rest
        c[7] = std::max<UINT>(groups, 1) * 256;
        dispatch(pso, c, uavs, groups, 1);
    }

    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_ = nullptr;
    uint64_t fence_value_ = 0;
    std::vector<uint64_t> slot_fence_;
    ComPtr<ID3D12RootSignature> root_;
    ComPtr<ID3D12PipelineState> pso_matmul_, pso_matmul_h_, pso_copy_, pso_relu_bwd_, pso_bias_, pso_softmax_, pso_adam_;
    std::vector<Buffer> bufs_;
    Buf dummy_ = kNone;
    bool uma_ = false;
    std::unordered_map<uint64_t, Recording> lists_;
    std::vector<Recording> oneoff_;
    Recording cur_;
    uint64_t cur_key_ = 0;
    bool recording_ = false;
};

}  // namespace xbt
