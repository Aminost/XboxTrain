// Desktop build of the Xbox server. Use it to test the full engine on a
// Windows PC (D3D12 backend, any GPU) or on Linux/macOS (CPU backend).
//
//   xboxtrain_server [--port 5005] [--cpu] [--shaders <dir>] [--once]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "cpu_backend.h"
#include "server.h"
#ifdef XBT_HAVE_D3D12
#include "d3d12_backend.h"
#endif

int main(int argc, char** argv) {
    uint16_t port = xbt::kDefaultPort;
    bool cpu = false, once = false;
    std::string shaders = "shaders";
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--port") && i + 1 < argc) port = uint16_t(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--cpu")) cpu = true;
        else if (!std::strcmp(argv[i], "--once")) once = true;
        else if (!std::strcmp(argv[i], "--shaders") && i + 1 < argc) shaders = argv[++i];
    }
#ifndef XBT_HAVE_D3D12
    cpu = true;
#endif
    auto factory = [cpu, shaders]() -> std::unique_ptr<xbt::Backend> {
#ifdef XBT_HAVE_D3D12
        if (!cpu) return std::make_unique<xbt::D3D12Backend>(shaders);
#endif
        (void)shaders;
        return std::make_unique<xbt::CpuBackend>();
    };
    xbt::Server srv(factory, [](const std::string& m) { std::printf("[xboxtrain] %s\n", m.c_str()); std::fflush(stdout); });
    try { srv.run(port, once); }
    catch (const std::exception& e) { std::fprintf(stderr, "fatal: %s\n", e.what()); return 1; }
    return 0;
}
