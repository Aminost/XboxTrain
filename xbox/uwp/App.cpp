// XboxTrain console app (UWP, C++/WinRT). Runs the training server on the Xbox.
//
// Build in Visual Studio 2022: "Blank App (C++/WinRT)" project, replace App.cpp
// with this file, add ../src to the include path, copy the compiled .cso shaders
// into the package (folder "shaders", Content = true), use Package.appxmanifest
// from this folder, target x64, deploy to the console via Device Portal.
// Then in Dev Home on the Xbox: select the app -> View details -> App type: Game
// (games get the full GPU; apps only a share).
#include <winrt/Windows.ApplicationModel.Core.h>
#include <winrt/Windows.ApplicationModel.h>
#include <winrt/Windows.Storage.h>
#include <winrt/Windows.UI.Core.h>

#include <memory>
#include <string>
#include <thread>

#include "cpu_backend.h"
#include "d3d12_backend.h"
#include "server.h"

using namespace winrt;
using namespace winrt::Windows::ApplicationModel::Core;
using namespace winrt::Windows::UI::Core;

static void Log(const std::string& s) {
    OutputDebugStringA(("[xboxtrain] " + s + "\n").c_str());   // visible in Device Portal / VS output
}

struct App : implements<App, IFrameworkViewSource, IFrameworkView> {
    std::thread server_;

    IFrameworkView CreateView() { return *this; }
    void Initialize(CoreApplicationView const&) {}
    void Load(hstring const&) {}
    void Uninitialize() {}

    void SetWindow(CoreWindow const&) {
        std::wstring dir = std::wstring(Windows::ApplicationModel::Package::Current().InstalledLocation().Path()) + L"\\shaders";
        std::string shader_dir(dir.begin(), dir.end());
        server_ = std::thread([shader_dir] {
            xbt::Server srv([shader_dir]() -> std::unique_ptr<xbt::Backend> {
                try { return std::make_unique<xbt::D3D12Backend>(shader_dir); }
                catch (const std::exception& e) { Log(std::string("D3D12 failed, using CPU: ") + e.what()); }
                return std::make_unique<xbt::CpuBackend>();
            }, Log);
            try { srv.run(xbt::kDefaultPort); } catch (const std::exception& e) { Log(e.what()); }
        });
        server_.detach();
    }

    void Run() {
        CoreWindow window = CoreWindow::GetForCurrentThread();
        window.Activate();
        window.Dispatcher().ProcessEvents(CoreProcessEventsOption::ProcessUntilQuit);
    }
};

int __stdcall wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    CoreApplication::Run(make<App>());
}
