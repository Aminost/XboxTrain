# 🎮 XboxTrain

**Train neural networks on an Xbox Series S GPU, driven from your PC over one Ethernet cable.**

```
 💻 PC  (the boss)                    🔌 Ethernet              🎮 Xbox Series S (the worker)
 ┌──────────────────────┐                                    ┌──────────────────────────────────┐
 │ your Python script   │  ── model + weights (once) ──▶     │ XboxTrain app, registered "Game" │
 │ XboxTrainer(...)     │  ── data batches (always)  ──▶     │  2 batch slots (double buffered) │
 │ .step(x, y)          │                                    │  D3D12 compute shaders:          │
 │ .get_weights()       │  ◀── loss + accuracy ─────────     │  forward → backward → AdamW      │
 └──────────────────────┘                                    │  weights never leave the GPU     │
                                                             └──────────────────────────────────┘
```

## ✅ Status (v0.1)

| Part | State |
|---|---|
| PC client (`pc/xboxtrain`) | ✅ working, tested |
| Network protocol + pipelining | ✅ working, tested |
| C++ training engine + server (`xbox/src`) | ✅ working, tested (CPU backend), matches NumPy reference exactly, fp32 & fp16 |
| GPU shaders (`xbox/shaders`) | ⚠️ written, **not yet compiled/run on a GPU** |
| D3D12 backend (`xbox/src/d3d12_backend.h`) | ⚠️ written, **not yet compiled on Windows** |
| UWP app for the console (`xbox/uwp`) | ⚠️ skeleton, needs a Visual Studio project around it |
| Models | MLP (Linear + ReLU), softmax cross-entropy, AdamW |

## 🚀 Why it's fast (the ideas)

1. **⚡ Weights live on the Xbox.** Only batches go out, only 12 bytes (loss, accuracy, step) come back.
2. **🎬 Record once, replay forever.** The whole training step (≈5 GPU jobs per layer) is recorded into one D3D12 command list the first time. Every later step just re-submits it, with zero CPU work per GPU job.
3. **🔁 Double buffering.** While the GPU trains on batch *n*, batch *n+1* is already arriving over the cable.
4. **🧠 Unified memory trick.** The Xbox's CPU and GPU share memory, so incoming batches are written where the shaders read them: no copy step.
5. **🧩 Fused kernels.** Bias + ReLU are fused into the matmul; AdamW updates each tensor in one pass.
6. **🔢 fp16 tiles, fp32 math.** `matmul_h` keeps tiles in fp16 (half the memory traffic, RDNA2 packed math) but accumulates in fp32 so training stays stable.
7. **🧱 Register tiling.** Each GPU thread computes a 4×4 block of outputs, so each value loaded is reused 64 times.

## 🧪 Try it right now (no Xbox needed)

```bash
cd pc
pip install numpy pytest
python -m pytest tests -q                 # gradient check + end-to-end
python -m xboxtrain.refserver &          # stand-in "Xbox" on your PC
python examples/train_demo.py             # trains to ~95% test accuracy
```

Or run the real C++ engine instead of the Python stand-in:

```bash
cd xbox && g++ -std=c++17 -O2 -o xboxtrain_server src/main_desktop.cpp   # CPU backend
./xboxtrain_server --port 5005
```

## 🎮 Run it on the Xbox: step by step

**Step 1: Developer Mode**
Sign up as an individual developer in Microsoft Partner Center. On the Xbox, install **Xbox Dev Mode** from the Store, activate, and switch to Developer Mode. Note: retail games don't run while in Dev Mode; switch back in Dev Home to play.

**Step 2: Test the GPU code on your Windows PC first**
Install Visual Studio 2022 (C++ desktop + UWP workloads) and CMake, then:
```bat
cd xbox
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
build\Release\xboxtrain_server.exe --shaders build\shaders
```
Then run `python -m pytest pc/tests -q` with `set XBOXTRAIN_SERVER=127.0.0.1:5005`. This checks the GPU math against the reference.

**Step 3: Build the console app**
New project "Blank App (C++/WinRT)" → replace `App.cpp` with `xbox/uwp/App.cpp`, add `xbox/src` to include paths, add the `.cso` files from `build/shaders` as Content in a `shaders` folder, use `xbox/uwp/Package.appxmanifest`.

**Step 4: Deploy + make it a "Game"**
Deploy via Device Portal (browser → the IP shown in Dev Home). In Dev Home: select XboxTrain → *View details* → **App type: Game**. Games get the full GPU and up to ~5 GB memory; apps only get a share.

**Step 5: Plug the cable in and train**
```bash
python pc/examples/train_demo.py --host <xbox-ip>
```

## 🐍 Use it in your own code

```python
from xboxtrain import MLP, XboxTrainer
model = MLP([784, 512, 256, 10])                 # or MLP.from_torch(nn.Sequential(...))
with XboxTrainer("192.168.0.50", model, lr=1e-3, precision="fp16") as xb:
    for x, y in batches:
        xb.step(x, y)                            # pipelined, non-blocking
    xb.flush()
    print(xb.evaluate(x_test, y_test))
    xb.get_weights()                             # weights copied back into `model`
```

## ⚠️ Honest limits

- ~4 TFLOPS fp32 GPU; roughly a mid-range laptop GPU at best.
- ~5 GB memory budget for a "Game" in Dev Mode → models up to a few hundred million parameters.
- v0.1 supports MLPs only. Next: conv layers, attention, larger batches, a PyTorch device plugin.

## 📁 Layout

```
pc/xboxtrain/      client.py (XboxTrainer, MLP) · protocol.py · engine_ref.py (reference math) · refserver.py
pc/tests/          gradient check + end-to-end tests
pc/examples/       train_demo.py
xbox/src/          trainer.h (engine) · server.h (network) · cpu_backend.h · d3d12_backend.h
xbox/shaders/      matmul.hlsl (tiled, fused) · elementwise.hlsl (softmax-CE, ReLU', bias grad, AdamW, copy)
xbox/uwp/          console app shell + manifest
```

Independent project, not affiliated with Microsoft. Use Developer Mode under Microsoft's terms.
