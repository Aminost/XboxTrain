"""Train a small classifier on the Xbox (or on the stand-in server).

    # 1) on the Xbox: start the XboxTrain app (it shows its IP and port)
    # 2) on the PC:
    python examples/train_demo.py --host 192.168.0.50
    # no Xbox yet?  python -m xboxtrain.refserver   then   python examples/train_demo.py
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xboxtrain import MLP, XboxTrainer  # noqa: E402


def spiral(n_per_class=2000, classes=5, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in range(classes):
        r = np.linspace(0.05, 1, n_per_class)
        t = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.normal(0, 0.15, n_per_class)
        xs.append(np.c_[r * np.sin(t), r * np.cos(t)])
        ys.append(np.full(n_per_class, c))
    x = np.concatenate(xs).astype(np.float32)
    # lift 2-D points to 64 features so the GPU has real work
    proj = rng.normal(0, 1, (2, 64)).astype(np.float32)
    x = np.c_[x, np.sin(x @ proj)]
    return x.astype(np.float32), np.concatenate(ys).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    a = ap.parse_args()

    x, y = spiral()
    perm = np.random.default_rng(1).permutation(len(x))
    x, y = x[perm], y[perm]
    split = int(0.9 * len(x))
    xtr, ytr, xte, yte = x[:split], y[:split], x[split:], y[split:]

    model = MLP([x.shape[1], 256, 256, 5])
    with XboxTrainer(a.host, model, port=a.port, lr=2e-3, precision=a.precision, depth=2) as xb:
        print("connected:", xb.info, "|", xb.load_info)
        t0 = time.perf_counter()
        for ep in range(a.epochs):
            for k in range(0, len(xtr) - a.batch + 1, a.batch):
                xb.step(xtr[k:k + a.batch], ytr[k:k + a.batch])
            xb.flush()
            loss, acc = xb.evaluate(xte, yte)
            print(f"epoch {ep + 1:3d}  train loss {xb.history[-1][1]:.4f}  test loss {loss:.4f}  test acc {acc:.3f}")
        dt = time.perf_counter() - t0
        steps = xb.history[-1][0]
        print(f"{steps} steps in {dt:.1f}s  ({steps / dt:.1f} steps/s, {xb.bytes_sent / dt / 1e6:.1f} MB/s sent)")
        xb.get_weights()   # weights copied back into `model`
    pred = model.predict(xte).argmax(1)
    print("local check, test acc with downloaded weights:", (pred == yte).mean())


if __name__ == "__main__":
    main()
