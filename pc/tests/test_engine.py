"""Gradient check and end-to-end tests.  Run:  python -m pytest pc/tests -q
Set XBOXTRAIN_SERVER=host:port to also run the end-to-end test against a real server
(the C++ engine or the Xbox) instead of the in-process NumPy server.
"""
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xboxtrain import MLP, XboxTrainer  # noqa: E402
from xboxtrain.engine_ref import RefEngine  # noqa: E402
from xboxtrain import refserver  # noqa: E402

OPT = dict(lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)


def make_data(n=512, d=8, classes=3, seed=1):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, (classes, d))
    y = rng.integers(0, classes, n)
    x = centers[y] + rng.normal(0, 1, (n, d))
    return x.astype(np.float32), y.astype(np.int32)


def test_gradients_match_finite_differences():
    m = MLP([5, 7, 4], seed=3)
    x, y = make_data(16, 5, 4)
    eng = RefEngine(m.layers, "softmax_ce", "fp32", 64, OPT, m.flat())
    eng.W = [w.astype(np.float64) for w in eng.W]
    eng.b = [b.astype(np.float64) for b in eng.b]
    x = x.astype(np.float64)
    _, _, gW, gb = eng.gradients(x, y)
    h = 1e-6
    for l in range(2):
        for (i, j) in [(0, 0), (2, 1), (4, 3)]:
            if i >= eng.W[l].shape[0] or j >= eng.W[l].shape[1]:
                continue
            eng.W[l][i, j] += h; lp = eng.evaluate(x, y)[0]
            eng.W[l][i, j] -= 2 * h; lm = eng.evaluate(x, y)[0]
            eng.W[l][i, j] += h
            assert abs((lp - lm) / (2 * h) - gW[l][i, j]) < 1e-5
        eng.b[l][1] += h; lp = eng.evaluate(x, y)[0]
        eng.b[l][1] -= 2 * h; lm = eng.evaluate(x, y)[0]
        eng.b[l][1] += h
        assert abs((lp - lm) / (2 * h) - gb[l][1]) < 1e-5


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _start_inproc_server():
    port = _free_port()
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port)); srv.listen(1)

    def run():
        conn, _ = srv.accept()
        with conn:
            refserver.serve_client(conn)
        srv.close()
    threading.Thread(target=run, daemon=True).start()
    return "127.0.0.1", port


def _server():
    env = os.environ.get("XBOXTRAIN_SERVER")
    if env:
        h, p = env.split(":")
        return h, int(p)
    return _start_inproc_server()


def run_training(host, port, precision="fp32", steps=60):
    x, y = make_data()
    m = MLP([8, 32, 3], seed=0)
    local = RefEngine(m.layers, "softmax_ce", precision, 256, OPT, m.flat())
    with XboxTrainer(host, m, port=port, precision=precision, depth=3, **OPT) as xb:
        rng = np.random.default_rng(0)
        for _ in range(steps):
            idx = rng.integers(0, len(x), 64)
            xb.step(x[idx], y[idx])
            local.step(x[idx], y[idx])
        xb.flush()
        remote = xb.get_weights()
        loss, acc = xb.evaluate(x, y)
    return remote, local.params(), loss, acc, xb.history


def test_end_to_end_training_matches_reference():
    host, port = _server()
    remote, local, loss, acc, hist = run_training(host, port)
    assert len(hist) == 60 and hist[-1][0] == 60
    assert hist[-1][1] < hist[0][1]           # loss went down
    assert acc > 0.9
    assert np.max(np.abs(remote - local)) < 1e-3   # same math as the reference


if __name__ == "__main__":
    test_gradients_match_finite_differences(); print("gradcheck ok")
    test_end_to_end_training_matches_reference(); print("end-to-end ok")
