"""PC side: talk to the Xbox, keep it busy.

    from xboxtrain import XboxTrainer, MLP
    model = MLP([784, 256, 128, 10])
    xb = XboxTrainer("192.168.0.50", model, lr=1e-3, precision="fp16")
    for x, y in batches:
        xb.step(x, y)              # non-blocking: up to `depth` batches in flight
    losses = xb.flush()           # wait for the rest
    weights = xb.get_weights()

The trick that makes it fast: weights live on the Xbox. Only batches go out,
only (loss, accuracy) comes back, and the next batch is already on the wire
while the GPU works on the current one.
"""
import collections
import socket
import struct
import time

import numpy as np

from . import protocol as P


class MLP:
    """Linear(+ReLU) stack. sizes=[in, h1, h2, ..., classes]. Last layer has no activation."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.layers, self.params = [], []
        for l, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
            act = "relu" if l < len(sizes) - 2 else "none"
            self.layers.append((i, o, act))
            std = np.sqrt(2.0 / i) if act == "relu" else np.sqrt(1.0 / i)   # He / LeCun init
            self.params.append(rng.normal(0, std, (i, o)).astype(np.float32))
            self.params.append(np.zeros(o, np.float32))

    @classmethod
    def from_torch(cls, seq):
        """Build from a torch.nn.Sequential of Linear / ReLU layers (copies weights)."""
        import torch.nn as nn
        m = cls.__new__(cls)
        m.layers, m.params = [], []
        mods = list(seq)
        for k, mod in enumerate(mods):
            if isinstance(mod, nn.Linear):
                act = "relu" if k + 1 < len(mods) and isinstance(mods[k + 1], nn.ReLU) else "none"
                m.layers.append((mod.in_features, mod.out_features, act))
                m.params.append(mod.weight.detach().cpu().numpy().T.astype(np.float32).copy())
                m.params.append(mod.bias.detach().cpu().numpy().astype(np.float32).copy())
            elif not isinstance(mod, nn.ReLU):
                raise TypeError(f"XboxTrain v0.1 supports Linear and ReLU only, got {type(mod).__name__}")
        return m

    def flat(self) -> np.ndarray:
        return np.concatenate([p.ravel() for p in self.params]).astype(np.float32)

    def load_flat(self, flat: np.ndarray):
        off = 0
        for k, p in enumerate(self.params):
            self.params[k] = flat[off:off + p.size].reshape(p.shape).copy(); off += p.size

    def predict(self, x):
        h = x
        for l, (i, o, act) in enumerate(self.layers):
            h = h @ self.params[2 * l] + self.params[2 * l + 1]
            if act == "relu":
                h = np.maximum(h, 0)
        return h


class XboxError(RuntimeError):
    pass


class XboxTrainer:
    def __init__(self, host, model: MLP, port=P.DEFAULT_PORT, lr=1e-3, beta1=0.9, beta2=0.999,
                 eps=1e-8, weight_decay=0.0, precision="fp32", max_batch=1024, depth=2, timeout=60):
        self.model, self.depth = model, depth
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.inflight = collections.deque()
        self.history = []            # (step, loss, acc)
        self.bytes_sent = 0
        self.info = self._call(P.HELLO, b"", P.INFO).decode()
        opt = dict(lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay)
        payload = P.pack_load(model.layers, "softmax_ce", precision, max_batch, opt, model.flat().tobytes())
        self.load_info = self._call(P.LOAD, payload, P.INFO).decode()

    # -- low level --
    def _send(self, mtype, payload):
        P.send_msg(self.sock, mtype, payload)
        self.bytes_sent += len(payload) + P.HEADER.size

    def _recv(self, expect):
        mtype, payload = P.recv_msg(self.sock)
        if mtype == P.ERROR:
            raise XboxError(payload.decode(errors="replace"))
        if mtype != expect:
            raise XboxError(f"expected message {expect}, got {mtype}")
        return payload

    def _call(self, mtype, payload, expect):
        self.flush()
        self._send(mtype, payload)
        return self._recv(expect)

    @staticmethod
    def _batch(x, y):
        x = np.ascontiguousarray(x, np.float32)
        y = np.ascontiguousarray(y, np.int32)
        return P.pack_batch(x.tobytes(), y.tobytes(), x.shape[0], x.shape[1])

    def _collect_one(self):
        loss, acc, step = struct.unpack("<ffI", self._recv(P.LOSS))
        self.inflight.popleft()
        self.history.append((step, loss, acc))
        return loss, acc

    # -- public API --
    def step(self, x, y):
        """Queue one training step. Returns the oldest finished (loss, acc) once the pipe is full."""
        self._send(P.STEP, self._batch(x, y))
        self.inflight.append(time.perf_counter())
        if len(self.inflight) >= self.depth:
            return self._collect_one()
        return None

    def flush(self):
        out = []
        while self.inflight:
            out.append(self._collect_one())
        return out

    def evaluate(self, x, y):
        return struct.unpack("<ffI", self._call(P.EVAL, self._batch(x, y), P.LOSS))[:2]

    def get_weights(self, into_model=True):
        flat = np.frombuffer(self._call(P.GETW, b"", P.WEIGHTS), np.float32).copy()
        if into_model:
            self.model.load_flat(flat)
        return flat

    def close(self):
        try:
            self.flush()
            self._send(P.BYE, b"")
        finally:
            self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
