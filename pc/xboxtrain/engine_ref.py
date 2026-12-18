"""Reference training engine in NumPy.

This is the exact math the Xbox GPU shaders run, written plainly so it can be
read, tested and used as a stand-in "Xbox" on any PC. If the GPU result and
this result disagree, the GPU is wrong.

Model: stack of Linear layers (optional ReLU), softmax cross-entropy loss,
AdamW optimizer, fp32 master weights.  W has shape [in, out]; Z = X @ W + b.
"""
import numpy as np


class RefEngine:
    def __init__(self, layers, loss, precision, max_batch, opt, params: np.ndarray):
        assert loss == "softmax_ce"
        self.layers = layers
        self.precision = precision
        self.max_batch = max_batch
        self.opt = opt
        self.W, self.b = [], []
        off = 0
        for (i, o, _act) in layers:
            self.W.append(params[off:off + i * o].reshape(i, o).astype(np.float32).copy()); off += i * o
            self.b.append(params[off:off + o].astype(np.float32).copy()); off += o
        if off != params.size:
            raise ValueError(f"expected {off} params, got {params.size}")
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    # matmul as the GPU does it: inputs rounded to fp16 if requested, fp32 accumulate
    def _mm(self, a, b):
        if self.precision == "fp16":
            a = a.astype(np.float16).astype(np.float32)
            b = b.astype(np.float16).astype(np.float32)
        return a @ b

    def forward(self, x):
        acts, pre = [x], []
        h = x
        for (W, b, (_, _, act)) in zip(self.W, self.b, self.layers):
            z = self._mm(h, W) + b
            pre.append(z)
            h = np.maximum(z, 0) if act == "relu" else z
            acts.append(h)
        return acts, pre

    @staticmethod
    def softmax_ce(logits, y):
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        p = e / e.sum(axis=1, keepdims=True)
        n = logits.shape[0]
        loss = float(-np.log(p[np.arange(n), y] + 1e-12).mean())
        acc = float((logits.argmax(axis=1) == y).mean())
        d = p.copy()
        d[np.arange(n), y] -= 1.0
        return loss, acc, d / n

    def gradients(self, x, y):
        acts, pre = self.forward(x)
        loss, acc, d = self.softmax_ce(acts[-1], y)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for l in reversed(range(len(self.W))):
            if self.layers[l][2] == "relu":
                d = d * (pre[l] > 0)
            gW[l] = self._mm(acts[l].T, d)
            gb[l] = d.sum(axis=0)
            if l > 0:
                d = self._mm(d, self.W[l].T)
        return loss, acc, gW, gb

    def _adam(self, p, g, m, v):
        o = self.opt
        b1, b2 = o["beta1"], o["beta2"]
        m *= b1; m += (1 - b1) * g
        v *= b2; v += (1 - b2) * g * g
        c1 = 1 - b1 ** self.t
        c2 = 1 - b2 ** self.t
        if o["weight_decay"]:
            p -= o["lr"] * o["weight_decay"] * p
        p -= o["lr"] * (m / c1) / (np.sqrt(v / c2) + o["eps"])

    def step(self, x, y):
        loss, acc, gW, gb = self.gradients(x, y)
        self.t += 1
        for l in range(len(self.W)):
            self._adam(self.W[l], gW[l], self.mW[l], self.vW[l])
            self._adam(self.b[l], gb[l], self.mb[l], self.vb[l])
        return loss, acc

    def evaluate(self, x, y):
        acts, _ = self.forward(x)
        loss, acc, _ = self.softmax_ce(acts[-1], y)
        return loss, acc

    def params(self) -> np.ndarray:
        return np.concatenate([np.concatenate([W.ravel(), b]) for W, b in zip(self.W, self.b)]).astype(np.float32)
