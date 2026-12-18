"""XboxTrain wire protocol (PC <-> Xbox), little-endian, over one TCP connection.

Every message = 12-byte header + payload:
    magic  b"XBTR"   (4 bytes)
    type   uint32
    length uint32    (payload bytes)

The same layout is implemented in xbox/src/protocol.h. Keep both in sync.
"""
import socket
import struct

MAGIC = b"XBTR"
HEADER = struct.Struct("<4sII")
VERSION = 1
DEFAULT_PORT = 5005

# PC -> Xbox
HELLO = 1      # payload: empty
LOAD = 2       # payload: model spec + initial weights (see pack_load)
STEP = 3       # payload: one training batch (see pack_batch)
GETW = 4       # payload: empty  -> WEIGHTS
EVAL = 5       # payload: one batch, no weight update -> LOSS
BYE = 6        # payload: empty

# Xbox -> PC
INFO = 100     # payload: utf-8 text "key=value;..."
LOSS = 101     # payload: f32 loss, f32 accuracy, u32 step
WEIGHTS = 102  # payload: f32 array, all parameters in layer order (W, b, W, b, ...)
ERROR = 199    # payload: utf-8 message

ACT = {"none": 0, "relu": 1}
LOSS_FN = {"softmax_ce": 0}
PRECISION = {"fp32": 0, "fp16": 1}


def send_msg(sock: socket.socket, mtype: int, payload: bytes = b"") -> None:
    sock.sendall(HEADER.pack(MAGIC, mtype, len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("connection closed")
        buf += chunk
    return bytes(buf)


def recv_msg(sock: socket.socket):
    magic, mtype, length = HEADER.unpack(_recv_exact(sock, HEADER.size))
    if magic != MAGIC:
        raise ConnectionError(f"bad magic {magic!r}")
    return mtype, _recv_exact(sock, length) if length else b""


# ---------- payload layouts ----------
# LOAD:
#   u32 version, u32 n_layers
#   n_layers x (u32 in, u32 out, u32 act)
#   u32 loss, u32 precision, u32 max_batch
#   f32 lr, f32 beta1, f32 beta2, f32 eps, f32 weight_decay
#   f32 params[...]  (for each layer: W[in*out] row-major [in][out], then b[out])

def pack_load(layers, loss, precision, max_batch, opt, params_f32: bytes) -> bytes:
    out = struct.pack("<II", VERSION, len(layers))
    for (i, o, act) in layers:
        out += struct.pack("<III", i, o, ACT[act])
    out += struct.pack("<III", LOSS_FN[loss], PRECISION[precision], max_batch)
    out += struct.pack("<fffff", opt["lr"], opt["beta1"], opt["beta2"], opt["eps"], opt["weight_decay"])
    return out + params_f32


def unpack_load(p: bytes):
    off = 0
    version, n = struct.unpack_from("<II", p, off); off += 8
    if version != VERSION:
        raise ValueError(f"protocol version {version} != {VERSION}")
    inv_act = {v: k for k, v in ACT.items()}
    layers = []
    for _ in range(n):
        i, o, a = struct.unpack_from("<III", p, off); off += 12
        layers.append((i, o, inv_act[a]))
    loss, prec, max_batch = struct.unpack_from("<III", p, off); off += 12
    lr, b1, b2, eps, wd = struct.unpack_from("<fffff", p, off); off += 20
    opt = dict(lr=lr, beta1=b1, beta2=b2, eps=eps, weight_decay=wd)
    prec_name = {v: k for k, v in PRECISION.items()}[prec]
    loss_name = {v: k for k, v in LOSS_FN.items()}[loss]
    return layers, loss_name, prec_name, max_batch, opt, p[off:]


# STEP / EVAL:  u32 batch, u32 in_dim, f32 x[batch*in_dim], i32 y[batch]
def pack_batch(x_f32: bytes, y_i32: bytes, batch: int, in_dim: int) -> bytes:
    return struct.pack("<II", batch, in_dim) + x_f32 + y_i32


def unpack_batch(p: bytes):
    batch, in_dim = struct.unpack_from("<II", p, 0)
    xs = 8 + 4 * batch * in_dim
    return batch, in_dim, p[8:xs], p[xs:xs + 4 * batch]
