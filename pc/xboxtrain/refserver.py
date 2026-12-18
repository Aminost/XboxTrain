"""Stand-in Xbox: runs the XboxTrain server on your PC with the NumPy engine.

    python -m xboxtrain.refserver --port 5005

Lets you develop and test the PC side without the console.
"""
import argparse
import socket
import struct

import numpy as np

from . import protocol as P
from .engine_ref import RefEngine


def serve_client(conn: socket.socket):
    engine = None
    while True:
        try:
            mtype, payload = P.recv_msg(conn)
        except ConnectionError:
            return
        try:
            if mtype == P.HELLO:
                P.send_msg(conn, P.INFO, b"name=refserver;backend=numpy-cpu;version=1")
            elif mtype == P.LOAD:
                layers, loss, prec, max_batch, opt, raw = P.unpack_load(payload)
                engine = RefEngine(layers, loss, prec, max_batch, opt, np.frombuffer(raw, np.float32))
                n = engine.params().size
                P.send_msg(conn, P.INFO, f"loaded=1;params={n}".encode())
            elif mtype in (P.STEP, P.EVAL):
                if engine is None:
                    raise RuntimeError("no model loaded")
                batch, in_dim, xb, yb = P.unpack_batch(payload)
                x = np.frombuffer(xb, np.float32).reshape(batch, in_dim)
                y = np.frombuffer(yb, np.int32)
                loss, acc = engine.step(x, y) if mtype == P.STEP else engine.evaluate(x, y)
                P.send_msg(conn, P.LOSS, struct.pack("<ffI", loss, acc, engine.t))
            elif mtype == P.GETW:
                P.send_msg(conn, P.WEIGHTS, engine.params().tobytes())
            elif mtype == P.BYE:
                return
            else:
                raise RuntimeError(f"unknown message {mtype}")
        except Exception as e:  # report, keep serving
            P.send_msg(conn, P.ERROR, f"{type(e).__name__}: {e}".encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--once", action="store_true", help="exit after one client")
    a = ap.parse_args()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.host, a.port))
    srv.listen(1)
    print(f"[refserver] listening on {a.host}:{a.port}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[refserver] client {addr}", flush=True)
        with conn:
            serve_client(conn)
        if a.once:
            break


if __name__ == "__main__":
    main()
