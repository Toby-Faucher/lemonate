#!/usr/bin/env python3
"""Map the score of Stockfish-binpack records (import-binpack, cp-scale 0.8389) onto the scale of our Stockfish 15.1
relabels (nodes 5000, x0.94): a monotone map fitted on 26,019 binpack positions that relabel-stockfish also labelled
(piecewise linear through the bin means of |new| against |old|, symmetric in sign, clamped to +-4000).
Calibration: research/experiments/0332-sf-binpack-scale. usage: sf_remap.py IN.bin OUT.bin"""
import sys, struct, bisect
X = [0, 23, 170, 358, 718, 1433, 2792, 4000]
Y = [0, 19, 76, 138, 244, 444, 752, 1000]
def f(s):
    a = -s if s < 0 else s
    i = bisect.bisect_right(X, a) - 1
    if i >= len(X) - 1:
        v = Y[-1]
    else:
        v = Y[i] + (Y[i + 1] - Y[i]) * (a - X[i]) / (X[i + 1] - X[i])
    v = int(round(v))
    return -v if s < 0 else v
TABLE = [f(s) for s in range(-32768, 32768)]


def remap(data):
    """The records of `data` (32 bytes each, the score i16 little-endian at byte 24) with their scores mapped."""
    assert len(data) % 32 == 0
    b = bytearray(data)
    for off in range(24, len(b), 32):
        s = b[off] | (b[off + 1] << 8)
        if s >= 32768:
            s -= 65536
        v = TABLE[s + 32768] & 0xFFFF
        b[off] = v & 255
        b[off + 1] = v >> 8
    return bytes(b)


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as fh:
        out = remap(fh.read())
    with open(sys.argv[2], "wb") as fh:
        fh.write(out)
