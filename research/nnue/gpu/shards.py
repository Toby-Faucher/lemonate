#!/usr/bin/env python3
"""Packed training shards: `nnue-trainer --export-shards` files made small enough to upload.

    shards.py pack OUT_DIR shard-000.bin [shard-001.bin ...]

A shard holds 32-byte records (src/nnue/data.rs) sorted by board. Packed, its columns are stored
one after another, each compressed with zstd: the differences of the occupancies and then the pieces,
scores and results byte by byte. The king squares (they follow from the pieces) and the game id (only
the validation split needs it) are dropped. `pack` unpacks what it wrote and compares it before it
reports the file's sha256.
"""
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"LMSHARD1"
LEVEL = 12
RECORD = np.dtype([("occ", "<u8"), ("pcs", "u1", 16), ("score", "<i2"), ("result", "u1"), ("rest", "u1", 5)])


def _zstd():
    import zstandard

    return zstandard


def columns(rec):
    """The byte columns of the records `rec`, in file order."""
    occ = np.diff(rec["occ"], prepend=np.uint64(0))
    yield from occ.view("u1").reshape(-1, 8).T
    yield from rec["pcs"].T
    yield from rec["score"].copy().view("u1").reshape(-1, 2).T
    yield rec["result"]


def pack(rec):
    """The packed form of the records `rec` (a RECORD array)."""
    c = _zstd().ZstdCompressor(level=LEVEL)
    out = [MAGIC, struct.pack("<Q", len(rec))]
    for col in columns(rec):
        blob = c.compress(np.ascontiguousarray(col).tobytes())
        out += [struct.pack("<Q", len(blob)), blob]
    return b"".join(out)


def unpack(data):
    """(occ u64 [n], pcs u8 [n, 16], score i16 [n], result u8 [n]) of a packed shard."""
    if data[:8] != MAGIC:
        raise ValueError("not a packed shard")
    (n,) = struct.unpack_from("<Q", data, 8)
    d = _zstd().ZstdDecompressor()
    view, at, cols = memoryview(data), 16, []
    for _ in range(27):
        (size,) = struct.unpack_from("<Q", data, at)
        cols.append(np.frombuffer(d.decompress(view[at + 8 : at + 8 + size], max_output_size=n), "u1"))
        at += 8 + size
        if len(cols[-1]) != n:
            raise ValueError(f"column {len(cols) - 1} has {len(cols[-1])} bytes, expected {n}")
    if at != len(data):
        raise ValueError(f"{len(data) - at} bytes after the last column")
    occ = np.cumsum(np.stack(cols[:8], 1).reshape(-1).view("<u8"), dtype="<u8")
    return occ, np.stack(cols[8:24], 1), np.stack(cols[24:26], 1).reshape(-1).view("<i2"), cols[26]


def read_records(path):
    """The columns of a plain file of records, as `unpack` gives them."""
    rec = np.fromfile(path, RECORD)
    if rec.nbytes != Path(path).stat().st_size:
        raise ValueError(f"{path}: not a whole number of records")
    return rec["occ"].copy(), rec["pcs"].copy(), rec["score"].copy(), rec["result"].copy()


def load(path):
    """The columns of a shard, packed (`.lms`) or plain (`.bin`)."""
    path = Path(path)
    return unpack(path.read_bytes()) if path.suffix == ".lms" else read_records(path)


def main(argv):
    if len(argv) < 3 or argv[0] != "pack":
        sys.exit(__doc__)
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for src in map(Path, argv[2:]):
        data = pack(np.fromfile(src, RECORD))
        for a, b in zip(unpack(data), read_records(src)):
            if not np.array_equal(a, b):
                sys.exit(f"{src}: the packed shard differs from the records")
        (out / f"{src.stem}.lms").write_bytes(data)
        print(f"{hashlib.sha256(data).hexdigest()}  {src.stem}.lms", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
