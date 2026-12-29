#!/usr/bin/env python3
"""Runs a command with its uploads held to a rate, so a big one leaves the line usable.

    throttle.py --mbit 10 [--night-mbit 40] [--down-mbit 40] -- kaggle datasets create -p DIR

It starts an HTTPS proxy on localhost for the command (`HTTPS_PROXY`) and slows what goes out. The
night rate applies from 00:00 to 07:00 local time; `--down-mbit` limits downloads as well. The traffic stays encrypted end to end: the proxy only
passes bytes on, to *.kaggle.com and *.googleapis.com (where Kaggle stores files).
"""
import argparse
import asyncio
import contextlib
import datetime
import os
import sys
import time

HOSTS = (".kaggle.com", ".googleapis.com")
CHUNK = 16384


class Bucket:
    """Hands out bytes at `rate()` bytes per second, shared by every connection."""

    def __init__(self, rate):
        self.rate, self.free_at, self.sent = rate, 0.0, 0

    async def take(self, n):
        now = time.monotonic()
        self.free_at = max(self.free_at, now) + n / self.rate()
        self.sent += n
        await asyncio.sleep(self.free_at - now)


async def pump(reader, writer, bucket=None):
    try:
        while data := await reader.read(CHUNK):
            if bucket:
                await bucket.take(len(data))
            writer.write(data)
            await writer.drain()
    except ConnectionError:
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()


async def serve(bucket, down, reader, writer):
    try:
        method, target, _ = (await reader.readuntil(b"\r\n\r\n")).split(b"\r\n")[0].decode().split(" ")
        host, port = target.rsplit(":", 1)
        if method != "CONNECT" or port != "443" or not ("." + host).endswith(HOSTS):
            print(f"throttle: refused {method} {host}", file=sys.stderr)
            writer.write(b"HTTP/1.1 403 Forbidden\r\n\r\n")
            return await writer.drain()
        # A small send buffer, so what the bucket let through is what is on the line.
        up_reader, up_writer = await asyncio.open_connection(host, int(port))
        up_writer.transport.set_write_buffer_limits(CHUNK)
        writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
        await asyncio.gather(pump(reader, up_writer, bucket), pump(up_reader, writer, down))
    except (OSError, ValueError, asyncio.IncompleteReadError) as e:
        print(f"throttle: {type(e).__name__}", file=sys.stderr)
    finally:
        writer.close()


async def run(day, night, down, command):
    is_night = lambda: datetime.datetime.now().hour < 7
    bucket = Bucket(lambda: (night if is_night() else day) * 125_000)
    down_bucket = Bucket(lambda: down * 125_000) if down else None
    server = await asyncio.start_server(lambda r, w: serve(bucket, down_bucket, r, w), "127.0.0.1", 0)
    proxy = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    start = time.monotonic()
    async with server:
        child = await asyncio.create_subprocess_exec(*command, env=os.environ | {"HTTPS_PROXY": proxy, "https_proxy": proxy})
        code = await child.wait()
    took = time.monotonic() - start
    print(f"throttle: sent {bucket.sent / 1e6:.1f} MB in {took:.0f} s ({bucket.sent * 8e-6 / took:.1f} Mbit/s)", file=sys.stderr)
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mbit", type=float, required=True)
    p.add_argument("--night-mbit", type=float)
    p.add_argument("--down-mbit", type=float)
    p.add_argument("command", nargs="+")
    a = p.parse_args()
    sys.exit(asyncio.run(run(a.mbit, a.night_mbit or a.mbit, a.down_mbit, a.command)))


if __name__ == "__main__":
    main()
