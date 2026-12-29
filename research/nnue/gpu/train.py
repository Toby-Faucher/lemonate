#!/usr/bin/env python3
"""GPU trainer for the v4 net (PyTorch): the recipe of `nnue-trainer --arch v4`, on exported shards.

    train.py --shards DIR [--shards DIR ...] --val val.bin --init init.f32 --out net [--epochs 10]

The shards, val.bin and init.f32 come from `nnue-trainer --export-shards`. It writes `net.f32`, the
CPU trainer's float weights, after every epoch; the net file is made from that by the CPU trainer:

    nnue-trainer --arch v4 --init net.f32 --epochs 0 --out net.nnue

Same as the CPU trainer: features, net, target, loss, batch size, Adam with bias correction, weight
clip, learning-rate steps, starting weights and validation set. Different: the order of the positions
(shards in random order, each shuffled on the GPU; a shard is a random sample of all the data) and,
with `--precision amp`, the first layer's products in 16-bit floats.

A checkpoint (`net.ckpt`) is written every `--checkpoint-minutes` and at the end of every epoch; a run
finds its own and goes on from there. `--stop-after-minutes` ends a run cleanly at a checkpoint (exit
code 3), before the session limit would. A resumed run gives the same weights as an uninterrupted one.
"""
import argparse
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import shards

INPUTS, BUCKETS, L1, L2 = 768, 8, 16, 32
SCALE, CLIP, RESULT_NONE = 400.0, 1.98, 3
# King bucket by the king's rank (`king_bucket` in Rust).
KING_BUCKET = {2: torch.tensor([0, 1, 1, 1, 1, 1, 1, 1]), 4: torch.tensor([0, 1, 2, 2, 3, 3, 3, 3])}
STOPPED = 3


class Net(torch.nn.Module):
    """768 -> hidden per side, pairwise products, then 16 -> 32 -> 1 for each output bucket.

    With `king_buckets` 2 or 4 the first layer has that many blocks of 768 inputs, chosen by the rank of the side's own king. A
    `factoriser` is one more block, added to every king bucket's (`InputArch::MirroredFactored` in Rust).
    """

    def __init__(self, hidden, amp=False, king_buckets=1, factoriser=False):
        super().__init__()
        zeros = lambda *shape: torch.nn.Parameter(torch.zeros(*shape))
        self.hidden, self.amp = hidden, amp
        self.king_buckets, self.factoriser = king_buckets, factoriser
        self.ft, self.ft_bias = zeros((king_buckets + factoriser) * INPUTS, hidden), zeros(hidden)
        self.w1, self.b1 = zeros(BUCKETS, L1, hidden), zeros(BUCKETS, L1)
        self.w2, self.b2 = zeros(BUCKETS, L2, L1), zeros(BUCKETS, L2)
        self.w3, self.b3 = zeros(BUCKETS, L2), zeros(BUCKETS)

    def accumulate(self, features, king):
        """The first layer without its bias. Rows of one king bucket are multiplied together, with the sum of the weights they use."""
        if self.king_buckets == 1:
            return features @ self.ft
        blocks = self.ft.view(-1, INPUTS, self.hidden)
        shared = blocks[-1] if self.factoriser else 0
        kb = KING_BUCKET[self.king_buckets].to(king.device)[king // 8]
        order = kb.argsort(stable=True)
        groups = features[order].split(kb.bincount(minlength=self.king_buckets).tolist())
        acc = torch.cat([g @ (blocks[b] + shared) for b, g in enumerate(groups)])
        return acc[order.argsort()]

    def forward(self, features, king, bucket):
        """`features` is [2 * batch, 768] of 0 and 1: every side to move, then every other side; `king` their own kings' squares."""
        with torch.autocast(features.device.type, torch.float16, enabled=self.amp):
            acc = self.accumulate(features, king)
        acc = (acc.float() + self.ft_bias).clamp(0, 1)
        lo, hi = acc.split(self.hidden // 2, 1)
        us, them = (lo * hi).chunk(2)
        x = torch.cat((us, them), 1)
        rows = torch.arange(len(x), device=x.device)
        pick = lambda z, width: z.view(-1, BUCKETS, width)[rows, bucket]
        z1 = F.linear(x, self.w1.view(-1, self.hidden), self.b1.view(-1))
        h1 = pick(z1, L1).clamp(0, 1)
        h2 = pick(F.linear(h1, self.w2.view(-1, L1), self.b2.view(-1)), L2).clamp(0, 1)
        return pick(F.linear(h2, self.w3, self.b3), 1).squeeze(1)

    def file_order(self):
        """(parameter, bucket or None) in the order of the .f32 file."""
        yield from ((self.ft, None), (self.ft_bias, None))
        for b in range(BUCKETS):
            yield from ((p, b) for p in (self.w1, self.b1, self.w2, self.b2, self.w3, self.b3))

    def to_f32(self):
        parts = [(p if b is None else p[b]).detach().reshape(-1) for p, b in self.file_order()]
        return torch.cat(parts).cpu().numpy().astype("<f4")

    @torch.no_grad()
    def load_f32(self, flat):
        flat, at = torch.from_numpy(np.array(flat, "<f4")), 0
        if len(flat) != (want := sum(p.numel() for p in self.parameters())):
            raise ValueError(f"{len(flat)} weights, expected {want} at width {self.hidden}")
        for p, b in self.file_order():
            part = p if b is None else p[b]
            part.copy_(flat[at : at + part.numel()].view(part.shape))
            at += part.numel()

    @torch.no_grad()
    def init_random(self, seed):
        """The CPU trainer's distribution (not its draws): uniform in +-1/sqrt(fan in), one head for all buckets."""
        rng = torch.Generator().manual_seed(seed)
        draw = lambda shape, fan_in: (torch.rand(shape, generator=rng) * 2 - 1) / fan_in**0.5
        self.ft.copy_(draw(self.ft.shape, INPUTS))
        if self.factoriser:
            self.ft[: self.king_buckets * INPUTS] = 0
        for w, fan_in in ((self.w1, self.hidden), (self.w2, L1), (self.w3, L2)):
            w.copy_(draw(w.shape[1:], fan_in).expand_as(w))


def decode(occ, pcs, score, result, wdl):
    """(features [2n, 768], king squares [2n], bucket [n], target [n]) of n records; `ChessBoard` and `decode_for` in Rust."""
    n, dev = len(occ), occ.device
    squares = torch.arange(64, device=dev)
    on = (occ[:, None] >> squares) & 1
    index = (on.cumsum(1) - 1).clamp(min=0)
    pc = (pcs.gather(1, index >> 1).long() >> (4 * (index & 1))) & 15
    colour, piece = pc >> 3, pc & 7
    sides, kings = [], []
    for flip, them in ((0, 0), (56, 1)):
        mine = (on == 1) & (piece == 5) & (colour == them)
        king = mine.long().argmax(1) ^ flip
        kings.append(king)
        mirror = torch.where(king % 8 >= 4, 7, 0)[:, None]
        f = (colour ^ them) * 384 + piece * 64 + (squares ^ flip ^ mirror)
        # Empty squares go to one input too many, cut off below.
        sides.append(torch.where(on == 1, f, INPUTS))
    x = torch.zeros(2 * n, INPUTS + 1, device=dev)
    x.scatter_(1, torch.cat(sides), 1.0)
    bucket = ((on.sum(1) - 2) // 4).clamp(max=BUCKETS - 1)
    target = torch.sigmoid(score.float() / SCALE)
    blended = (1 - wdl) * target + wdl * result.float() / 2
    return x[:, :INPUTS], torch.cat(kings), bucket, torch.where(result == RESULT_NONE, target, blended)


def to_device(columns, dev):
    occ, *rest = columns
    tensors = [torch.from_numpy(np.array(c)) for c in (occ.view("<i8"), *rest)]
    return [t.to(dev) for t in tensors]


@torch.no_grad()
def val_losses(net, val, wdl, batch):
    """Mean squared error against the blended target and, where there is one, the game result alone."""
    blend = result = torch.zeros((), dtype=torch.float64)
    amp, net.amp = net.amp, False
    for start in range(0, len(val[0]), batch):
        part = [c[start : start + batch] for c in val]
        *inputs, target = decode(*part, wdl)
        pred = torch.sigmoid(net(*inputs))
        blend = blend + ((pred - target) ** 2).double().sum().cpu()
        has = part[3] != RESULT_NONE
        result = result + ((pred - part[3] / 2) ** 2)[has].double().sum().cpu()
    net.amp = amp
    return blend.item() / len(val[0]), result.item() / max(1, int((val[3] != RESULT_NONE).sum()))


def learning_rate(base, epoch, epochs):
    """x0.3 at 50%, 75% and 90% of the epochs."""
    return base * 0.3 ** sum(epoch / epochs >= d for d in (0.5, 0.75, 0.9))


def seeded(*key):
    """A seed for (run, epoch, shard...) that is unrelated to its neighbours'."""
    return int(np.random.SeedSequence(key).generate_state(1, np.uint64)[0] >> 1)


def prefetch(paths):
    """Loads the shards on a thread, one ahead."""
    q, stop = queue.Queue(maxsize=1), threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                return q.put(item, timeout=0.2)
            except queue.Full:
                pass

    def work():
        try:
            for p in paths:
                put(shards.load(p))
                if stop.is_set():
                    return
        except Exception as e:  # handed to the training thread
            put(e)

    threading.Thread(target=work, daemon=True).start()
    try:
        for _ in paths:
            item = q.get()
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()


def write_atomically(path, write):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shards", type=Path, action="append", required=True, help="directory of .lms or .bin shards")
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--init", type=Path, help="starting weights (default: random)")
    p.add_argument("--out", type=Path, required=True, help="path without suffix")
    p.add_argument("--hidden", type=int, default=768)
    p.add_argument("--king-buckets", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--factoriser", action="store_true", help="a block of inputs shared by the king buckets")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--wdl", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--precision", choices=("fp32", "amp"), default="fp32")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint-minutes", type=float, default=10)
    p.add_argument("--stop-after-minutes", type=float, default=float("inf"))
    p.add_argument("--stop-after-shards", type=int, default=-1, help="for tests: stop at a checkpoint after N shards")
    cfg = p.parse_args(argv)
    if cfg.factoriser and cfg.king_buckets == 1:
        p.error("--factoriser needs --king-buckets 2 or 4")
    return cfg


def main(argv=None):
    cfg = parse_args(argv)
    t0 = time.monotonic()
    log = lambda *a: print(*a, file=sys.stderr, flush=True)
    dev = torch.device(cfg.device)
    files = sorted((f for d in cfg.shards for f in d.iterdir() if f.name.startswith("shard-") and f.suffix in (".lms", ".bin")), key=lambda f: f.name)
    if not files:
        sys.exit("no shards")
    names = [f.name for f in files]
    if len({f.stem for f in files}) != len(files):
        sys.exit("a shard is there twice")
    val = to_device(shards.load(cfg.val), dev)

    net = Net(cfg.hidden, cfg.precision == "amp", cfg.king_buckets, cfg.factoriser).to(dev)
    if cfg.init:
        net.load_f32(np.fromfile(cfg.init, "<f4"))
    else:
        net.init_random(cfg.seed)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8, fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler(dev.type, init_scale=1024.0, enabled=net.amp)

    # What a checkpoint must agree on to be continued.
    recipe = {k: getattr(cfg, k) for k in ("hidden", "king_buckets", "factoriser", "epochs", "batch", "lr", "wdl", "seed", "precision")}
    recipe["shards"] = names
    ckpt_path = cfg.out.with_name(cfg.out.name + ".ckpt")
    at = {"epoch": 0, "shard": 0, "loss": 0.0, "seen": 0, "left": None, "steps": 0, "train_s": 0.0}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=True)
        if ck["recipe"] != recipe:
            sys.exit(f"{ckpt_path} is from a run with other settings or shards")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        at = ck["at"]
        log(f"resumed at epoch {at['epoch'] + 1}, shard {at['shard']}, step {at['steps']}")
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    log(f"{len(files)} shards, {len(val[0])} validation positions, hidden {cfg.hidden}, {cfg.king_buckets} king bucket(s){" with factoriser" * cfg.factoriser}, {cfg.precision} on {gpu}")

    def checkpoint():
        state = {"recipe": recipe, "net": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "at": at}
        write_atomically(ckpt_path, lambda tmp: torch.save(state, tmp))

    def step(cols):
        *inputs, target = decode(*cols, cfg.wdl)
        loss = ((torch.sigmoid(net(*inputs)) - target) ** 2).sum()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss / len(target)).backward()
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            for p in net.parameters():
                p.clamp_(-CLIP, CLIP)
        at["steps"] += 1
        return loss.detach()

    last_ckpt, shards_done = time.monotonic(), 0
    stopping = lambda: time.monotonic() - t0 > cfg.stop_after_minutes * 60 or shards_done == cfg.stop_after_shards
    while at["epoch"] < cfg.epochs:
        epoch = at["epoch"]
        lr = learning_rate(cfg.lr, epoch, cfg.epochs)
        for g in opt.param_groups:
            g["lr"] = lr
        order = np.random.default_rng(seeded(cfg.seed, epoch)).permutation(len(files))[at["shard"] :]
        for i, columns in zip(order, prefetch([files[i] for i in order])):
            start = time.monotonic()
            cols = to_device(columns, dev)
            n = len(cols[0])
            perm = torch.randperm(n, device=dev, generator=torch.Generator(dev).manual_seed(seeded(cfg.seed, epoch, int(i))))
            # What is left of the last shard begins the first batch, so all but an epoch's last are full.
            left, used = at["left"], 0
            total = torch.zeros((), dtype=torch.float64, device=dev)
            while True:
                have = len(left[0]) if left else 0
                idx = perm[used : used + cfg.batch - have]
                used += len(idx)
                part = [c[idx] for c in cols]
                if left:
                    part = [torch.cat(p) for p in zip(left, part)]
                    left = None
                if len(part[0]) < cfg.batch:
                    break
                total += step(part)
            at["shard"] += 1
            at["seen"] += n
            at["left"] = part
            if at["shard"] == len(files):
                if len(part[0]):
                    total += step(part)
                at["left"] = None
            at["loss"] += total.item()
            at["train_s"] += time.monotonic() - start
            shards_done += 1
            stop = stopping()
            if at["shard"] < len(files) and (stop or time.monotonic() - last_ckpt > cfg.checkpoint_minutes * 60):
                checkpoint()
                last_ckpt = time.monotonic()
                log(f"checkpoint: epoch {epoch + 1}, {at['shard']}/{len(files)} shards, train {at['loss'] / at['seen']:.6f}, {at['seen'] / at['train_s']:.0f} pos/s")
                if stop:
                    return STOPPED
        v, vr = val_losses(net, val, cfg.wdl, cfg.batch)
        log(f"epoch {epoch + 1:3}/{cfg.epochs} lr {lr:.6f} train {at['loss'] / at['seen']:.6f} val {v:.6f} val_result {vr:.6f} {at['train_s']:.1f} s ({at['seen'] / max(at['train_s'], 1e-9):.0f} pos/s) at {time.monotonic() - t0:.0f} s")
        flat = net.to_f32()
        if not np.isfinite(flat).all():
            sys.exit("the weights are not finite")
        write_atomically(cfg.out.with_name(cfg.out.name + ".f32"), flat.tofile)
        at.update(epoch=epoch + 1, shard=0, loss=0.0, seen=0, train_s=0.0, left=None)
        checkpoint()
        last_ckpt = time.monotonic()
        if epoch + 1 < cfg.epochs and stopping():
            return STOPPED
    log(f"done in {time.monotonic() - t0:.0f} s, {at['steps']} steps, wrote {cfg.out}.f32")
    return 0


if __name__ == "__main__":
    sys.exit(main())
