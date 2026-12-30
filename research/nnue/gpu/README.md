# GPU trainer

`train.py` is the v4 recipe of `nnue-trainer --arch v4` in PyTorch, made to run on Kaggle's free GPUs. The data goes there as
packed shards; the weights come back as an `.f32` file, and the CPU trainer turns that into the net file, so there is one
quantiser.

| file | what it does |
|---|---|
| `nnue-trainer --stream --export-shards DIR --shards N` | the run's data as N mixed files, its validation games and its starting weights |
| `shards.py pack` | the shards at about 10 bytes a position instead of 32 (net 14v768sf2's mix) |
| `train.py` | the trainer, with checkpoints |
| `throttle.py` | runs an upload at a limited rate |
| `kaggle_job.py` | writes a private Kaggle GPU job that carries the trainer in one script |
| `test_train.py` | the checks below, also in CI |

## Steps

```bash
D=~/data/lemonate-nnue/kaggle
nnue-trainer --stream --arch v4 --data DIR [--data DIR ...] --export-shards $D/raw --shards 40 --shard-range 0..8   # then 8..16, ...
shards.py pack $D/packed $D/raw/shard-*.bin >> $D/packed.sum      # prints sha256 sums; delete the raw shards after it
throttle.py --mbit 10 -- kaggle datasets create -p FOLDER          # private unless --public
kaggle_job.py JOB --user USER --name NAME --dataset USER/SLUG -- 'python train.py --shards $IN --val $IN/val.bin --init $IN/init.f32 --out $OUT/net --stop-after-minutes 660'
kaggle kernels push -p JOB
nnue-trainer --arch v4 --init net.f32 --epochs 0 --out net.nnue
```

The export prints a count and a content hash for every shard and for all training positions; over a whole export the shards add
up to `all`. A run that stopped at a checkpoint goes on when its job is pushed again with `--resume USER/NAME`.

## Same as the CPU trainer, and not

Same: positions, validation games, starting weights, features, net, target (WDL 0.25; the score alone without a game result),
squared error, batch size, Adam with bias correction, clip at 1.98, learning rate x0.3 at 50%, 75% and 90% of the epochs.

Different:

1. The order of the positions. The CPU trainer shuffles all of them every epoch. Here every position is in one of N shards for
   the whole run; each epoch takes the shards in a new order and shuffles each one. A shard is a random sample of all the data.
2. Rounding. Sums run in another order, and with `--precision amp` the first layer's products are in 16-bit floats (the head, the
   loss and the weights stay in 32).
3. At exactly 0 and 1 the clipped ReLU passes the gradient here and not there.

`--king-buckets 4 --factoriser` and `--hidden N` are the CPU trainer's flags and build width; give it the same ones when it writes the
net. A random start (no `--init`) has the CPU trainer's distribution, not its draws.

Tests: ten steps from the same start with every position in one batch give the CPU trainer's weights and losses, with king
buckets and a factoriser too; the engine
evaluates the converted net exactly like the trainer's weights in integer arithmetic; a stopped and resumed run gives the same
weights as a whole one. By hand (2026-12-28): net 14v768sf2's weights score val 0.007012 | val_result 0.068741 on its own
validation games, the figures of its training log.

Speed on one Kaggle T4 (2026-12-28, 3M positions): width 768 about 535k positions/s in fp32 and 855k with amp, width 1024 about
690k and 1536 about 490k with amp. A Kaggle session has two T4s and trains one net on each.

Exp 0350 trained net 14v768sf2 again this way: as strong as the CPU's net in 8000 games, 10 epochs of 762M positions in 2.5 hours
with amp (835k positions/s) against 4.2 hours on bawn. The two exp 0351 and 0352 nets took 3.1 and 3.2 hours, side by side. Neither shipped: width 1024
was +6.8 ± 10.9 Elo with the mark at +7.0 and then failed its SPRT (exp 0353), 4 king buckets with a factoriser were -4.9 ± 11.3.

## Why not bullet

bullet (`ba82af5`, 2026-12-23, MIT) can build this net. It has no CPU backend, so nothing could be tested off a GPU. Its loader for
these records reads them in file order, its Adam has no bias correction, and it would read our "no game result" (3) as a result
of 1.5. Each is fixable, but this comparison needs the exact recipe.
