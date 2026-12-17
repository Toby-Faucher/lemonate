# AGENTS.md

Lemonate: a UCI chess engine in Rust, std only. Docs: [`readme.md`](readme.md), [`docs/development.md`](docs/development.md) (code map, tests, measuring), [`docs/GUIDE.md`](docs/GUIDE.md), [`docs/uci.md`](docs/uci.md).

## Build and check
- Build: `RUSTFLAGS="-C target-cpu=native -C target-feature=+bmi2,+popcnt" cargo build --release` (ARM: `-C target-cpu=native` only). Toolchain is pinned in `rust-toolchain.toml`.
- Tests: `cargo test --release`; deep perft: `cargo test --release --features slow-tests --test perft`.
- Python tooling tests: `python3 bench/test_bench.py` (also `test_sprt`, `test_spsa`, `test_batch`, `test_candidate`); CI lists them all in `.github/workflows/ci.yml`.
- Lint, all required in CI: `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check`, `caltrop check` (rules in `caltrop.toml`, pinned in CI). In tests assert the value or which error, never bare `is_ok`/`is_err`.
- A change must not alter `bench 12` nodes unless it is meant to change the search: give nodes before and after in the PR.

## Research: candidate to SPRT
Details: [`bench/README.md`](bench/README.md), [`research/README.md`](research/README.md); every result: [`research/CATALOG.md`](research/CATALOG.md); ideas: [`research/backlog.md`](research/backlog.md).
1. Branch `exp/NUMBER[letter]-slug` from `origin/main`.
2. `bench/candidate.py NAME BRANCH --max-games N [--dry-run]` builds, tests, and prints `bench 12` nodes for base and branch. Equal nodes: speed-only, use `bench/bench.py check`. Different nodes: a tree change, needs an SPRT.
3. It prints the `bench/sprt.py start NAME BASE CAND ...` command and runs it only with `--queue` (and not above load 20 without `--force`).
4. `bench/sprt.py status|queue|wait|pause|resume|cancel`; when done `bench/sprt.py record NAME ID` writes `research/experiments/ID/`.
5. Several candidates on one base: `bench/sprt.py race start RACE BASE ARM=CAND ...` (2-6 arms, one SPRT each, losers dropped at H0; `bench/README.md`). A race H1 is a screen: confirm it with a normal SPRT before merging.

## SPRT conventions
- Defaults (`research/config.toml`, 10+0.1): a gain SPRT is `[0, 10]` with alpha 0.05 and beta 0.2 (a backtest on 28 finished `[0, 5]` tests: about 65% fewer games); fixes and node-identical changes use the non-regression guard `--guard` (`--elo0 -3 --elo1 1`), which keeps beta 0.05. `--alpha`/`--beta` override. `sprt.py start` prints the power card and warns when the cap cannot reach elo1; `sprt.py power` prints it without queueing. `record` saves each match's pair sequence in `research/experiments/ID/pairs.txt`.
- One SPRT plays at a time: every match waits on `~/.cache/lemonate-sprt.lock` (`flock`), shared by all worktrees. It uses CPUs 0-15 at `nice 10`. Do not run `bench.py history` or `run` while a match plays.

## Pushing
- On bawn enable the speed gate once: `git config core.hooksPath bench/hooks`. Each push runs `bench/bench.py check`; a measured slowdown over 1% blocks it.
- While an SPRT keeps CPUs 0-15 busy, use the E-cores 16-19: `LEMONATE_BENCH_CORES=efficiency git push`. To start without waiting for a quiet machine: `LEMONATE_BENCH_NO_WAIT=1 git push`. For a known, intended slowdown: `LEMONATE_BENCH=skip git push`.
- Off bawn the hook skips itself.

## Data and nets (bawn)
- Training data is in `~/data/lemonate-nnue/` (batch 1 is `batch1`), never in the repo. The repo holds one embedded net in `nets/`.
- Generate and train with `nice -n 19 ionice -c3` and about 4 threads while a match plays (`target/release/datagen`, `nnue-trainer`); see [`research/nnue/README.md`](research/nnue/README.md).
- Compare nets on one fixed file: `research/nnue/make-val.sh OUT.bin`, then `nnue-trainer --val OUT.bin`; read `val_result`. `--dedupe` drops repeated boards. Recipe flags stay off by default and a default run must stay bit-identical.
- While an SPRT keeps CPUs 0-15 busy, datagen runs pinned to the E-cores (`taskset -c 16-19 nice -n 19 ionice -c3 target/release/datagen ...`); with the SPRT line paused it can use all 20 threads (about 8M positions/hour on the P-cores, 2.4M/hour on the E-cores).
- Nets and their training logs are in `~/data/lemonate-nnue/nets/` (`netN.nnue` and the float `netN.f32`, which `--init` takes); the fixed validation files are in `~/data/lemonate-nnue/val/`. The trainer's own `val` numbers differ between runs (the split depends on the data), so compare nets only on a fixed `--val` file.
