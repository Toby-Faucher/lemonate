#!/usr/bin/env bash
# Profile-guided release build of the engine (the `lemonate` binary).
#
#   scripts/pgo-build.sh [--cpu CPU] [--simd LEVEL] [--out PATH] [--nodes N] [--plies N]
#
# CPU is a `-C target-cpu` value: `native` (default; adds bmi2 and popcnt as docs/development.md
# does), or a level such as `x86-64-v2`, which is what the lichess bot on node1 (no AVX2) runs.
# The profile must come from a binary built for the SAME level it is applied to, so each CPU
# gets its own profile and its own cargo target dir (target/pgo-CPU); a v2 profile is never
# made by a native binary. The NNUE picks its kernels at run time, so the profile run is capped
# to the kernel the target CPU will use (LEMONATE_SIMD): sse41 for x86-64 and x86-64-v2, so a
# profile made on an AVX2 machine still covers the SSE4.1 code. --simd overrides (scalar, sse41,
# avx2); the default for any other CPU is no cap.
#
# Three steps:
#   1. build with -Cprofile-generate
#   2. run `bench` and a fixed-node self-play (scripts/pgo-selfplay.py) to write the profile,
#      then merge it with llvm-profdata
#   3. build again with -Cprofile-use
#
# The result is target/pgo-CPU/release/lemonate, copied to --out when given. PGO does not change
# what the search does: `bench` prints the same node count as a normal build (the script checks
# this and fails if not). Needs llvm-profdata: `rustup component add llvm-tools` (or set
# LLVM_PROFDATA). Set RUSTFLAGS_EXTRA for more flags; they apply to all three builds.
set -euo pipefail

cpu=native
out=
nodes=20000
plies=60
simd=
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) cpu=${2:?--cpu needs a value}; shift 2 ;;
    --simd) simd=${2:?--simd needs a value}; shift 2 ;;
    --out) out=${2:?--out needs a path}; shift 2 ;;
    --nodes) nodes=${2:?--nodes needs a value}; shift 2 ;;
    --plies) plies=${2:?--plies needs a value}; shift 2 ;;
    -h|--help) awk 'NR > 1 && /^#/ {print} /^set /{exit}' "$0"; exit 0 ;;
    *) echo "pgo-build: unknown argument: $1" >&2; exit 2 ;;
  esac
done

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

if [ -z "$simd" ]; then
  case "$cpu" in x86-64|x86-64-v2) simd=sse41 ;; esac
fi

base="-C target-cpu=$cpu"
[ "$cpu" = native ] && base="$base -C target-feature=+bmi2,+popcnt"
base="$base ${RUSTFLAGS_EXTRA:-}"

target="$root/target/pgo-$cpu"
profdir="$target/profile"
export CARGO_TARGET_DIR="$target"

profdata=${LLVM_PROFDATA:-}
if [ -z "$profdata" ]; then
  profdata=$(find "$(rustc --print sysroot)/lib/rustlib" -name llvm-profdata -type f 2>/dev/null | head -n1 || true)
fi
if [ -z "$profdata" ] && command -v llvm-profdata >/dev/null; then profdata=$(command -v llvm-profdata); fi
if [ -z "$profdata" ]; then
  echo "pgo-build: llvm-profdata not found; run 'rustup component add llvm-tools' or set LLVM_PROFDATA" >&2
  exit 1
fi

# `bench` is a UCI command, so it goes in on stdin; its node count is the search's fingerprint.
bench_nodes() { printf 'bench\nquit\n' | env ${simd:+LEMONATE_SIMD=$simd} "$1" | awk '/^Nodes searched/ {print $4}'; }

echo "pgo-build: [1/3] instrumented build ($cpu)"
rm -rf "$profdir"
mkdir -p "$profdir"
RUSTFLAGS="$base -C profile-generate=$profdir" cargo build --release --bin lemonate
gen="$target/release/lemonate"

echo "pgo-build: [2/3] collecting the profile${simd:+ (LEMONATE_SIMD=$simd)}"
if [ -n "$simd" ]; then export LEMONATE_SIMD=$simd; fi
# %m gives each process its own file name; %p is avoided so a re-run does not pile up files.
export LLVM_PROFILE_FILE="$profdir/lemonate-%m.profraw"
gen_nodes=$(bench_nodes "$gen")
python3 "$root/scripts/pgo-selfplay.py" "$gen" --nodes "$nodes" --plies "$plies"
unset LLVM_PROFILE_FILE LEMONATE_SIMD
"$profdata" merge -o "$profdir/merged.profdata" "$profdir"/*.profraw
echo "pgo-build: merged $(ls "$profdir"/*.profraw | wc -l) raw profile(s)"

echo "pgo-build: [3/3] optimised build with the profile"
# Same flags as step 1 apart from the profile one, and a changed RUSTFLAGS rebuilds everything.
RUSTFLAGS="$base -C profile-use=$profdir/merged.profdata -C llvm-args=-pgo-warn-missing-function" \
  cargo build --release --bin lemonate
bin="$target/release/lemonate"

# PGO must not change the search. Compare against the instrumented build (same source, same flags).
use_nodes=$(bench_nodes "$bin")
if [ -z "$use_nodes" ] || [ "$use_nodes" != "$gen_nodes" ]; then
  echo "pgo-build: bench nodes differ: instrumented ${gen_nodes:-none}, PGO ${use_nodes:-none}" >&2
  exit 1
fi
echo "pgo-build: bench nodes $use_nodes (same as the instrumented build)"

if [ -n "$out" ]; then
  cp "$bin" "$out"
  echo "pgo-build: copied to $out"
fi
echo "pgo-build: done: $bin"
