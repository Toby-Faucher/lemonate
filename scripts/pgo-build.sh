#!/usr/bin/env bash
# Profile-guided optimisation (PGO) release build of the engine, like Stockfish's `make profile-build`.
#
#   1. build an instrumented `lemonate` (rustc -C profile-generate),
#   2. run a fixed, single-threaded workload on it: `bench` at depth 12, then four self-play games of 100
#      plies, every move searched to a fixed depth over UCI (opening, middlegame and endgame code all get counted),
#   3. merge the raw profiles with llvm-profdata,
#   4. build the final binary with -C profile-use and copy it to --out.
#
# PGO changes only how the compiler lays out and inlines the code. The search is the same code, so
# `bench` must print the same node count as the plain release build; this script checks the final
# binary against the instrumented one and fails on a difference. The workload uses fixed depths and one
# thread, so the same source, compiler and RUSTFLAGS give the same profile (and the same binary).
#
# Needs no network: only cargo, rustc and an llvm-profdata of the same LLVM major as rustc (see below).
#
# Usage: scripts/pgo-build.sh [options]
#   --src DIR       source tree to build (default: the repo this script is in; bench/sprt.py passes a
#                   checkout of the commit it tests, so old commits are built with this script)
#   --out FILE      where to put the binary (default: DIR/target/release/lemonate-pgo, DIR from --src)
#   --target TRIPLE cargo --target, for example x86_64-unknown-linux-musl (static binary for the lab)
#   --work DIR      scratch directory for target dirs and profiles (default: SRC/target/pgo)
#   --depth N       depth of the `bench` part of the workload (default 12)
#   --games N       number of self-play games (default 4)
#   --plies N       length of each game in plies (default 100)
#   --game-depth N  search depth of every self-play move (default 11)
#   --jobs N        cargo -j (default: $CARGO_BUILD_JOBS, else 3)
#   --dry-run       print what would run and exit (no builds)
#   -h, --help      this text
#
# Environment:
#   RUSTFLAGS       passed to both builds, as for a plain `cargo build --release` (docs/development.md)
#   LLVM_PROFDATA   path of llvm-profdata. Default: the one of rustup's `llvm-tools` component, else
#                   `llvm-profdata` on PATH. Its LLVM major version must equal rustc's (`rustc -vV`);
#                   a newer or older tool can write a profile rustc then ignores or rejects. With nix:
#                   nix build nixpkgs#llvmPackages_21.llvm (rustc 1.95 uses LLVM 21) and point
#                   LLVM_PROFDATA at result/bin/llvm-profdata.
#
# On rustup: `rustup component add llvm-tools` (once) gives the matching llvm-profdata.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(cd "$here/.." && pwd)"
out=""
target=""
work=""
depth=12
games=4
plies=100
gdepth=11
jobs="${CARGO_BUILD_JOBS:-3}"
dry=0

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "pgo-build: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --src) src="$(cd "$2" && pwd)"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --target) target="$2"; shift 2 ;;
        --work) work="$2"; shift 2 ;;
        --depth) depth="$2"; shift 2 ;;
        --games) games="$2"; shift 2 ;;
        --plies) plies="$2"; shift 2 ;;
        --game-depth) gdepth="$2"; shift 2 ;;
        --jobs) jobs="$2"; shift 2 ;;
        --dry-run) dry=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
done

[ -f "$src/Cargo.toml" ] || die "no Cargo.toml in $src"
[ -n "$work" ] || work="$src/target/pgo"
[ -n "$out" ] || out="$src/target/release/lemonate-pgo"
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
case "$work" in /*) ;; *) work="$PWD/$work" ;; esac
tflag=()
tdir=""
if [ -n "$target" ]; then tflag=(--target "$target"); tdir="$target/"; fi
rustflags="${RUSTFLAGS:-}"
raw="$work/raw"
merged="$work/merged.profdata"
gen_target="$work/target-gen"
use_target="$work/target-use"

if [ "$dry" = 1 ]; then
    echo "pgo-build: dry run, nothing is built"
    echo "  src      $src"
    echo "  out      $out"
    echo "  work     $work"
    echo "  target   ${target:-(host)}"
    echo "  RUSTFLAGS $rustflags"
    echo "  1. cargo build --release --bin lemonate -j $jobs ${tflag[*]} --target-dir $gen_target   (RUSTFLAGS += -C profile-generate=$raw)"
    echo "  2. workload: bench $depth; $games self-play games of $plies plies at depth $gdepth, one thread"
    echo "  3. llvm-profdata merge -o $merged $raw/*.profraw"
    echo "  4. cargo build --release --bin lemonate -j $jobs ${tflag[*]} --target-dir $use_target   (RUSTFLAGS += -C profile-use=$merged)"
    echo "  5. check bench nodes of both binaries are equal; copy to $out"
    exit 0
fi

# llvm-profdata of the same LLVM as rustc.
rustc_llvm="$(rustc -vV | sed -n 's/^LLVM version: *//p')"
[ -n "$rustc_llvm" ] || die "cannot read rustc's LLVM version from 'rustc -vV'"
profdata="${LLVM_PROFDATA:-}"
if [ -z "$profdata" ]; then
    sysroot="$(rustc --print sysroot)"
    host="$(rustc -vV | sed -n 's/^host: *//p')"
    if [ -x "$sysroot/lib/rustlib/$host/bin/llvm-profdata" ]; then
        profdata="$sysroot/lib/rustlib/$host/bin/llvm-profdata"
    else
        profdata="$(command -v llvm-profdata || true)"
    fi
fi
[ -n "$profdata" ] && [ -x "$profdata" ] || die "no llvm-profdata. Install one with the LLVM major of rustc ($rustc_llvm):
  rustup component add llvm-tools     # rustup
  nix build nixpkgs#llvmPackages_${rustc_llvm%%.*}.llvm   # nix; then LLVM_PROFDATA=result/bin/llvm-profdata"
tool_llvm="$("$profdata" --version | sed -n 's/.*LLVM version *\([0-9][0-9.]*\).*/\1/p' | head -1)"
[ "${tool_llvm%%.*}" = "${rustc_llvm%%.*}" ] \
    || die "llvm-profdata is LLVM $tool_llvm but rustc uses LLVM $rustc_llvm; use a matching one (LLVM_PROFDATA)"

rm -rf "$work"
mkdir -p "$raw"

build() { # build TARGET_DIR EXTRA_RUSTFLAGS
    ( cd "$src" && RUSTFLAGS="$rustflags $2" CARGO_INCREMENTAL=0 CARGO_TERM_COLOR=never \
        cargo build --release --bin lemonate -j "$jobs" "${tflag[@]}" --target-dir "$1" ) >&2
}

echo "pgo-build: [1/4] instrumented build" >&2
build "$gen_target" "-C profile-generate=$raw"
gen_bin="$gen_target/${tdir}release/lemonate"
[ -x "$gen_bin" ] || die "instrumented binary missing: $gen_bin"

# One UCI process at a time; a game is played by one engine process on both sides, so the transposition
# table and history carry over between moves as in a real game. Fixed depth, one thread: reproducible.
bench_nodes() { # bench_nodes BINARY DEPTH -> node count
    printf 'bench %s\nquit\n' "$2" | "$1" | sed -n 's/^Nodes searched *: *//p'
}

selfplay() { # selfplay BINARY PLIES "opening moves"
    local bin="$1" plies="$2" moves="$3" line best n=0
    coproc ENG { "$bin"; }
    printf 'uci\nisready\nucinewgame\n' >&"${ENG[1]}"
    while [ "$n" -lt "$plies" ]; do
        printf 'position startpos moves %s\ngo depth %s\n' "$moves" "$gdepth" >&"${ENG[1]}"
        best=""
        while IFS= read -r line <&"${ENG[0]}"; do
            case "$line" in "bestmove "*) best="${line#bestmove }"; best="${best%% *}"; break ;; esac
        done
        { [ -z "$best" ] || [ "$best" = "(none)" ] || [ "$best" = "0000" ]; } && break
        moves="$moves $best"
        n=$((n + 1))
    done
    printf 'quit\n' >&"${ENG[1]}" 2>/dev/null || true
    wait "$ENG_PID" 2>/dev/null || true
}

echo "pgo-build: [2/4] workload (bench $depth, $games self-play games of $plies plies at depth $gdepth)" >&2
gen_nodes="$(bench_nodes "$gen_bin" "$depth")"
[ -n "$gen_nodes" ] || die "instrumented binary printed no bench node count"
echo "pgo-build:   instrumented bench $depth: $gen_nodes nodes" >&2
openings=("e2e4 e7e5" "d2d4 d7d5" "c2c4 e7e6" "g1f3 g8f6")
g=0
while [ "$g" -lt "$games" ]; do
    selfplay "$gen_bin" "$plies" "${openings[$((g % ${#openings[@]}))]}"
    g=$((g + 1))
done

echo "pgo-build: [3/4] merge profiles" >&2
shopt -s nullglob
files=("$raw"/*.profraw)
[ "${#files[@]}" -gt 0 ] || die "the workload wrote no .profraw files in $raw (is -C profile-generate supported for this target?)"
"$profdata" merge -o "$merged" "${files[@]}"

echo "pgo-build: [4/4] optimised build" >&2
build "$use_target" "-C profile-use=$merged -C llvm-args=-pgo-warn-missing-function"
use_bin="$use_target/${tdir}release/lemonate"
[ -x "$use_bin" ] || die "optimised binary missing: $use_bin"

# The static musl binary runs here too (it needs no libc); a binary for another CPU cannot be checked.
use_nodes="$(bench_nodes "$use_bin" "$depth")"
[ "$use_nodes" = "$gen_nodes" ] || die "bench nodes differ: instrumented $gen_nodes, PGO $use_nodes. PGO must not change the search"
echo "pgo-build:   PGO bench $depth: $use_nodes nodes (same as instrumented)" >&2

mkdir -p "$(dirname "$out")"
cp "$use_bin" "$out.tmp" && mv "$out.tmp" "$out"
echo "pgo-build: wrote $out" >&2
