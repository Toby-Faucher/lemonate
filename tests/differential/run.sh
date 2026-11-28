#!/usr/bin/env bash
# Differential perft against Stockfish on bawn (or any machine with nix).
#
#   tests/differential/run.sh [POSITIONS] [DEPTH] [BOOK]
#
# Defaults: 3000 positions, depth 4, the UHO book the SPRT runner caches on bawn. Stockfish
# comes from PATH, or from nixpkgs through `nix shell` when it is not installed. Exit status 1
# means at least one position disagrees (printed on stdout).
set -euo pipefail

n=${1:-3000}
depth=${2:-4}
book=${3:-$HOME/.cache/lemonate-books/dl/UHO_Lichess_4852_v1.epd}
root=$(cd "$(dirname "$0")/../.." && pwd)

if [[ ! -r $book ]]; then
    echo "no opening book at $book (pass one as the third argument; any FEN-per-line file works)" >&2
    exit 2
fi

sf=$(command -v stockfish || true)
if [[ -z $sf ]]; then
    sf=$(nix build --no-link --print-out-paths nixpkgs#stockfish)/bin/stockfish
fi

cd "$root"
cargo build --release --quiet --example walk_perft
# A fixed shuffle seed keeps runs reproducible; change the seed to cover other positions.
shuf -n "$n" --random-source=<(yes) "$book" \
    | cut -d' ' -f1-6 \
    | target/release/examples/walk_perft "$depth" \
    | python3 tests/differential/diff_perft.py "$depth" "$sf"
