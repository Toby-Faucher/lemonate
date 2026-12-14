#!/usr/bin/env bash
# Makes a held-out validation file for `nnue-trainer --val`: self-play from a seed that no
# training batch used, concatenated into one .bin file.
#
#   research/nnue/make-val.sh OUT.bin [GAMES=7000] [SEED=9999]
#
# About 146 positions are kept per game at the default 5000 nodes, so 7000 games is about 1M
# positions. Needs target/release/datagen (cargo build --release --bin datagen). Seeds already in
# use: 1 (batch 1), 1001-1004 and 2001-2004 (the CPU pool); the trainer also prints how many
# training positions repeat a board of the val file. THREADS (default 4) sets the datagen threads,
# NODES (default 5000) the search nodes, which must match the training data's.
set -eu
[ $# -ge 1 ] && [ $# -le 3 ] || { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
out=$1 games=${2:-7000} seed=${3:-9999}
root=$(cd "$(dirname "$0")/../.." && pwd)
datagen=$root/target/release/datagen
[ -x "$datagen" ] || { echo "make-val: $datagen not built (cargo build --release --bin datagen)" >&2; exit 1; }
[ ! -e "$out" ] || { echo "make-val: $out exists; refusing to overwrite it" >&2; exit 1; }
case $seed in 1 | 1001 | 1002 | 1003 | 1004 | 2001 | 2002 | 2003 | 2004)
  echo "make-val: seed $seed was used for training data" >&2; exit 1 ;;
esac
tmp=$(mktemp -d "$(dirname "$out")/.make-val.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
nice -n 19 "$datagen" --out "$tmp/games" --games "$games" --seed "$seed" \
  --threads "${THREADS:-4}" --nodes "${NODES:-5000}" >&2
cat "$tmp"/games/chunk-*.bin >"$tmp/val.bin"
mv "$tmp/val.bin" "$out"
echo "$out: $(($(stat -c %s "$out") / 32)) positions, seed $seed, $games games"
sha256sum "$out"
