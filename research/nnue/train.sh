#!/usr/bin/env bash
# Prints (or runs) the nnue-trainer command of a net recipe in research/nnue/nets/.
#
#   research/nnue/train.sh RECIPE.json [options] [-- EXTRA TRAINER ARGS]
#
#   (no mode)      print the whole command: taskset, nice, trainer and its arguments
#   --args         print the trainer's arguments only, one per line (for diffs)
#   --run          run the command (needs the data dirs and the trainer binary)
#   --out FILE     net file to write (default: $DATA/nets/NAME.nnue)
#   --threads N    trainer threads (default: the recipe's)
#   --cpus LIST    taskset CPU list (default: the recipe's; "none" = no taskset)
#   --trainer BIN  trainer binary (default: $LEMONATE_TRAINER or target/release/nnue-trainer)
#
# DATA is $LEMONATE_DATA, default ~/data/lemonate-nnue; the recipe's data paths are relative to it.
# A recipe field that says "unknown" was not recorded; the command uses only fields that are known.
set -eu
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)
usage() { sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
[ $# -ge 1 ] || usage
recipe=$1; shift
mode=print; out=; threads=; cpus=; trainer=${LEMONATE_TRAINER:-$root/target/release/nnue-trainer}
extra=()
while [ $# -gt 0 ]; do
  case $1 in
    --args) mode=args ;;
    --run) mode=run ;;
    --out) out=${2:?--out needs a file}; shift ;;
    --threads) threads=${2:?--threads needs a number}; shift ;;
    --cpus) cpus=${2:?--cpus needs a list}; shift ;;
    --trainer) trainer=${2:?--trainer needs a file}; shift ;;
    --) shift; extra=("$@"); break ;;
    -h|--help) usage ;;
    *) echo "train.sh: unknown option $1" >&2; usage ;;
  esac
  shift
done
[ -f "$recipe" ] || { echo "train.sh: no recipe file $recipe" >&2; exit 2; }
DATA=${LEMONATE_DATA:-$HOME/data/lemonate-nnue}

# Python does the JSON; it prints one field per line: 3 header lines, then the arguments.
lines=$(python3 -I - "$recipe" "$DATA" "$out" "$threads" <<'PY'
import json, sys
recipe, data, out, threads = sys.argv[1:5]
r = json.load(open(recipe))
if r.get("schema") != 1:
    sys.exit("train.sh: %s: schema %r, expected 1" % (recipe, r.get("schema")))
args = []
for d in r["data"]["dirs"]:
    args += ["--data", "%s/%s" % (data, d["path"])]
args += ["--out", out or "%s/nets/%s.nnue" % (data, r["net"])]
args += r["trainer"]["args"]
t = threads or r["run"]["threads"]
if not str(t).isdigit():
    sys.exit("train.sh: threads %r is not a number (recipe has %r)" % (t, r["run"]["threads"]))
args += ["--threads", str(t)]
run = r["run"]
print(run["cpus"] if str(run["cpus"]) != "unknown" else "none")
print(run["nice"] if str(run["nice"]) != "unknown" else "none")
print(r["net"])
for a in args:
    print(a)
PY
)
mapfile -t fields <<<"$lines"
rcpus=${fields[0]}; rnice=${fields[1]}
targs=("${fields[@]:3}" ${extra[@]+"${extra[@]}"})
cpus=${cpus:-$rcpus}

cmd=()
[ "$cpus" = none ] || cmd+=(taskset -c "$cpus")
[ "$rnice" = none ] || cmd+=(nice -n "$rnice")
cmd+=("$trainer" "${targs[@]}")

case $mode in
  args) printf '%s\n' "${targs[@]}" ;;
  print) printf '%q ' "${cmd[@]}"; echo ;;
  run)
    [ -x "$trainer" ] || { echo "train.sh: trainer $trainer is not built (cargo build --release --bin nnue-trainer)" >&2; exit 1; }
    exec "${cmd[@]}" ;;
esac
