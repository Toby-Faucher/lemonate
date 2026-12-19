# UCI reference

Lemonate speaks plain UCI on stdin/stdout. Any UCI GUI, `cutechess-cli` or `fastchess` can drive it.

```text
uci
position startpos moves e2e4 e7e5
go movetime 1000
```

## Options

| Option | Type | Default | Meaning |
|---|---|---|---|
| `Hash` | spin, 1-4096 | 64 | Transposition table size in MB |
| `Threads` | spin, 1-256 | 1 | Search threads; more than one uses Lazy SMP with a shared table |
| `Move Overhead` | spin, 0-5000 | 10 | Milliseconds kept back per move for GUI and network latency |
| `Clear Hash` | button | | Empties the transposition table |
| `OwnBook` | check | false | Answer timed `go` commands from the book while it has a legal move; analysis (`infinite`, `depth`, `nodes`, `mate`, `searchmoves`) always searches |
| `BookFile` | string | empty | Path to a Polyglot `.bin` book; loading it reports an error if it is missing or empty |
| `EvalFile` | string | empty | Path to an NNUE net file, used for every search after it loads; empty goes back to the net embedded in the binary. A file that does not load is reported and the net in use stays in use; see [`EvalFile`](#evalfile) |
| `MultiPV` | spin, 1-256 | 1 | Root moves to report per iteration, one `info ... multipv k` line each; 1 searches exactly as before |
| `Ponder` | check | false | Tells the engine the GUI may send `go ponder`; pondering works either way |
| `UCI_ShowWDL` | check | false | Print `wdl W D L` (per mille: win, draw, loss for the side to move) after the score on every `info` line; see [WDL](#wdl) |
| `UCI_Chess960` | check | false | Chess960 (Fischer random, DFRC): castling moves are read and written as the king taking its own rook (`e1h1`, not `e1g1`); see [Chess960](#chess960) |
| `SyzygyPath` | string | empty | Directories of Syzygy tables (`.rtbw` WDL, `.rtbz` DTZ), separated by `:` (`;` on Windows); setting it prints `info string Syzygy: N WDL and M DTZ tables, up to P pieces` |
| `SyzygyProbeLimit` | spin, 0-7 | 7 | Probe only positions with at most this many pieces; 0 turns probing off |

A build with `--features tune` also exposes the search constants in `src/search/params.rs` as spin
options, for SPSA tuning (`bench/spsa.py`). Normal builds keep them as constants.

## `EvalFile`

`setoption name EvalFile value <path>` loads a net from disk, so a new net can be tried or shipped
without a rebuild. The path is taken as typed (spaces and the word `value` included). An empty value
or `<empty>` returns to the net embedded in the binary, which stays the default.

- **Accepted files:** the formats the embedded net comes in (`research/nnue/README.md`): headerless
  v1 and versioned v2, v3 and v4 files, at most as wide as this build's hidden layer (768 by default;
  a v4 net must match it exactly), and at most 32 MiB. The file must be a regular file.
- **On success** the engine prints `info string EvalFile: loaded '<path>' (v<version>, <hidden>
  hidden)`. It ends a search in progress (answering its `go` as any command that replaces a search
  does) and starts over with empty hash, history and correction tables, because they hold scores of
  the old net. The `Hash`, `Threads` and `MultiPV` settings stay.
- **On failure** (missing file, a directory, too large, or not a net this build can use: wrong
  size, version, quantisation, width, or weights that could overflow) it prints
  `info string error: cannot load net '<path>': <reason>; keeping the current net`. The net in use
  stays in use and a search in progress keeps running. Nothing panics.
- A loaded net stays in memory until the process ends, since a search holds it by reference; loading
  the same file again reuses it, so only distinct nets cost memory (about 5 MB each at most).

## WDL

With `UCI_ShowWDL` on, each `info` line that has a score also has `wdl W D L` right after it (before
`lowerbound`/`upperbound`), per mille for the side to move, summing to 1000: `score cp 25 wdl 409 249
342`. A mate score is `1000 0 0` or `0 0 1000`. It is a logistic model of the score and the material on
the board at the root, fitted on Lemonate's own games; the model, how it was fitted and what it does
not cover are in [`research/wdl/README.md`](../research/wdl/README.md). The search is unchanged: the
option only changes what is printed, and `bench` nodes stay the same.

## Chess960

The engine castles with the king and rook on any start files, whatever the option says; the option
only picks the notation. With `UCI_Chess960` off, castling is the king's two-square step (`e1g1`,
`e1c1`), as for the standard game. With it on, castling is the king moving onto its own rook
(`e1h1`), in moves read from `position ... moves`, `searchmoves` and `bestmove`, `ponder` and `pv`
output. The king ends on the g file (rook on f) for the rook on its king side, or on the c file
(rook on d) for the one on its queen side, as in the rules; a king that is already there, or a
rook already on its square, stays put.

`position fen` takes the castling field as X-FEN (`KQkq`: the outermost rook on that side of the
king) or Shredder-FEN (the rook's file: `HAha`), mixed freely. Perft matches the published
Chess960 suite (`tests/perft960.rs`); the standard game's perft and `bench` nodes are unchanged.

## Syzygy tablebases

With tables loaded, the search probes WDL at nodes with no castling rights, the 50-move count at 0
and at most `SyzygyProbeLimit` pieces (after the transposition table, never at the root). A root in
the tables keeps only the moves with the best DTZ rank (WDL when a DTZ table is missing) and then
searches those without further probes. A tablebase win scores `cp 99000` less the ply it is found
at; `info` lines add `tbhits` once a probe succeeded. The prober is in `src/syzygy` (std only; a
port of Fathom, see [License](../readme.md#license)).

## `go`

`go` understands `depth`, `nodes`, `movetime`, `mate`, `wtime/btime/winc/binc/movestogo`,
`infinite`, `searchmoves` and `ponder`. A ponder search ignores the clock until `ponderhit`, then
plays on the clock from that moment; it answers only after `ponderhit` or `stop`. `bestmove` names
the expected reply as `ponder <move>` when the PV has one.

## Output

Each finished iteration prints one `info` line. Once a search has run 3 seconds, it also prints
`info depth D currmove M currmovenumber N` for each root move, and a `score ... lowerbound` or
`upperbound` line when a root search fails outside its aspiration window and is searched again.

## `bench`

`bench [depth]` searches 14 built-in positions to a fixed depth (10 by default) and prints the node
count and nodes per second. The node count changes only when the search does, so it doubles as a
search signature for a commit.
