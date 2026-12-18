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
| `NodeFraction` | check | true | Time management: scale the soft limit by the share of root nodes spent on the best move (high share stops sooner, low share spends more); `false` keeps only the best-move-stability and score-drop scaling. Game-clock searches only |
| `Clear Hash` | button | | Empties the transposition table |
| `OwnBook` | check | false | Answer timed `go` commands from the book while it has a legal move; analysis (`infinite`, `depth`, `nodes`, `mate`, `searchmoves`) always searches |
| `BookFile` | string | empty | Path to a Polyglot `.bin` book; loading it reports an error if it is missing or empty |
| `MultiPV` | spin, 1-256 | 1 | Root moves to report per iteration, one `info ... multipv k` line each; 1 searches exactly as before |
| `Ponder` | check | false | Tells the engine the GUI may send `go ponder`; pondering works either way |

A build with `--features tune` also exposes the search constants in `src/search/params.rs` as spin
options, for SPSA tuning (`bench/spsa.py`). Normal builds keep them as constants.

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
