# Relay: playing a chess.com bot by hand

`relay` lets Lemonate play a chess.com computer bot (Play → Play Bots) **with moves copied by
hand**. You type the bot's move, Lemonate thinks, and the relay prints the move for you to make
on chess.com.

**Relay by hand only.** chess.com's Fair Play Policy does not cover games against their bots,
but their User Agreement forbids scripts and automation that touch the site. So the relay never
contacts chess.com: no browser control, no screen reading, no network calls. A person reads every
move off one screen and plays it on the other. Do not add anything that changes that.

## Running it

From the repository root:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/relay                    # 2 s per move; --movetime 5000 for 5 s
```

It asks for Lemonate's colour (`w`/`b`; this is the colour you pick on chess.com) and the bot's
name (e.g. `Martin`), then starts the game:

- At `Bot's move 1.` type the bot's move as chess.com shows it: `Nf3`, `exd5`, `O-O`, `e8=Q+`
  (check signs, a missing `x` and `0-0` are fine), or UCI such as `g1f3`. A typo or illegal move
  is refused and asked again. The game does not change.
- Lemonate's reply appears between `====` lines, e.g. `PLAY:   3... Nf6` followed by
  `knight g8 -> f6`. Make that move on chess.com.
- `undo` takes back the last move pair (the bot's move and Lemonate's reply), for when a move was
  mistyped or misclicked. `board` shows the position from Lemonate's side, `fen` prints the FEN,
  `moves` lists the game so far, and `help` lists the commands.
- `quit` ends the game and saves it. `quit 1-0`, `quit 0-1` or `quit 1/2-1/2` records a result
  decided off the board (resignation, time, a draw by agreement). Checkmate, stalemate,
  threefold repetition, the 50-move rule and insufficient material are detected, announced and
  saved without asking.

## Options and saved games

The PGN goes to `games/relay/` (gitignored), and its path is printed. Other options:
`--depth N` instead of a time per move, `--threads N`, `--hash MB`, `--color white|black` and
`--bot NAME` to skip the questions, `--out DIR`, and `--engine PATH`.
`./target/release/relay --check FILE.pgn` replays a saved game and checks that every move is legal.
`./target/release/relay --help` lists everything.

The code is in `src/bin/relay`; `tests/relay.rs` covers it.
