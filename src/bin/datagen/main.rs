//! Self-play training data for the NNUE.
//!
//! Plays games of the engine against itself at a fixed node budget and writes the quiet
//! positions with their search score and the game result, in bulletformat's 32-byte
//! `ChessBoard` layout (see `lemonate::nnue::data`).
//!
//! Work is cut into chunks of `--chunk` games. Chunk `k` holds games `k*chunk ..`, each seeded
//! from `--seed` and its game number only, and is written to `<out>/chunk-<k>.bin` through a
//! temporary file and a rename. So a run is deterministic for a given binary and settings
//! (whatever `--threads` is), and a stopped run resumes by starting it again: finished chunks
//! are skipped. `--chunks FIRST..END` limits a run to a range of chunk indices, so several
//! machines can share one seed's game space without overlap; their files merge by copying them
//! into one directory. Run it at low priority: `nice -n 19 ionice -c3 datagen ...`.

use lemonate::nnue::data::ChessBoard;
use lemonate::{Board, Color, SearchEngine, SearchLimits, is_mate_score};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

struct Config {
    out: PathBuf,
    games: u64,
    threads: usize,
    nodes: u64,
    /// Soft node budget: no new iteration starts past it, and `nodes` stays the hard cap.
    soft_nodes: Option<u64>,
    seed: u64,
    chunk: u64,
    /// Chunk indices this run produces, half-open (default: all of them).
    chunk_range: Option<(u64, u64)>,
    random_plies: u32,
    /// A side resigns after `resign_plies` plies in a row scored at or beyond `resign_score`.
    resign_score: i32,
    resign_plies: u32,
    hash_mb: usize,
}

impl Config {
    /// The limits of one search: a hard node cap, plus the soft budget when `--soft-nodes` is set.
    fn limits(&self) -> SearchLimits {
        let limits = SearchLimits::infinite().with_nodes(self.nodes);
        match self.soft_nodes {
            Some(soft) => limits.with_soft_nodes(soft),
            None => limits,
        }
    }
}

const USAGE: &str = "usage: datagen --out DIR --games N [--threads 4] [--nodes 5000] [--soft-nodes N] [--seed 1] \
[--chunk 200] [--chunks FIRST..END] [--random-plies 8] [--resign-score 2000] [--resign-plies 4] [--hash 16]";

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        out: PathBuf::new(),
        games: 0,
        threads: 4,
        nodes: 5000,
        soft_nodes: None,
        seed: 1,
        chunk: 200,
        chunk_range: None,
        random_plies: 8,
        resign_score: RESIGN_SCORE,
        resign_plies: RESIGN_PLIES,
        hash_mb: 16,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let num = || {
            value
                .parse::<u64>()
                .map_err(|_| format!("{flag}: not a number: {value}"))
        };
        match flag.as_str() {
            "--out" => cfg.out = PathBuf::from(value),
            "--games" => cfg.games = num()?,
            "--threads" => cfg.threads = num()? as usize,
            "--nodes" => cfg.nodes = num()?,
            "--soft-nodes" => cfg.soft_nodes = Some(num()?),
            "--seed" => cfg.seed = num()?,
            "--chunk" => cfg.chunk = num()?,
            "--chunks" => {
                let (a, b) = value.split_once("..").ok_or("--chunks takes FIRST..END")?;
                let parse = |x: &str| {
                    x.parse::<u64>()
                        .map_err(|_| format!("--chunks: bad number {x}"))
                };
                cfg.chunk_range = Some((parse(a)?, parse(b)?));
            }
            "--random-plies" => cfg.random_plies = num()? as u32,
            "--resign-score" => {
                cfg.resign_score =
                    i32::try_from(num()?).map_err(|_| format!("{flag}: too large: {value}"))?
            }
            "--resign-plies" => cfg.resign_plies = num()? as u32,
            "--hash" => cfg.hash_mb = num()? as usize,
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    if cfg.out.as_os_str().is_empty()
        || cfg.games == 0
        || cfg.threads == 0
        || cfg.chunk == 0
        || cfg.resign_plies == 0
    {
        return Err(
            "--out and --games are required; --threads, --chunk and --resign-plies must be > 0"
                .into(),
        );
    }
    Ok(cfg)
}

/// splitmix64: a small, well-mixed generator, enough for picking opening moves.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut r = Rng(seed);
        r.next();
        r
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Adjudication defaults (`--resign-score`, `--resign-plies`): a side is lost after this many
/// plies in a row at or beyond the margin.
const RESIGN_SCORE: i32 = 2000;
const RESIGN_PLIES: u32 = 4;
/// A game is drawn after this ply once the score has stayed inside the margin this long.
const DRAW_FROM_PLY: u32 = 80;
const DRAW_SCORE: i32 = 10;
const DRAW_PLIES: u32 = 10;
const MAX_PLIES: u32 = 400;
/// Openings scored beyond this are thrown away (one side is already winning).
const MAX_OPENING_SCORE: i32 = 1000;

/// How a game ended, counted for the run summary.
#[derive(Clone, Copy, Default)]
enum End {
    #[default]
    Mate,
    Stalemate,
    /// Fifty moves, dead material or the ply cap.
    DrawRule,
    Repetition,
    Resign,
    DrawAdjudicated,
}

const END_NAMES: [&str; 6] = [
    "mate",
    "stalemate",
    "draw rule",
    "repetition",
    "resign",
    "draw adjudicated",
];

#[derive(Default)]
struct GameStats {
    positions: u64,
    plies: u64,
    end: End,
    /// Game searches, and the sum of their completed depths and of their nodes.
    searches: u64,
    depth_sum: u64,
    node_sum: u64,
}

/// Plays the opening: `plies` random legal moves. `None` if the game ended on the way.
fn random_opening(rng: &mut Rng, plies: u32) -> Option<Board> {
    let mut board = Board::starting_position();
    board.enable_history();
    for _ in 0..plies {
        let moves = board.generate_legal_moves();
        if moves.is_empty() {
            return None;
        }
        board.make_move(moves[rng.below(moves.len())]);
    }
    if board.generate_legal_moves().is_empty() {
        return None;
    }
    Some(board)
}

/// Plays game number `game` and appends its kept positions to `out`.
fn play_game(cfg: &Config, engine: &mut SearchEngine, game: u64, out: &mut Vec<u8>) -> GameStats {
    let mut rng = Rng::new(cfg.seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ game);
    let mut stats = GameStats::default();
    engine.new_game();
    let mut board = loop {
        if let Some(b) = random_opening(&mut rng, cfg.random_plies) {
            let first = engine.search(&b, cfg.limits());
            if first.score.abs() <= MAX_OPENING_SCORE {
                break b;
            }
        }
    };
    engine.new_game();

    // (position, side to move, stm score) for the kept positions; the result comes at the end.
    let mut kept: Vec<(ChessBoard, Color)> = Vec::new();
    let mut seen: Vec<u64> = vec![board.position_hash()];
    let mut white_wins_streak = 0u32;
    let mut black_wins_streak = 0u32;
    let mut draw_streak = 0u32;
    let mut ply = 0u32;
    // White-relative result: 2 win, 1 draw, 0 loss.
    let white_result: u8 = loop {
        let moves = board.generate_legal_moves();
        if moves.is_empty() {
            if board.is_in_check() {
                stats.end = End::Mate;
                break if board.side_to_move() == Color::White {
                    0
                } else {
                    2
                };
            }
            stats.end = End::Stalemate;
            break 1;
        }
        if board.is_draw_by_fifty_moves() || board.is_insufficient_material() || ply >= MAX_PLIES {
            stats.end = End::DrawRule;
            break 1;
        }
        let result = engine.search(&board, cfg.limits());
        stats.searches += 1;
        stats.depth_sum += u64::from(result.depth);
        stats.node_sum += result.stats.total_nodes();
        let Some(best) = result.best_move else {
            stats.end = End::DrawRule;
            break 1;
        };
        let score = result.score;
        let white_score = if board.side_to_move() == Color::White {
            score
        } else {
            -score
        };

        if !board.is_in_check() && !best.is_tactical() && !is_mate_score(score) {
            let clamped = score.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16;
            kept.push((
                ChessBoard::from_board(&board, clamped, 0),
                board.side_to_move(),
            ));
        }

        // Adjudication on the search score.
        white_wins_streak = if white_score >= cfg.resign_score {
            white_wins_streak + 1
        } else {
            0
        };
        black_wins_streak = if white_score <= -cfg.resign_score {
            black_wins_streak + 1
        } else {
            0
        };
        draw_streak = if score.abs() <= DRAW_SCORE {
            draw_streak + 1
        } else {
            0
        };
        if white_wins_streak >= cfg.resign_plies {
            stats.end = End::Resign;
            break 2;
        }
        if black_wins_streak >= cfg.resign_plies {
            stats.end = End::Resign;
            break 0;
        }
        if ply >= DRAW_FROM_PLY && draw_streak >= DRAW_PLIES {
            stats.end = End::DrawAdjudicated;
            break 1;
        }

        board.make_move(best);
        ply += 1;
        let hash = board.position_hash();
        if board.halfmove_clock() == 0 {
            seen.clear();
        }
        // Threefold repetition.
        if seen.iter().filter(|&&h| h == hash).count() >= 2 {
            stats.end = End::Repetition;
            break 1;
        }
        seen.push(hash);
    };

    for (mut cb, stm) in kept {
        cb.result = if stm == Color::White {
            white_result
        } else {
            2 - white_result
        };
        out.extend_from_slice(&cb.to_bytes());
        stats.positions += 1;
    }
    stats.plies = u64::from(ply);
    stats
}

fn chunk_path(dir: &Path, k: u64) -> PathBuf {
    dir.join(format!("chunk-{k:06}.bin"))
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
    };
    fs::create_dir_all(&cfg.out).expect("create output directory");
    let all_chunks = cfg.games.div_ceil(cfg.chunk);
    let (first_chunk, chunks) = match cfg.chunk_range {
        Some((a, b)) => (a, b.min(all_chunks)),
        None => (0, all_chunks),
    };
    let next = AtomicU64::new(first_chunk);
    let done_chunks = AtomicUsize::new(0);
    let positions = AtomicU64::new(0);
    let games_played = AtomicU64::new(0);
    let plies = AtomicU64::new(0);
    let searches = AtomicU64::new(0);
    let depth_sum = AtomicU64::new(0);
    let node_sum = AtomicU64::new(0);
    let ends: [AtomicU64; 6] = Default::default();
    let end_plies: [AtomicU64; 6] = Default::default();
    let start = Instant::now();
    eprintln!(
        "datagen: chunks {first_chunk}..{chunks} of {all_chunks} ({} games, {} per chunk), {} nodes{}, {} threads, seed {}, into {}",
        cfg.games,
        cfg.chunk,
        cfg.nodes,
        cfg.soft_nodes
            .map_or(String::new(), |n| format!(" (soft {n})")),
        cfg.threads,
        cfg.seed,
        cfg.out.display()
    );

    std::thread::scope(|s| {
        for _ in 0..cfg.threads {
            s.spawn(|| {
                let mut engine = SearchEngine::with_hash_size(cfg.hash_mb);
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= chunks {
                        break;
                    }
                    let path = chunk_path(&cfg.out, k);
                    if path.exists() {
                        continue;
                    }
                    let mut buf = Vec::new();
                    let first = k * cfg.chunk;
                    let last = (first + cfg.chunk).min(cfg.games);
                    for game in first..last {
                        let st = play_game(&cfg, &mut engine, game, &mut buf);
                        positions.fetch_add(st.positions, Ordering::Relaxed);
                        plies.fetch_add(st.plies, Ordering::Relaxed);
                        searches.fetch_add(st.searches, Ordering::Relaxed);
                        depth_sum.fetch_add(st.depth_sum, Ordering::Relaxed);
                        node_sum.fetch_add(st.node_sum, Ordering::Relaxed);
                        ends[st.end as usize].fetch_add(1, Ordering::Relaxed);
                        end_plies[st.end as usize].fetch_add(st.plies, Ordering::Relaxed);
                        games_played.fetch_add(1, Ordering::Relaxed);
                    }
                    let tmp = path.with_extension("tmp");
                    let mut f = fs::File::create(&tmp).expect("create chunk");
                    f.write_all(&buf).expect("write chunk");
                    f.sync_all().expect("sync chunk");
                    fs::rename(&tmp, &path).expect("rename chunk");
                    let d = done_chunks.fetch_add(1, Ordering::Relaxed) + 1;
                    let secs = start.elapsed().as_secs_f64();
                    let p = positions.load(Ordering::Relaxed);
                    eprintln!(
                        "chunk {k} written ({d} this run): {} games, {p} positions, {:.0} positions/hour",
                        games_played.load(Ordering::Relaxed),
                        p as f64 * 3600.0 / secs.max(1e-9)
                    );
                }
            });
        }
    });
    let secs = start.elapsed().as_secs_f64();
    let p = positions.load(Ordering::Relaxed);
    let g = games_played.load(Ordering::Relaxed);
    eprintln!(
        "done: {g} games ({:.0} plies each), {p} positions in {secs:.0} s ({:.0} positions/hour)",
        plies.load(Ordering::Relaxed) as f64 / g.max(1) as f64,
        p as f64 * 3600.0 / secs.max(1e-9)
    );
    let ends: Vec<String> = END_NAMES
        .iter()
        .zip(ends.iter().zip(&end_plies))
        .map(|(n, (c, p))| {
            let (c, p) = (c.load(Ordering::Relaxed), p.load(Ordering::Relaxed));
            format!("{n} {c} ({:.0} plies each)", p as f64 / c.max(1) as f64)
        })
        .collect();
    eprintln!("endings: {}", ends.join(", "));
    let n = searches.load(Ordering::Relaxed).max(1) as f64;
    eprintln!(
        "searches: {} (mean completed depth {:.2}, mean nodes {:.0})",
        searches.load(Ordering::Relaxed),
        depth_sum.load(Ordering::Relaxed) as f64 / n,
        node_sum.load(Ordering::Relaxed) as f64 / n
    );
}
