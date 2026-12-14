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
//!
//! Three safeguards keep a long run's data sound:
//!
//! - Every record carries its game number in the `extra` bytes (`ChessBoard::game_id`), so a
//!   trainer can hold out whole games for validation.
//! - `<out>/datagen.fingerprint` records the settings, the engine's net and a probe of its
//!   search. A resume (or a second machine writing into the directory) with different
//!   settings is refused instead of appending chunks from another recipe; see [`fingerprint`].
//! - No two games of a run start from the same opening (the same position after the random
//!   plies), see [`plan_openings`].

use lemonate::nnue::data::{ChessBoard, RECORD_SIZE};
use lemonate::{Board, Color, SearchEngine, SearchLimits, is_mate_score};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Debug, Clone)]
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
    /// Accept a directory of chunks written before fingerprints existed, trusting that they
    /// came from these settings.
    adopt_existing: bool,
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
[--chunk 200] [--chunks FIRST..END] [--random-plies 8] [--resign-score 2000] [--resign-plies 4] [--hash 16] \
[--adopt-existing]";

/// Most threads, hash megabytes and random plies the flags accept; past these a typo is far
/// likelier than an intent.
const MAX_THREADS: usize = 1024;
const MAX_HASH_MB: usize = 1 << 20;
const MAX_RANDOM_PLIES: u32 = 64;

fn parse_args() -> Result<Config, String> {
    parse_from(&std::env::args().skip(1).collect::<Vec<String>>())
}

fn parse_from(args: &[String]) -> Result<Config, String> {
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
        adopt_existing: false,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        if flag == "--adopt-existing" {
            cfg.adopt_existing = true;
            continue;
        }
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        if value.starts_with("--") {
            return Err(format!("{flag} needs a value, got the flag {value}"));
        }
        let num = || {
            value
                .parse::<u64>()
                .map_err(|_| format!("{flag}: not a number: {value}"))
        };
        let small = |max: u64| {
            let n = num()?;
            if n > max {
                return Err(format!("{flag}: {value} is more than {max}"));
            }
            Ok(n)
        };
        match flag.as_str() {
            "--out" => cfg.out = PathBuf::from(value),
            "--games" => cfg.games = num()?,
            "--threads" => cfg.threads = small(MAX_THREADS as u64)? as usize,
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
            "--random-plies" => cfg.random_plies = small(u64::from(MAX_RANDOM_PLIES))? as u32,
            "--resign-score" => cfg.resign_score = small(i32::MAX as u64)? as i32,
            "--resign-plies" => cfg.resign_plies = small(u64::from(u16::MAX))? as u32,
            "--hash" => cfg.hash_mb = small(MAX_HASH_MB as u64)? as usize,
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    cfg.validate()?;
    Ok(cfg)
}

impl Config {
    /// Relations between the settings that no single flag can check.
    fn validate(&self) -> Result<(), String> {
        if self.out.as_os_str().is_empty() || self.games == 0 {
            return Err("--out and --games are required (and --games above 0)".into());
        }
        for (name, v) in [
            ("--threads", self.threads as u64),
            ("--chunk", self.chunk),
            ("--nodes", self.nodes),
            ("--resign-plies", u64::from(self.resign_plies)),
            ("--resign-score", self.resign_score as u64),
            ("--hash", self.hash_mb as u64),
        ] {
            if v == 0 {
                return Err(format!("{name} must be above 0"));
            }
        }
        match self.soft_nodes {
            Some(0) => return Err("--soft-nodes must be above 0".into()),
            Some(soft) if soft > self.nodes => {
                return Err(format!(
                    "--soft-nodes {soft} is more than --nodes {}, the hard cap",
                    self.nodes
                ));
            }
            _ => {}
        }
        if self.random_plies == 0 && self.games > 1 {
            return Err(format!(
                "--random-plies 0 starts all {} games from the one start position, so they would repeat each other",
                self.games
            ));
        }
        if let Some((first, end)) = self.chunk_range {
            if first >= end {
                return Err(format!("--chunks {first}..{end} is empty"));
            }
            let all = self.games.div_ceil(self.chunk);
            if first >= all {
                return Err(format!(
                    "--chunks {first}..{end} starts past the last chunk ({all} chunks of {} games hold {} games)",
                    self.chunk, self.games
                ));
            }
        }
        Ok(())
    }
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
    /// The game began from an opening another game of the run also began from.
    repeated_opening: bool,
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

/// The generator of game number `game`: seeded from `--seed` and the game number only.
fn game_rng(cfg: &Config, game: u64) -> Rng {
    Rng::new(cfg.seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ game)
}

/// Random openings drawn for one game before it takes a repeat, see [`OpeningPlan`].
const MAX_OPENING_DRAWS: usize = 1000;
/// [`OpeningPlan::skips`] value of a game that found no opening of its own.
const NO_OPENING: u16 = u16::MAX;

/// Which random opening each game uses, so that no two games of a run begin from the same
/// position.
///
/// A game draws openings from its own generator (see [`game_rng`]). Game `g` takes the first
/// draw whose position no earlier game took; `skips[g]` is how many draws came before it (draws
/// that ended the game early or repeated an opening). The plan is made once, up front and
/// in game order, from nothing but the seed and the settings, so every thread count, resume and
/// `--chunks` range sees the same openings. A game whose first draw is new, which is nearly all
/// of them, plays what it always played: the plan changes the data only where an opening
/// repeated.
///
/// If the search rejects the planned opening (it scores beyond `MAX_OPENING_SCORE`), the game
/// draws on and takes the next position that no game in the plan holds. Two games that both
/// do that could still meet; they are the rare case of a rare case. A game that cannot find a
/// free opening in [`MAX_OPENING_DRAWS`] draws (a few `--random-plies` allow few openings)
/// plays a repeat and is counted in the run summary.
struct OpeningPlan {
    skips: Vec<u16>,
    /// Positions of every planned opening.
    held: HashSet<u64>,
}

/// Plans the openings of games `0..games`.
fn plan_openings(cfg: &Config, games: u64) -> OpeningPlan {
    let mut held = HashSet::new();
    let mut skips = Vec::with_capacity(games as usize);
    for game in 0..games {
        let mut rng = game_rng(cfg, game);
        let mut skip = NO_OPENING;
        for i in 0..MAX_OPENING_DRAWS {
            if let Some(b) = random_opening(&mut rng, cfg.random_plies)
                && held.insert(b.position_hash())
            {
                skip = i as u16;
                break;
            }
        }
        skips.push(skip);
    }
    OpeningPlan { skips, held }
}

/// The opening of `game`, as planned, and whether it repeats another game's.
fn pick_opening(
    cfg: &Config,
    plan: &OpeningPlan,
    engine: &mut SearchEngine,
    game: u64,
    rng: &mut Rng,
) -> (Board, bool) {
    let skip = plan.skips[game as usize];
    for draw in 0usize.. {
        let Some(b) = random_opening(rng, cfg.random_plies) else {
            continue;
        };
        let taken = plan.held.contains(&b.position_hash());
        let at = usize::from(skip);
        let (accept, repeated) = if skip == NO_OPENING {
            // No free opening was found when planning: the first one that is a position at all.
            (true, true)
        } else if draw < at {
            // Earlier draws are the ones the plan skipped.
            (false, false)
        } else if draw == at {
            (true, false)
        } else {
            // After a rejection: a free opening, or a repeat once the draws run out.
            (!taken || draw >= MAX_OPENING_DRAWS, taken)
        };
        if accept && engine.search(&b, cfg.limits()).score.abs() <= MAX_OPENING_SCORE {
            return (b, repeated);
        }
    }
    unreachable!("the draw loop only ends by returning")
}

/// Plays game number `game` and appends its kept positions to `out`.
fn play_game(
    cfg: &Config,
    plan: &OpeningPlan,
    engine: &mut SearchEngine,
    game: u64,
    out: &mut Vec<u8>,
) -> GameStats {
    let mut rng = game_rng(cfg, game);
    let mut stats = GameStats::default();
    engine.new_game();
    let (mut board, repeated) = pick_opening(cfg, plan, engine, game, &mut rng);
    stats.repeated_opening = repeated;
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
            let mut cb = ChessBoard::from_board(&board, clamped, 0);
            cb.set_game_id(game);
            kept.push((cb, board.side_to_move()));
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

fn fatal(msg: impl std::fmt::Display) -> ! {
    eprintln!("datagen: {msg}");
    std::process::exit(1);
}

/// Name of the settings record in the output directory.
const FINGERPRINT_FILE: &str = "datagen.fingerprint";
/// Bumped when a change to the generator alters its output for the same settings.
const FORMAT: &str = "datagen-3";

/// FNV-1a 64, to fold values into one short number.
fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    if h == 0 {
        h = 0xcbf2_9ce4_8422_2325;
    }
    bytes
        .iter()
        .fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// A hash of what this build's search does: a short fixed-node search of a few positions, folded
/// over best move, score, depth and node count. Two builds that search differently (a search
/// change, a different net) differ here, which a commit id could not tell for a build from a
/// dirty tree, and which needs no build script.
fn engine_probe() -> u64 {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R b KQkq - 0 1",
        "4k3/8/8/3p4/3P4/8/8/4K1R1 w - - 0 1",
    ];
    let mut engine = SearchEngine::with_hash_size(1);
    let mut h = 0;
    for fen in fens {
        engine.new_game();
        let board = Board::from_fen(fen).expect("probe position");
        let r = engine.search(&board, SearchLimits::infinite().with_nodes(3000));
        h = fnv(h, format!("{:?}", r.best_move).as_bytes());
        h = fnv(h, &r.score.to_le_bytes());
        h = fnv(h, &r.depth.to_le_bytes());
        h = fnv(h, &r.stats.total_nodes().to_le_bytes());
    }
    h
}

/// The settings that decide what a chunk holds, as `key=value` lines. `--threads` and the chunk
/// range do not change it; `--games` only changes the last chunk (see [`check_fingerprint`]).
fn fingerprint(cfg: &Config) -> Vec<(&'static str, String)> {
    vec![
        ("format", FORMAT.into()),
        ("engine", format!("lemonate {}", env!("CARGO_PKG_VERSION"))),
        (
            "net",
            format!("{:016x}", lemonate::nnue::embedded_net_hash()),
        ),
        ("search_probe", format!("{:016x}", engine_probe())),
        ("nodes", cfg.nodes.to_string()),
        (
            "soft_nodes",
            cfg.soft_nodes.map_or("none".into(), |n| n.to_string()),
        ),
        ("seed", cfg.seed.to_string()),
        ("chunk", cfg.chunk.to_string()),
        ("random_plies", cfg.random_plies.to_string()),
        ("resign_score", cfg.resign_score.to_string()),
        ("resign_plies", cfg.resign_plies.to_string()),
        ("hash_mb", cfg.hash_mb.to_string()),
        (
            "adjudication",
            format!(
                "draw {DRAW_SCORE} x{DRAW_PLIES} from ply {DRAW_FROM_PLY}, max {MAX_PLIES}, opening {MAX_OPENING_SCORE}"
            ),
        ),
        ("games", cfg.games.to_string()),
    ]
}

fn render_fingerprint(fp: &[(&str, String)]) -> String {
    fp.iter().map(|(k, v)| format!("{k}={v}\n")).collect()
}

fn parse_fingerprint(text: &str) -> HashMap<&str, &str> {
    text.lines().filter_map(|l| l.split_once('=')).collect()
}

/// Compares the settings of this run with those recorded in the directory; `Err` names every
/// difference. `--games` may differ when it leaves every chunk of the shorter run whole, i.e. the
/// smaller of the two game counts ends on a chunk boundary: then the run is extended (or the
/// output of a longer one trimmed) without any chunk changing.
fn check_fingerprint(now: &[(&str, String)], recorded: &str, chunk: u64) -> Result<(), String> {
    let old = parse_fingerprint(recorded);
    let mut diffs = Vec::new();
    for (k, v) in now {
        match old.get(k) {
            None => diffs.push(format!("{k}: not recorded (now {v})")),
            Some(o) if *k == "games" => {
                let (o_games, n_games) = (o.parse::<u64>().unwrap_or(0), v.parse().unwrap_or(0));
                if o_games != n_games && o_games.min(n_games) % chunk != 0 {
                    diffs.push(format!(
                        "games: {o} recorded, now {v}, and the smaller one does not end on a chunk boundary of {chunk}, so the last chunk would change"
                    ));
                }
            }
            Some(o) if o != v => diffs.push(format!("{k}: recorded {o}, now {v}")),
            Some(_) => {}
        }
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(diffs.join("\n  "))
    }
}

/// Chunk files already in `dir` (`chunk-*.bin`), as paths.
fn existing_chunks(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut v: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension().is_some_and(|x| x == "bin")
                && p.file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("chunk-"))
        })
        .collect();
    v.sort();
    v
}

/// Makes sure `dir` holds nothing made with other settings, and records these settings there.
/// Also refuses a chunk file that is not a whole number of records (a truncated copy), which a
/// resume would otherwise keep and a trainer fail on much later.
fn prepare_output(cfg: &Config) -> Result<(), String> {
    let dir = &cfg.out;
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let now = fingerprint(cfg);
    let path = dir.join(FINGERPRINT_FILE);
    let chunks = existing_chunks(dir);
    for c in &chunks {
        let len = fs::metadata(c)
            .map_err(|e| format!("{}: {e}", c.display()))?
            .len();
        if len % RECORD_SIZE as u64 != 0 {
            return Err(format!(
                "{} is {len} bytes, not a whole number of {RECORD_SIZE}-byte records (truncated copy?); delete it to regenerate that chunk",
                c.display()
            ));
        }
    }
    match fs::read_to_string(&path) {
        Ok(recorded) => check_fingerprint(&now, &recorded, cfg.chunk).map_err(|diffs| {
            format!(
                "{} holds output made with other settings, so adding to it would mix recipes:\n  {diffs}\nuse another --out, or delete the directory to start over",
                dir.display()
            )
        })?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if !chunks.is_empty() && !cfg.adopt_existing {
                return Err(format!(
                    "{} has {} chunk files but no {FINGERPRINT_FILE}, so their settings are unknown; pass --adopt-existing to trust that they came from these settings",
                    dir.display(),
                    chunks.len()
                ));
            }
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    }
    // Written (again) with this run's game count, so a later resume compares against the latest.
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, render_fingerprint(&now))
        .and_then(|()| fs::rename(&tmp, &path))
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = prepare_output(&cfg) {
        fatal(e);
    }
    let all_chunks = cfg.games.div_ceil(cfg.chunk);
    let (first_chunk, chunks) = match cfg.chunk_range {
        Some((a, b)) => (a, b.min(all_chunks)),
        None => (0, all_chunks),
    };
    // Games the plan has to cover: everything up to the end of this run's last chunk.
    let plan_games = chunks.saturating_mul(cfg.chunk).min(cfg.games);
    eprintln!("datagen: planning the openings of {plan_games} games");
    let plan = plan_openings(&cfg, plan_games);
    let without = plan.skips.iter().filter(|&&k| k == NO_OPENING).count();
    if without > 0 {
        eprintln!(
            "warning: {without} of {plan_games} games found no opening of their own in {MAX_OPENING_DRAWS} draws; --random-plies {} allows too few distinct openings for this many games",
            cfg.random_plies
        );
    }
    let next = AtomicU64::new(first_chunk);
    let done_chunks = AtomicUsize::new(0);
    let positions = AtomicU64::new(0);
    let games_played = AtomicU64::new(0);
    let plies = AtomicU64::new(0);
    let searches = AtomicU64::new(0);
    let depth_sum = AtomicU64::new(0);
    let node_sum = AtomicU64::new(0);
    let repeats = AtomicU64::new(0);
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
                    let last = first.saturating_add(cfg.chunk).min(cfg.games);
                    for game in first..last {
                        let st = play_game(&cfg, &plan, &mut engine, game, &mut buf);
                        repeats.fetch_add(u64::from(st.repeated_opening), Ordering::Relaxed);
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
                    let write = || -> std::io::Result<()> {
                        let mut f = fs::File::create(&tmp)?;
                        f.write_all(&buf)?;
                        f.sync_all()?;
                        fs::rename(&tmp, &path)
                    };
                    if let Err(e) = write() {
                        fatal(format!("cannot write {}: {e}", path.display()));
                    }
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
    let repeated = repeats.load(Ordering::Relaxed);
    if repeated > 0 {
        eprintln!("warning: {repeated} games began from an opening another game also used");
    }
    eprintln!(
        "searches: {} (mean completed depth {:.2}, mean nodes {:.0})",
        searches.load(Ordering::Relaxed),
        depth_sum.load(Ordering::Relaxed) as f64 / n,
        node_sum.load(Ordering::Relaxed) as f64 / n
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn parse(extra: &[&str]) -> Result<Config, String> {
        let mut a = vec!["--out", "o", "--games", "10"];
        a.extend_from_slice(extra);
        parse_from(&args(&a))
    }

    fn test_cfg(seed: u64, plies: u32) -> Config {
        let mut cfg = parse(&["--seed", &seed.to_string()]).unwrap();
        cfg.random_plies = plies;
        cfg
    }

    #[test]
    fn flags_are_validated() {
        parse(&[]).unwrap();
        for (flags, want) in [
            (&["--nodes", "0"][..], "--nodes must be above 0"),
            (&["--nodes", "x"], "not a number"),
            (&["--nodes", "-5"], "not a number"),
            (&["--threads", "0"], "--threads must be above 0"),
            (&["--threads", "5000"], "more than 1024"),
            (&["--chunk", "0"], "--chunk must be above 0"),
            (&["--hash", "0"], "--hash must be above 0"),
            (&["--hash", "99999999"], "more than"),
            (&["--resign-plies", "0"], "--resign-plies must be above 0"),
            (&["--resign-score", "0"], "--resign-score must be above 0"),
            (&["--soft-nodes", "0"], "--soft-nodes must be above 0"),
            (&["--soft-nodes", "6000"], "more than --nodes 5000"),
            // 2^32 + 1 used to wrap to 1 in an `as u32` cast.
            (&["--random-plies", "4294967297"], "more than 64"),
            (&["--random-plies", "0"], "would repeat each other"),
            (&["--chunks", "3..3"], "is empty"),
            (&["--chunks", "5..2"], "is empty"),
            (&["--chunks", "1..x"], "bad number x"),
            (&["--chunks", "7"], "takes FIRST..END"),
            (&["--chunks", "1..2"], "starts past the last chunk"),
            (&["--seed"], "--seed needs a value"),
            (&["--out", "--games"], "needs a value, got the flag --games"),
            (&["--bogus", "1"], "unknown flag --bogus"),
        ] {
            let mut a = vec!["--out", "o", "--games", "10", "--chunk", "10"];
            a.extend_from_slice(flags);
            let e = parse_from(&args(&a)).unwrap_err();
            assert!(e.contains(want), "{flags:?}: {e}");
        }
        assert!(
            parse_from(&args(&["--games", "5"]))
                .unwrap_err()
                .contains("--out and --games")
        );
        assert!(
            parse_from(&args(&["--out", "o"]))
                .unwrap_err()
                .contains("--out and --games")
        );
        // Edges that stay valid: a single game with no random plies, a huge resign score (switches
        // resigning off), soft = hard.
        parse_from(&args(&[
            "--out",
            "o",
            "--games",
            "1",
            "--random-plies",
            "0",
        ]))
        .unwrap();
        parse(&["--resign-score", "100000", "--soft-nodes", "5000"]).unwrap();
        parse(&["--chunks", "0..1"]).unwrap();
    }

    /// The plan gives every game its own opening, whatever the seed, and a game whose first
    /// draw was already new keeps that draw.
    #[test]
    fn no_two_games_share_an_opening() {
        // 2 plies allow only a few hundred positions, so 300 games must collide a lot without a plan.
        for seed in [1, 2, 3] {
            let cfg = test_cfg(seed, 4);
            let plan = plan_openings(&cfg, 300);
            assert_eq!(plan.skips.iter().filter(|&&s| s == NO_OPENING).count(), 0);
            let mut seen = HashSet::new();
            for game in 0..300 {
                let mut rng = game_rng(&cfg, game);
                let mut b = None;
                for _ in 0..=plan.skips[game as usize] {
                    b = random_opening(&mut rng, cfg.random_plies);
                }
                let hash = b.expect("the planned draw is an opening").position_hash();
                assert!(
                    seen.insert(hash),
                    "seed {seed}: game {game} repeats an opening"
                );
            }
        }
        // 8 plies: the plan changes (almost) nothing, so existing data keeps its openings.
        let cfg = test_cfg(1, 8);
        let plan = plan_openings(&cfg, 2000);
        let moved = plan.skips.iter().filter(|&&s| s != 0).count();
        assert!(
            moved < 40,
            "{moved} of 2000 games moved off their first draw"
        );
    }

    #[test]
    fn plan_is_independent_of_how_much_of_the_run_it_covers() {
        let cfg = test_cfg(9, 4);
        let long = plan_openings(&cfg, 400);
        let short = plan_openings(&cfg, 150);
        assert_eq!(long.skips[..150], short.skips[..]);
    }

    /// With fewer openings than games, the surplus games are counted instead of looping forever.
    #[test]
    fn too_few_openings_are_reported() {
        // 1 random ply: at most 20 openings.
        let mut cfg = test_cfg(1, 1);
        cfg.games = 100;
        let plan = plan_openings(&cfg, 100);
        let unique = plan.skips.iter().filter(|&&s| s != NO_OPENING).count();
        assert_eq!(unique, plan.held.len());
        assert!(unique <= 20, "{unique}");
        assert_eq!(plan.skips.len() - unique, 100 - unique);
        assert!(unique < 100);
    }

    #[test]
    fn fingerprint_catches_every_setting_that_changes_the_data() {
        let base = test_cfg(1, 8);
        let recorded = render_fingerprint(&fingerprint(&base));
        let ok = |cfg: &Config| check_fingerprint(&fingerprint(cfg), &recorded, cfg.chunk);
        ok(&base).unwrap();
        type Tweak<'a> = (&'a str, &'a dyn Fn(&mut Config));
        let tweaks: [Tweak; 9] = [
            ("nodes", &|c| c.nodes += 1),
            ("soft_nodes", &|c| c.soft_nodes = Some(100)),
            ("seed", &|c| c.seed += 1),
            ("chunk", &|c| c.chunk += 1),
            ("random_plies", &|c| c.random_plies += 1),
            ("resign_score", &|c| c.resign_score += 1),
            ("resign_plies", &|c| c.resign_plies += 1),
            ("hash_mb", &|c| c.hash_mb += 1),
            ("games", &|c| c.games += 1),
        ];
        for (name, tweak) in tweaks {
            let mut cfg = test_cfg(1, 8);
            tweak(&mut cfg);
            let e = ok(&cfg).unwrap_err();
            assert!(e.contains(&format!("{name}:")), "{name}: {e}");
        }
        // Threads and the chunk range do not change the data.
        let mut cfg = test_cfg(1, 8);
        cfg.threads = 9;
        cfg.chunk_range = Some((0, 1));
        cfg.adopt_existing = true;
        ok(&cfg).unwrap();
        // A different net or search shows up too: edit the recorded values.
        for key in ["net", "search_probe", "engine", "format"] {
            let edited: String = recorded
                .lines()
                .map(|l| {
                    if l.starts_with(key) {
                        format!("{key}=other\n")
                    } else {
                        format!("{l}\n")
                    }
                })
                .collect();
            let e = check_fingerprint(&fingerprint(&base), &edited, base.chunk).unwrap_err();
            assert!(e.contains(&format!("{key}: recorded other")), "{e}");
        }
        // Several differences are all named.
        let mut cfg = test_cfg(2, 8);
        cfg.nodes = 77;
        let e = ok(&cfg).unwrap_err();
        assert!(e.contains("nodes:") && e.contains("seed:"), "{e}");
        // A missing key (an older file) is a difference, not a pass.
        let e = check_fingerprint(&fingerprint(&base), "seed=1\n", 200).unwrap_err();
        assert!(e.contains("nodes: not recorded"), "{e}");
        assert!(!e.contains("seed:"), "{e}");
    }

    /// `--games` may grow or shrink when the smaller count ends on a chunk boundary.
    #[test]
    fn games_may_change_on_a_chunk_boundary() {
        let mut cfg = test_cfg(1, 8);
        cfg.chunk = 10;
        cfg.games = 100;
        let recorded = render_fingerprint(&fingerprint(&cfg));
        let with = |games: u64| {
            let mut c = test_cfg(1, 8);
            c.chunk = 10;
            c.games = games;
            check_fingerprint(&fingerprint(&c), &recorded, 10)
        };
        with(100).unwrap();
        with(200).unwrap(); // extended
        with(50).unwrap(); // trimmed on a boundary
        assert!(with(55).unwrap_err().contains("chunk boundary"));
        // Recorded 105 (partial last chunk): extending would change chunk 10.
        cfg.games = 105;
        let recorded = render_fingerprint(&fingerprint(&cfg));
        let mut c = cfg;
        c.games = 200;
        let e = check_fingerprint(&fingerprint(&c), &recorded, 10).unwrap_err();
        assert!(e.contains("games: 105 recorded, now 200"), "{e}");
        assert!(e.contains("chunk boundary"), "{e}");
    }
}
