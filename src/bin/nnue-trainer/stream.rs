//! `--stream`: training on data that does not fit in memory.
//!
//! The in-memory mode holds every 32-byte record (1B positions are 32 GB). This mode holds one
//! shuffle buffer of `--shuffle-buffer` positions and reads the files again every epoch.
//!
//! 1. **Scan** (once, [`scan`]): reads every file in blocks, validates each record exactly as the
//!    in-memory loader does, and keeps only counts: positions, positions per output bucket, and
//!    the games (file, game id) in order of first appearance with their sizes (about 50 bytes
//!    per game, 150 positions per game). It also cuts every file into *chunks* of
//!    `--stream-chunk` records, the unit that is read and ordered.
//! 2. **Validation** ([`choose_val_games`], the same function the in-memory split calls): the
//!    held-out games are chosen from those counts with the same seeded RNG, so for a seed the
//!    validation set is the in-memory mode's, position for position and in the same order.
//!    [`Stream::extract_val`] reads them (one more pass; at most 400,000 positions, in memory).
//! 3. **Epochs** ([`Stream::epoch`]): the chunk order is shuffled with a seeded RNG, so files
//!    and chunks come in a new random order every epoch. The next chunks that fit in the buffer
//!    are read (in file order, for sequential reads), the held-out games are skipped, and the
//!    buffer is shuffled in place; its batches are trained on; then the buffer is refilled. A
//!    chunk is never split, so a block holds at most `--shuffle-buffer` positions, and every
//!    training position is in exactly one block per epoch.
//!
//! Positions mix within a block of about `--shuffle-buffer` positions drawn from random chunks
//! of all the files, not across blocks, so a smaller buffer shuffles less (a chunk is about
//! 450 games' worth of neighbouring positions at the default 65,536). The batch that ends a
//! block can be short.
//!
//! The whole thing depends only on the data, the seed and `--stream-chunk` / `--shuffle-buffer`
//! (the threads only split each batch, as in the in-memory mode), so a run repeats bit for bit.

use super::{Rng, board_key};
use lemonate::nnue::data::{ChessBoard, RECORD_SIZE};
use lemonate::nnue::{BUCKETS, bucket};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

/// Default `--shuffle-buffer`: 50M positions, 1.6 GB.
pub const DEFAULT_SHUFFLE_BUFFER: usize = 50_000_000;
/// Default `--stream-chunk`: 65,536 records, 2 MiB.
pub const DEFAULT_CHUNK: usize = 1 << 16;
/// Records the scan reads at a time.
const SCAN_BLOCK: usize = 1 << 16;

/// A run of `count` consecutive records of file `file`, from record `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub file: u32,
    pub start: u64,
    pub count: usize,
}

/// What the first pass learns about the data.
pub struct Scan {
    pub files: Vec<PathBuf>,
    /// Every chunk, in file order.
    pub units: Vec<Unit>,
    /// Positions in all (up to `--limit`).
    pub total: usize,
    pub buckets: [u64; BUCKETS],
    /// Positions whose board is a board of the `--val` file.
    pub overlap: usize,
    /// The games in order of first appearance: `(file, game id)` and the positions of each.
    pub keys: Vec<(u32, u32)>,
    pub sizes: Vec<usize>,
}

/// Reads all `files` once (stopping after the file in which `limit` positions are reached, and
/// counting only the first `limit`), checking every record as the in-memory loader does: a file
/// that is not a whole number of records and a record that is not a position are errors naming
/// the file. `val_keys` are the board keys of the `--val` file, to count the training boards
/// that are also in it.
pub fn scan(
    files: &[PathBuf],
    limit: usize,
    chunk: usize,
    val_keys: &HashSet<u64>,
) -> Result<Scan, String> {
    let mut out = Scan {
        files: files.to_vec(),
        units: Vec::new(),
        total: 0,
        buckets: [0; BUCKETS],
        overlap: 0,
        keys: Vec::new(),
        sizes: Vec::new(),
    };
    let mut index: HashMap<(u32, u32), usize> = HashMap::new();
    // Consecutive positions are mostly one game: look the game up only when it changes.
    let mut last: Option<((u32, u32), usize)> = None;
    let mut buf = vec![0u8; SCAN_BLOCK * RECORD_SIZE];
    for (fi, path) in files.iter().enumerate() {
        if out.total >= limit {
            break;
        }
        let name = path.display();
        let mut file = File::open(path).map_err(|e| format!("{name}: {e}"))?;
        let bytes = file.metadata().map_err(|e| format!("{name}: {e}"))?.len();
        if bytes % RECORD_SIZE as u64 != 0 {
            return Err(format!(
                "{name} is {bytes} bytes, not a whole number of {RECORD_SIZE}-byte records (truncated?)"
            ));
        }
        let records = (bytes / RECORD_SIZE as u64) as usize;
        // The records of this file that count: all of them, or what is left of the limit.
        let counted = records.min(limit - out.total);
        let mut done = 0;
        while done < records {
            let n = (records - done).min(SCAN_BLOCK);
            let block = &mut buf[..n * RECORD_SIZE];
            file.read_exact(block).map_err(|e| format!("{name}: {e}"))?;
            for (k, rec) in block.as_chunks::<RECORD_SIZE>().0.iter().enumerate() {
                let i = done + k;
                let cb = ChessBoard::from_bytes(rec);
                cb.validate()
                    .map_err(|e| format!("{name}: record {i}: {e}"))?;
                if i >= counted {
                    // Validated like the whole file, but past the limit.
                    continue;
                }
                out.buckets[bucket(cb.occ.count_ones())] += 1;
                if !val_keys.is_empty() && val_keys.contains(&board_key(&cb)) {
                    out.overlap += 1;
                }
                let key = (fi as u32, cb.game_id());
                let g = match last {
                    Some((k, g)) if k == key => g,
                    _ => {
                        let g = *index.entry(key).or_insert_with(|| {
                            out.keys.push(key);
                            out.sizes.push(0);
                            out.sizes.len() - 1
                        });
                        last = Some((key, g));
                        g
                    }
                };
                out.sizes[g] += 1;
            }
            done += n;
        }
        for start in (0..counted).step_by(chunk) {
            out.units.push(Unit {
                file: fi as u32,
                start: start as u64,
                count: chunk.min(counted - start),
            });
        }
        out.total += counted;
    }
    if out.total == 0 {
        return Err("the data holds no positions".into());
    }
    Ok(out)
}

impl Scan {
    /// The streaming source for training on all positions but those of `val_games`
    /// (`train_len` of them) with a buffer of `capacity` positions. Drops the game table.
    pub fn into_stream(
        self,
        val_games: HashSet<(u32, u32)>,
        train_len: usize,
        capacity: usize,
    ) -> Stream {
        let raw: usize = self.units.iter().map(|u| u.count).sum();
        Stream {
            units: self.units,
            reader: Reader {
                files: self.files,
                open: None,
                scratch: Vec::new(),
            },
            val_games,
            capacity,
            train_len,
            block: Vec::with_capacity(capacity.min(raw)),
            peak: 0,
            blocks: 0,
        }
    }
}

/// Reads chunks of records from the files, keeping the last file open.
struct Reader {
    files: Vec<PathBuf>,
    open: Option<(u32, File)>,
    /// The bytes of the chunk being read; at most one chunk.
    scratch: Vec<u8>,
}

impl Reader {
    /// Reads and validates `unit`, calling `each` for every record.
    fn read(&mut self, unit: &Unit, mut each: impl FnMut(&ChessBoard)) -> Result<(), String> {
        let path = &self.files[unit.file as usize];
        let name = path.display();
        if self.open.as_ref().is_none_or(|(f, _)| *f != unit.file) {
            let file = File::open(path).map_err(|e| format!("{name}: {e}"))?;
            self.open = Some((unit.file, file));
        }
        let (_, file) = self.open.as_mut().expect("the file was just opened");
        file.seek(SeekFrom::Start(unit.start * RECORD_SIZE as u64))
            .map_err(|e| format!("{name}: {e}"))?;
        self.scratch.resize(unit.count * RECORD_SIZE, 0);
        file.read_exact(&mut self.scratch).map_err(|e| {
            format!(
                "{name}: records {}..{}: {e} (did the file change since the scan?)",
                unit.start,
                unit.start + unit.count as u64
            )
        })?;
        for (k, rec) in self.scratch.as_chunks::<RECORD_SIZE>().0.iter().enumerate() {
            let cb = ChessBoard::from_bytes(rec);
            cb.validate()
                .map_err(|e| format!("{name}: record {}: {e}", unit.start + k as u64))?;
            each(&cb);
        }
        Ok(())
    }
}

/// Whether a record belongs to a held-out game, looking the game up only when it changes.
struct HeldOut<'a> {
    games: &'a HashSet<(u32, u32)>,
    file: u32,
    last: Option<((u32, u32), bool)>,
}

impl<'a> HeldOut<'a> {
    fn new(games: &'a HashSet<(u32, u32)>, file: u32) -> Self {
        HeldOut {
            games,
            file,
            last: None,
        }
    }

    fn holds(&mut self, cb: &ChessBoard) -> bool {
        if self.games.is_empty() {
            return false;
        }
        let key = (self.file, cb.game_id());
        match self.last {
            Some((k, held)) if k == key => held,
            _ => {
                let held = self.games.contains(&key);
                self.last = Some((key, held));
                held
            }
        }
    }
}

/// The training data of a streaming run: reads the files again every epoch through a shuffle
/// buffer of at most `capacity` positions.
pub struct Stream {
    units: Vec<Unit>,
    reader: Reader,
    /// The games held out for validation, as `(file, game id)`.
    val_games: HashSet<(u32, u32)>,
    capacity: usize,
    /// Positions one epoch visits.
    train_len: usize,
    /// The shuffle buffer. Allocated once, never grown past `capacity`.
    block: Vec<ChessBoard>,
    /// The most positions the buffer has held at once.
    peak: usize,
    /// Buffers filled by the last epoch.
    blocks: usize,
}

impl Stream {
    /// The positions of the held-out games, in file order (the order the in-memory split
    /// gives). One pass over the data; nothing when no game is held out.
    pub fn extract_val(&mut self) -> Result<Vec<ChessBoard>, String> {
        let mut val = Vec::new();
        if self.val_games.is_empty() {
            return Ok(val);
        }
        for unit in &self.units {
            let mut held = HeldOut::new(&self.val_games, unit.file);
            self.reader.read(unit, |cb| {
                if held.holds(cb) {
                    val.push(*cb);
                }
            })?;
        }
        Ok(val)
    }

    /// Calls `each` for every training position, in file order.
    pub fn each_training(&mut self, mut each: impl FnMut(&ChessBoard)) -> Result<(), String> {
        for unit in &self.units {
            let mut held = HeldOut::new(&self.val_games, unit.file);
            self.reader.read(unit, |cb| {
                if !held.holds(cb) {
                    each(cb);
                }
            })?;
        }
        Ok(())
    }

    /// One epoch: calls `batch_fn` with consecutive batches of at most `batch` positions that
    /// together hold every training position once, in an order that is a function of `rng` and
    /// the data alone. Errors name the file when the data changed since the scan.
    pub fn epoch(
        &mut self,
        rng: &mut Rng,
        batch: usize,
        batch_fn: &mut dyn FnMut(&[ChessBoard]),
    ) -> Result<(), String> {
        let mut order: Vec<usize> = (0..self.units.len()).collect();
        rng.shuffle(&mut order);
        let (mut next, mut seen) = (0, 0);
        self.blocks = 0;
        while next < order.len() {
            // The next chunks in the shuffled order that fit, by their record count (a chunk's
            // held-out games only make it smaller).
            let first = next;
            let mut raw = 0;
            while next < order.len() && raw + self.units[order[next]].count <= self.capacity {
                raw += self.units[order[next]].count;
                next += 1;
            }
            if next == first {
                return Err(format!(
                    "the shuffle buffer ({} positions) is smaller than a chunk ({} positions)",
                    self.capacity, self.units[order[first]].count
                ));
            }
            // Read them in file order; the shuffle below makes the order they arrive in moot.
            order[first..next].sort_unstable();
            self.block.clear();
            for &u in &order[first..next] {
                let unit = self.units[u];
                let mut held = HeldOut::new(&self.val_games, unit.file);
                let block = &mut self.block;
                self.reader.read(&unit, |cb| {
                    if !held.holds(cb) {
                        block.push(*cb);
                    }
                })?;
            }
            self.peak = self.peak.max(self.block.len());
            self.blocks += 1;
            seen += self.block.len();
            rng.shuffle(&mut self.block);
            for b in self.block.chunks(batch) {
                batch_fn(b);
            }
        }
        if seen != self.train_len {
            return Err(format!(
                "an epoch read {seen} training positions, the scan counted {}: the data changed since the scan",
                self.train_len
            ));
        }
        Ok(())
    }

    /// The buffer's size in positions (`--shuffle-buffer`).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Positions the buffer's allocation can hold; never more than `capacity`.
    pub fn allocated(&self) -> usize {
        self.block.capacity()
    }

    /// The most positions the buffer has held at once so far.
    pub fn peak(&self) -> usize {
        self.peak
    }

    /// Buffers the last epoch filled.
    pub fn blocks(&self) -> usize {
        self.blocks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Loaded, bin_files, choose_val_games, load_dirs, split_by_game};
    use lemonate::Board;
    use std::path::Path;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nnue-trainer-stream-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// `games` games of 20 + game % 7 positions, in `files` files (a game stays in one file);
    /// with `ids` each record holds its game id, and (id, score = ply) names a position.
    /// Returns the directory and every record in file order.
    fn dataset(name: &str, games: u32, files: u32, ids: bool) -> (PathBuf, Vec<ChessBoard>) {
        let dir = scratch(name);
        let board =
            Board::from_fen("r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R b KQkq - 0 1")
                .unwrap();
        let mut all = Vec::new();
        for f in 0..files {
            let mut bytes = Vec::new();
            for g in games * f / files..games * (f + 1) / files {
                for ply in 0..20 + g % 7 {
                    let mut cb = ChessBoard::from_board(&board, ply as i16, 1);
                    if ids {
                        cb.set_game_id(u64::from(g));
                    }
                    bytes.extend_from_slice(&cb.to_bytes());
                    all.push(cb);
                }
            }
            std::fs::write(dir.join(format!("{f:02}.bin")), bytes).unwrap();
        }
        (dir, all)
    }

    struct Prepared {
        stream: Stream,
        val: Vec<ChessBoard>,
        rng: Rng,
        taken: usize,
        games: usize,
        total: usize,
    }

    /// The streaming trainer's start-up, as `stream_main` does it, on the `.bin` files of `dir`.
    fn prepare(
        dir: &Path,
        limit: usize,
        chunk: usize,
        capacity: usize,
        fraction: f64,
        seed: u64,
    ) -> Prepared {
        let files = bin_files(&[dir.to_path_buf()]).unwrap();
        let s = scan(&files, limit, chunk, &HashSet::new()).unwrap();
        let mut rng = Rng(seed);
        let (chosen, taken, games) = choose_val_games(&s.sizes, s.total, fraction, &mut rng);
        let held: HashSet<(u32, u32)> = s
            .keys
            .iter()
            .zip(&chosen)
            .filter(|(_, c)| **c)
            .map(|(k, _)| *k)
            .collect();
        let total = s.total;
        let mut stream = s.into_stream(held, total - taken, capacity);
        let val = stream.extract_val().unwrap();
        Prepared {
            stream,
            val,
            rng,
            taken,
            games,
            total,
        }
    }

    fn collect_epoch(stream: &mut Stream, rng: &mut Rng, batch: usize) -> Vec<ChessBoard> {
        let mut out = Vec::new();
        stream
            .epoch(rng, batch, &mut |b| {
                assert!(b.len() <= batch, "batch of {}", b.len());
                out.extend_from_slice(b);
            })
            .unwrap();
        out
    }

    fn sorted(v: &[ChessBoard]) -> Vec<[u8; RECORD_SIZE]> {
        let mut s: Vec<_> = v.iter().map(ChessBoard::to_bytes).collect();
        s.sort_unstable();
        s
    }

    /// Every training position is visited exactly once per epoch, none of the held-out games'
    /// positions is, and the order is new every epoch.
    #[test]
    fn every_position_is_visited_once_per_epoch() {
        let (dir, all) = dataset("once", 60, 3, true);
        let mut p = prepare(&dir, usize::MAX, 50, 300, 0.1, 5);
        assert_eq!(p.total, all.len());
        assert!(p.games > 0 && p.val.len() == p.taken, "{} games", p.games);
        let held: HashSet<u32> = p.val.iter().map(ChessBoard::game_id).collect();
        let want: Vec<ChessBoard> = all
            .iter()
            .filter(|b| !held.contains(&b.game_id()))
            .copied()
            .collect();
        assert_eq!(want.len(), p.total - p.taken);
        let mut rng = Rng(11);
        let mut epochs = Vec::new();
        for _ in 0..3 {
            let got = collect_epoch(&mut p.stream, &mut rng, 64);
            assert_eq!(got.len(), want.len());
            assert_eq!(sorted(&got), sorted(&want));
            epochs.push(got);
        }
        assert_ne!(epochs[0], epochs[1]);
        assert_ne!(epochs[1], epochs[2]);
        // Shuffled, not in file order.
        assert_ne!(epochs[0], want);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// For a seed the order repeats exactly; another seed gives another order.
    #[test]
    fn epoch_order_is_deterministic_for_a_seed() {
        let (dir, _) = dataset("det", 40, 2, true);
        let run = |seed: u64| {
            let mut p = prepare(&dir, usize::MAX, 40, 250, 0.1, 3);
            let mut rng = Rng(seed);
            let first = collect_epoch(&mut p.stream, &mut rng, 32);
            let second = collect_epoch(&mut p.stream, &mut rng, 32);
            (first, second, p.val)
        };
        let a = run(9);
        assert_eq!(a, run(9));
        let b = run(10);
        assert_ne!(a.0, b.0);
        // The validation set depends on the split seed, not on the epoch seed.
        assert_eq!(a.2, b.2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The buffer never holds more than its size (checked on the buffer, not the process), and
    /// data several times its size still takes whole epochs.
    #[test]
    fn the_buffer_never_exceeds_its_size() {
        let (dir, all) = dataset("bounded", 80, 4, true);
        let capacity = 300;
        let mut p = prepare(&dir, usize::MAX, 50, capacity, 0.05, 1);
        assert!(all.len() > 4 * capacity, "{} positions", all.len());
        assert_eq!(p.stream.capacity(), capacity);
        assert!(p.stream.allocated() <= capacity, "{}", p.stream.allocated());
        let mut rng = Rng(2);
        let got = collect_epoch(&mut p.stream, &mut rng, 100);
        assert_eq!(got.len(), p.total - p.taken);
        assert!(
            p.stream.peak() > 0 && p.stream.peak() <= capacity,
            "peak {}",
            p.stream.peak()
        );
        // A block is at most `capacity` and chunks of 50 fill it to within one chunk.
        assert!(p.stream.peak() > capacity - 50, "peak {}", p.stream.peak());
        assert!(
            p.stream.blocks() >= all.len() / capacity,
            "{}",
            p.stream.blocks()
        );
        assert!(p.stream.allocated() <= capacity, "{}", p.stream.allocated());
        // A buffer that holds everything is one block.
        let mut whole = prepare(&dir, usize::MAX, 50, 100_000, 0.05, 1);
        assert!(whole.stream.allocated() <= all.len());
        collect_epoch(&mut whole.stream, &mut Rng(2), 100);
        assert_eq!(whole.stream.blocks(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A buffer smaller than a chunk cannot be filled, and says so.
    #[test]
    fn a_buffer_smaller_than_a_chunk_is_an_error() {
        let (dir, _) = dataset("tiny-buffer", 10, 1, true);
        let mut p = prepare(&dir, usize::MAX, 50, 10, 0.1, 1);
        let e = p.stream.epoch(&mut Rng(1), 8, &mut |_| {}).unwrap_err();
        // The chunk it names is the first in the shuffled order: the last of a file can be
        // shorter than 50, but all are more than 10 here.
        let chunk: usize = e
            .strip_prefix("the shuffle buffer (10 positions) is smaller than a chunk (")
            .and_then(|rest| rest.strip_suffix(" positions)"))
            .unwrap_or_else(|| panic!("unexpected error: {e}"))
            .parse()
            .unwrap();
        assert!((11..=50).contains(&chunk), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The streaming split is the in-memory split: the same held-out positions in the same
    /// order, the same training positions, and the RNG in the same state afterwards (so the
    /// initial weights drawn next are the same too). With and without game ids, with `--limit`.
    #[test]
    fn validation_split_matches_the_in_memory_split() {
        for (ids, files) in [(true, 3), (true, 1), (false, 6)] {
            let (dir, _) = dataset("split", 90, files, ids);
            for limit in [usize::MAX, 1500, 700] {
                for (fraction, seed) in [(0.01, 1), (0.1, 7), (0.25, 3), (0.0, 4)] {
                    let tag = format!(
                        "ids {ids} files {files} limit {limit} fraction {fraction} seed {seed}"
                    );
                    let data: Loaded = load_dirs(std::slice::from_ref(&dir), limit).unwrap();
                    let mut ram_rng = Rng(seed);
                    let (ram_val, ram_train, ram_games) =
                        split_by_game(data, fraction, &mut ram_rng);
                    let mut p = prepare(&dir, limit, 64, 400, fraction, seed);
                    assert_eq!(p.val, ram_val, "{tag}");
                    assert_eq!(p.games, ram_games, "{tag}");
                    assert_eq!(p.rng.0, ram_rng.0, "{tag}: rng state");
                    let got = collect_epoch(&mut p.stream, &mut Rng(1), 50);
                    assert_eq!(got.len(), ram_train.len(), "{tag}");
                    assert_eq!(sorted(&got), sorted(&ram_train), "{tag}");
                }
            }
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// The scan counts what the in-memory loader would hold: positions, buckets, games.
    #[test]
    fn scan_counts_positions_games_and_board_overlap() {
        let (dir, all) = dataset("scan", 30, 2, true);
        let files = bin_files(std::slice::from_ref(&dir)).unwrap();
        let s = scan(&files, usize::MAX, 64, &HashSet::new()).unwrap();
        assert_eq!(s.total, all.len());
        assert_eq!(s.buckets.iter().sum::<u64>(), all.len() as u64);
        assert_eq!(s.keys.len(), 30);
        assert_eq!(s.sizes.iter().sum::<usize>(), all.len());
        assert_eq!(s.units.iter().map(|u| u.count).sum::<usize>(), all.len());
        assert!(s.units.iter().all(|u| (1..=64).contains(&u.count)));
        assert_eq!(s.overlap, 0);
        // Every record is the same board, so with that board's key every one overlaps.
        let keys: HashSet<u64> = [board_key(&all[0])].into();
        let s = scan(&files, usize::MAX, 64, &keys).unwrap();
        assert_eq!(s.overlap, all.len());
        // --limit stops inside a file and the chunks stop there too.
        let s = scan(&files, 100, 64, &HashSet::new()).unwrap();
        assert_eq!(s.total, 100);
        assert_eq!(s.units.iter().map(|u| u.count).sum::<usize>(), 100);
        assert_eq!(s.sizes.iter().sum::<usize>(), 100);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Missing, empty, truncated and corrupt data are errors naming the file, as in memory.
    #[test]
    fn bad_data_is_an_error_naming_the_file() {
        let (dir, all) = dataset("bad", 6, 1, true);
        let file = dir.join("00.bin");
        let files = vec![file.clone()];
        let run = || scan(&files, usize::MAX, 16, &HashSet::new()).map(|s| s.total);
        assert_eq!(run(), Ok(all.len()));
        let good = std::fs::read(&file).unwrap();

        std::fs::write(&file, &good[..good.len() - 1]).unwrap();
        let e = run().unwrap_err();
        assert!(
            e.contains("00.bin")
                && e.contains(&format!("{} bytes", good.len() - 1))
                && e.contains("truncated"),
            "{e}"
        );
        std::fs::write(&file, []).unwrap();
        assert_eq!(run().unwrap_err(), "the data holds no positions");

        let mut bad = good.clone();
        bad[32 * 3 + 26] = 9; // the result byte of record 3
        std::fs::write(&file, &bad).unwrap();
        let e = run().unwrap_err();
        assert!(
            e.contains("00.bin: record 3:") && e.contains("result 9"),
            "{e}"
        );
        let mut bad = good.clone();
        bad[32 * 20 + 8] = 0x0f; // a piece code that is no piece, in record 20 (the second chunk)
        std::fs::write(&file, &bad).unwrap();
        let e = run().unwrap_err();
        assert!(
            e.contains("00.bin: record 20:") && e.contains("not a piece"),
            "{e}"
        );
        let missing = vec![dir.join("gone.bin")];
        let e = scan(&missing, usize::MAX, 16, &HashSet::new())
            .map(|s| s.total)
            .unwrap_err();
        assert!(e.contains("gone.bin"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Data that changes after the scan is caught in the epoch, by file and record.
    #[test]
    fn data_that_changes_after_the_scan_is_an_error() {
        let (dir, _) = dataset("changed", 30, 1, true);
        let file = dir.join("00.bin");
        let good = std::fs::read(&file).unwrap();

        // Shorter: a chunk that is no longer all there.
        let mut p = prepare(&dir, usize::MAX, 64, 200, 0.1, 1);
        std::fs::write(&file, &good[..good.len() / 2]).unwrap();
        let e = p.stream.epoch(&mut Rng(1), 32, &mut |_| {}).unwrap_err();
        assert!(
            e.contains("00.bin: records ") && e.contains("did the file change since the scan?"),
            "{e}"
        );

        // Same size, other games: the held-out games no longer add up.
        std::fs::write(&file, &good).unwrap();
        let mut p = prepare(&dir, usize::MAX, 64, 200, 0.1, 1);
        let mut other = good.clone();
        for rec in other.chunks_mut(RECORD_SIZE) {
            let mut cb = ChessBoard::from_bytes((&*rec).try_into().unwrap());
            cb.set_game_id(u64::from(cb.game_id()) + 1000);
            rec.copy_from_slice(&cb.to_bytes());
        }
        std::fs::write(&file, &other).unwrap();
        let e = p.stream.epoch(&mut Rng(1), 32, &mut |_| {}).unwrap_err();
        assert!(e.contains("the data changed since the scan"), "{e}");

        // A record that went bad.
        std::fs::write(&file, &good).unwrap();
        let mut p = prepare(&dir, usize::MAX, 64, 200, 0.1, 1);
        let mut bad = good.clone();
        bad[32 * 5 + 26] = 9;
        std::fs::write(&file, &bad).unwrap();
        let e = p.stream.epoch(&mut Rng(1), 32, &mut |_| {}).unwrap_err();
        assert!(
            e.contains("00.bin: record 5:") && e.contains("result 9"),
            "{e}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
