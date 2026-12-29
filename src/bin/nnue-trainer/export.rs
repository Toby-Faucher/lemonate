//! `--export-shards DIR --shards N`: the data of a run as `N` randomly mixed files, for the GPU
//! trainer in `research/nnue/gpu/`.
//!
//! Everything random about a run except the batch order is decided here and by the same draws as
//! a training run with the same data and seed, so a GPU run differs from a CPU run in nothing but
//! the order of the positions and the arithmetic:
//!
//! - `val.bin`: the validation games that run would hold out;
//! - `init.f32`: the weights it would start from;
//! - `shard-NNN.bin`: every training position once, each in a shard drawn by a hash of its place in
//!   the data, so each shard is a random sample of the whole. Inside a shard the records are sorted
//!   by board, which compresses better; the trainer shuffles every shard it reads.
//!
//! Only the shards of `--shard-range A..B` are held in memory and written. The data can so be
//! exported a few shards at a time, with one pass over the files for each part.

use super::stream::Stream;
use lemonate::nnue::data::{ChessBoard, RECORD_SIZE};
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// Where to export to and which part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Export {
    pub dir: PathBuf,
    pub shards: usize,
    pub range: Range<usize>,
}

/// `A..B` with `A < B`.
pub fn parse_range(s: &str) -> Option<Range<usize>> {
    let (a, b) = s.split_once("..")?;
    let range = a.parse().ok()?..b.parse().ok()?;
    (!range.is_empty()).then_some(range)
}

/// splitmix64's finaliser.
fn mix(mut h: u64) -> u64 {
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// The shard of training position `index` (its place in the data without the validation games).
fn shard_of(index: u64, seed: u64, shards: usize) -> usize {
    let h = mix(index.wrapping_add(mix(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))));
    (h % shards as u64) as usize
}

/// A hash of all of a record but its game id, summed over a set of records to compare two sets
/// whatever their order.
fn record_hash(cb: &ChessBoard) -> u64 {
    let label = u64::from(cb.score as u16) | u64::from(cb.result) << 16;
    mix(cb.board_key() ^ mix(label.wrapping_add(1)))
}

/// Count and summed [`record_hash`] of a set of records.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Tally {
    pub records: u64,
    pub sum: u64,
}

impl Tally {
    fn add(&mut self, cb: &ChessBoard) {
        self.records += 1;
        self.sum = self.sum.wrapping_add(record_hash(cb));
    }
}

/// Writes the shards of `export.range` and returns the tally of every training position and of each
/// shard written.
pub fn write_shards(
    stream: &mut Stream,
    export: &Export,
    seed: u64,
) -> Result<(Tally, Vec<Tally>), String> {
    let mut shards: Vec<Vec<ChessBoard>> = vec![Vec::new(); export.range.len()];
    let mut all = Tally::default();
    stream.each_training(|cb| {
        let shard = shard_of(all.records, seed, export.shards);
        all.add(cb);
        if export.range.contains(&shard) {
            shards[shard - export.range.start].push(*cb);
        }
    })?;
    let mut tallies = Vec::new();
    for (i, mut boards) in export.range.clone().zip(shards) {
        boards.sort_unstable_by_key(|b| (b.occ.count_ones(), b.occ, b.pcs, b.score, b.result));
        let mut tally = Tally::default();
        boards.iter().for_each(|b| tally.add(b));
        write_records(&export.dir.join(format!("shard-{i:03}.bin")), &boards)?;
        tallies.push(tally);
    }
    Ok((all, tallies))
}

/// Writes `boards` as a file of records, complete or not at all.
pub fn write_records(path: &Path, boards: &[ChessBoard]) -> Result<(), String> {
    let write = |tmp: &Path| -> std::io::Result<()> {
        let mut f =
            std::io::BufWriter::with_capacity(RECORD_SIZE << 15, std::fs::File::create(tmp)?);
        for b in boards {
            f.write_all(&b.to_bytes())?;
        }
        f.into_inner()?.sync_all()?;
        std::fs::rename(tmp, path)
    };
    write(&path.with_extension("tmp")).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_parsed_and_checked() {
        assert_eq!(parse_range("0..8"), Some(0..8));
        for bad in ["", "3", "4..4", "5..2", "a..3", "-1..2"] {
            assert_eq!(parse_range(bad), None, "{bad}");
        }
    }

    #[test]
    fn shards_are_even_and_depend_on_the_seed() {
        let mut counts = [0u32; 8];
        for i in 0..80_000 {
            counts[shard_of(i, 1, 8)] += 1;
        }
        for c in counts {
            assert!((9_600..10_400).contains(&c), "{counts:?}");
        }
        let differ = (0..1000).filter(|&i| shard_of(i, 1, 8) != shard_of(i, 2, 8));
        assert!(differ.count() > 800);
    }

    #[test]
    fn the_hash_sees_the_label_and_not_the_game() {
        let mut a = ChessBoard::from_board(&lemonate::Board::default(), 30, 1);
        let h = record_hash(&a);
        a.set_game_id(7);
        assert_eq!(record_hash(&a), h);
        a.score = 31;
        assert_ne!(record_hash(&a), h);
        a.score = 30;
        a.result = 2;
        assert_ne!(record_hash(&a), h);
    }
}
