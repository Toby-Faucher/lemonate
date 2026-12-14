//! A headerless (v1) net must load into the bucketed engine and evaluate exactly as it did
//! before output buckets existed. `tests/data/legacy-v1.nnue` is the net embedded at 5800e2e
//! (the current net); `GOLDEN` was printed by `examples/nnue_eval` built from that commit.

use lemonate::Board;
use lemonate::nnue::{NetHeader, Network};

static LEGACY: &[u8] = include_bytes!("data/legacy-v1.nnue");

/// (evaluation for the side to move in centipawns, FEN)
const GOLDEN: &[(i32, &str)] = &[
    (
        48,
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ),
    (
        -158,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ),
    (130, "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
    (
        -53,
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    ),
    (
        -249,
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ),
    (
        13,
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ),
    (
        -91,
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    ),
    (
        100,
        "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
    ),
    (42, "8/8/4k3/8/2p5/8/B2K4/8 w - - 0 1"),
    (392, "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"),
    (1979, "8/5pk1/6p1/8/8/6P1/5PK1/3R4 w - - 0 1"),
    (
        105,
        "r2q1rk1/pp2ppbp/2np1np1/2pP4/4P1b1/2N1BN2/PPP1BPPP/R2Q1RK1 w - - 0 9",
    ),
    (621, "3r2k1/pp3ppp/2p5/8/3P4/2P2N2/PP3PPP/6K1 b - - 0 1"),
    (
        -63,
        "r1b2rk1/2q1bppp/p2p1n2/np2p3/3NP3/1BN1BP2/PPP3PP/R2Q1RK1 w - - 0 12",
    ),
    (-1, "4k3/8/8/8/8/8/8/4K3 w - - 0 1"),
    (1119, "4k3/8/8/8/8/8/8/3QK3 w - - 0 1"),
    (-1106, "4k3/8/8/8/8/8/8/3QK3 b - - 0 1"),
    (7, "4k3/4p3/8/8/8/8/4P3/4K3 b - - 0 1"),
    (2219, "4k3/8/8/8/8/8/PPPP4/4K3 w - - 0 1"),
    (-492, "4k3/pppp4/8/8/8/8/8/4K2R b K - 0 1"),
    (62, "8/5k2/8/3Pp3/8/8/2K5/8 w - - 0 1"),
    (62, "8/2k5/8/8/3pP3/8/5K2/8 b - - 0 1"),
    (3, "4k2r/8/8/8/8/8/8/R3K3 w Qk - 0 1"),
    (-3, "4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1"),
    (462, "4k3/8/8/8/8/8/3NN3/4K3 w - - 0 1"),
    (15, "r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1"),
    (3209, "2k5/8/8/8/8/8/PPP5/1K1R4 w - - 0 1"),
    (22, "2kr4/ppp5/8/8/8/8/PPP5/2KR4 b - - 0 1"),
    (42, "2kr3r/ppp5/8/8/8/8/PPP5/2KR3R w - - 0 1"),
    (
        -117,
        "r1bq1rk1/ppp2ppp/2n2n2/3pp3/1bPP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 7",
    ),
    (
        -782,
        "r2qkb1r/pp2pppp/2p2n2/3p1b2/3P1B2/2N1PN2/PPP2PPP/R2QKB1R b KQkq - 0 7",
    ),
    (
        37,
        "rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    ),
    (
        39,
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    ),
    (
        21,
        "rnbqkbnr/ppp2ppp/8/3pp3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3",
    ),
    (
        119,
        "r4rk1/pp3ppp/2n1b3/q1pp4/3P4/P1P1PN2/1B3PPP/R2Q1RK1 b - - 0 15",
    ),
    (
        -188,
        "2r2rk1/pp2bppp/4p3/q2n4/3P4/2N1B3/PP2QPPP/2R2RK1 w - - 0 18",
    ),
    (2361, "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"),
    (-2427, "6k1/5ppp/8/8/8/8/5PPP/3r2K1 w - - 0 1"),
    (532, "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1"),
    (383, "8/8/8/4k3/8/4K3/4p3/8 b - - 0 1"),
    (-1341, "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"),
    (-56, "8/p7/8/1P6/K1k5/8/8/8 w - - 0 1"),
    (152, "4k3/8/8/8/8/2n5/8/R3K3 w - - 0 1"),
    (
        149,
        "rnb1kbnr/pppp1ppp/8/4p3/4P1q1/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    ),
    (
        60,
        "r3r1k1/ppq2ppp/2p5/3pP3/3Pn3/2P2N2/P1Q2PPP/R3R1K1 w - - 0 20",
    ),
    (405, "5rk1/pp3ppp/2p5/8/3P4/1P2P3/P4PPP/3R2K1 w - - 0 25"),
    (7, "3q2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1"),
    (-1699, "1k6/8/8/8/8/8/6pp/4K3 w - - 0 1"),
    (991, "4k3/1P6/8/8/8/8/8/4K3 w - - 0 1"),
    (991, "4k3/8/8/8/8/8/1p6/4K3 b - - 0 1"),
    (
        -35,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    ),
    (1225, "8/8/3k4/8/8/3K4/3P4/3B4 w - - 0 1"),
];

#[test]
fn legacy_net_gives_identical_evals() {
    let (header, _) = NetHeader::parse(LEGACY).unwrap();
    assert_eq!((header.version, header.hidden, header.buckets), (1, 256, 1));
    let net = Network::from_bytes(LEGACY).unwrap();
    for (expected, fen) in GOLDEN {
        let board = Board::from_fen(fen).unwrap();
        assert_eq!(net.evaluate(&board), *expected, "{fen}");
    }
}
